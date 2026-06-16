import time, base64, cv2, torch, clip, io, os, math, sqlite3
import numpy as np
from datetime import datetime
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware # تم إضافة مكتبة الـ CORS
from typing import List
import uvicorn
from PIL import Image
from torchvision import models, transforms
import torch.nn as nn
from ultralytics import YOLO

# ==================== 1. الإعدادات وقاعدة البيانات ====================
app = FastAPI(title="S-Report AI")

# 🚨 تعديل جزء الاتصال: تفعيل الـ CORS لضمان استقبال البيانات من الأجهزة الأخرى
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

device = "cuda" if torch.cuda.is_available() else "cpu"
DB_NAME = "incidents_history.db"

def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS reports 
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, 
                  timestamp TEXT, incident_type TEXT, 
                  severity TEXT, rationale TEXT, image_base64 TEXT)''')
    conn.commit()
    conn.close()

init_db()

# ==================== 2. تحميل المحركات الذكية ====================
print(f"⏳ جاري تشغيل العقل الاصطناعي من الملفات المحلية على {device.upper()}...")

clip_model = torch.load("clip_model.pt", map_location=device, weights_only=False)
clip_model.to(device).eval()

_, clip_preprocess = clip.load("ViT-B/32", device=device)

# 2. تحميل الموديل المتخصص (ConvNeXt)
spec_model = models.convnext_tiny()
spec_model.classifier[2] = nn.Linear(spec_model.classifier[2].in_features, 9)
if os.path.exists("disaster_classifier_v1.pth"):
    spec_model.load_state_dict(torch.load("disaster_classifier_v1.pth", map_location=device, weights_only=True))
    spec_model.to(device).eval()

# 3. تحميل YOLO
yolo_model = YOLO('yolov8m.pt')

print("✅ النظام جاهز للاستجابة الفورية (Offline Mode Enabled)")

# ==================== 3. محرك القرارات والموارد (Dispatcher) ====================
def allocate_resources_smart(incident_type, spatial, score):
    """
    توزيع الموارد بناءً على النوع والبيانات المكانية
    """
    res = {}
    actions = []
    
    if incident_type == 'FIRE':
        res["Fire_Trucks"] = 2 if score > 75 else 1
        res["Ambulances"] = 1
        res["Police_Units"] = 1
        actions.append("إخماد الحريق وتأمين المحيط")
        
    elif incident_type == 'TRAFFIC_ACCIDENT':
        res["Police_Units"] = 2 if spatial["involved_vehicles"] > 2 else 1
        res["Ambulances"] = max(1, spatial["confirmed_victims"]) if spatial["confirmed_victims"] > 0 else 0
        actions.append("تنظيم حركة المرور وإسعاف المصابين")
        if spatial["heavy_collision_alert"]:
            res["Rescue_Teams"] = 1
            actions.append("طلب وحدة إنقاذ ثقيلة ")

    elif incident_type in ['INFRASTRUCTURE_DAMAGE', 'WATER_DISASTER']:
        res["Rescue_Teams"] = 1
        res["Police_Units"] = 1
        res["Ambulances"] = 1 if spatial["confirmed_victims"] > 0 else 0
        actions.append("فريق إنقاذ متخصص لإدارة الأنقاض/المياه")

    elif incident_type in ['CRIME_SCENE', 'HARASSMENT']:
        res["Police_Units"] = 2 if score > 70 else 1
        actions.append("قوة أمنية للسيطرة على الموقع والمطاردة")

    elif incident_type == 'MEDICAL_EMERGENCY':
        res["Ambulances"] = max(1, spatial["confirmed_victims"]) if spatial["confirmed_victims"] > 0 else 1
        res["Police_Units"] = 1
        actions.append("استجابة طبية طارئة لإنقاذ حياة")

    if spatial["confirmed_victims"] > 3:
        res["Ambulances"] = res.get("Ambulances", 0) + 1
        actions.append("دعم طبي إضافي (اصابات متعددة)")

    return {k: v for k, v in res.items() if v > 0}, " | ".join(actions)

# 🚨 إضافة مسار ترحيبي لمنع خطأ 404 عند تشغيل Ngrok
@app.get("/")
async def root():
    return {
        "status": "online",
        "project": "S-Report AI Server",
        "author": "Mahmoud Ahmed Abdelawal",
        "message": "Server is listening for device-to-device requests."
    }

# ==================== 4. نقطة التنبؤ الرئيسية ====================
@app.post("/predict")
async def predict(files: List[UploadFile] = File(...)):
    results = []
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()

    for file in files:
        img_content = await file.read()
        img_pil = Image.open(io.BytesIO(img_content)).convert("RGB")

        # 1️⃣ المرحلة الأولى: CLIP
        general_classes = ["a disaster scene", "a crime scene", "harassment", "a normal view"]
        inputs = clip_preprocess(img_pil).unsqueeze(0).to(device)
        with torch.no_grad():
            gate_res = general_classes[clip_model(inputs, clip.tokenize(general_classes).to(device))[0].argmax().item()]

        # 2️⃣ المرحلة الثانية: ConvNeXt
        final_class = 'NORMAL'
        if gate_res != "a normal view":
            transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
            spec_input = transform(img_pil).unsqueeze(0).to(device)
            with torch.no_grad():
                d_classes = ['Fire', 'Human_Damage', 'Infrastructure Damage', 'Normal', 'Wildlife_Forest', 'Human', 'Sea', 'Traffic accident', 'Water_Disaster']
                raw_spec = d_classes[spec_model(spec_input).argmax().item()]
                
                if raw_spec in ['Fire', 'Wildlife_Forest']: final_class = 'FIRE'
                elif raw_spec == 'Traffic accident': final_class = 'TRAFFIC_ACCIDENT'
                elif gate_res == "harassment": final_class = 'HARASSMENT'
                elif gate_res == "a crime scene": final_class = 'CRIME_SCENE'
                elif raw_spec == 'Infrastructure Damage': final_class = 'INFRASTRUCTURE_DAMAGE'
                elif raw_spec == 'Water_Disaster': final_class = 'WATER_DISASTER'
                elif raw_spec == 'Human_Damage': final_class = 'MEDICAL_EMERGENCY'
                else: final_class = 'NORMAL'

        # 3️⃣ المرحلة الثالثة: YOLO
        yolo_res = yolo_model(img_pil, verbose=False, conf=0.3)[0]
        spatial = {"confirmed_victims": 0, "involved_vehicles": 0, "heavy_collision_alert": False}
        v_centers = []
        for box in yolo_res.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            name = yolo_res.names[int(box.cls[0])]
            if name == 'person' and (x2-x1) > (y2-y1)*1.1: spatial["confirmed_victims"] += 1
            if name in ['car', 'truck', 'bus']: v_centers.append(((x1+x2)/2, (y1+y2)/2, name))
        
        inv = set()
        for i in range(len(v_centers)):
            for j in range(i+1, len(v_centers)):
                if math.dist(v_centers[i][:2], v_centers[j][:2]) < 250:
                    inv.add(i); inv.add(j)
                    if v_centers[i][2] in ['truck', 'bus'] or v_centers[j][2] in ['truck', 'bus']: spatial["heavy_collision_alert"] = True
        spatial["involved_vehicles"] = len(inv)

        # 4️⃣ المرحلة الرابعة: Smart Scoring
        base_scores = {'FIRE': 85, 'TRAFFIC_ACCIDENT': 70, 'CRIME_SCENE': 75, 'MEDICAL_EMERGENCY': 80, 'INFRASTRUCTURE_DAMAGE': 75, 'WATER_DISASTER': 70, 'HARASSMENT': 65, 'NORMAL': 0}
        current_score = base_scores.get(final_class, 30)
        final_score = min(100, current_score + (spatial["confirmed_victims"] * 5))
        
        resources, rationale = allocate_resources_smart(final_class, spatial, final_score)

        if final_score >= 80: priority = "High"
        elif final_score >= 45: priority = "Medium"
        else: priority = "Low"

        # تحويل الصورة لـ Base64
        _, buffer = cv2.imencode('.jpg', yolo_res.plot())
        base64_img = base64.b64encode(buffer).decode('utf-8')

        # 🚨 إضافة سطر الحفظ في قاعدة البيانات لضمان عمل الـ History بشكل صحيح
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        c.execute("INSERT INTO reports (timestamp, incident_type, severity, rationale, image_base64) VALUES (?, ?, ?, ?, ?)",
                  (now, final_class, priority, rationale, base64_img))
        conn.commit()

        results.append({
            "type": final_class,
            "priority": priority,
            "recommendation": {
                "units": resources,
                "action_plan": rationale
            },
            "visual_analysis": f"data:image/jpeg;base64,{base64_img}"
        })

    conn.close()
    return {"batch_results": results}

@app.get("/history")
async def get_history():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("SELECT id, timestamp, incident_type, severity, rationale, image_base64 FROM reports ORDER BY id DESC")
    rows = c.fetchall()
    conn.close()
    return [{"id": r[0], "time": r[1], "type": r[2], "priority": r[3], "recommendation": r[4], "image": f"data:image/jpeg;base64,{r[5]}"} for r in rows]

#if __name__ == "__main__":
    # تشغيل السيرفر على 0.0.0.0 للسماح بالوصول الخارجي عبر الشبكة أو Ngrok
 #   uvicorn.run(app, host="0.0.0.0", port=8000)
if __name__ == "__main__":
    # قراءة البورت من النظام أو استخدام 7860 كافتراضي لـ Hugging Face
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)