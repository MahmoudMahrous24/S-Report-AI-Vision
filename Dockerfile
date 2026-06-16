# استخدام نسخة بايثون رسمية
FROM python:3.9-slim

# تسطيب مكتبات النظام المطلوبة لـ OpenCV و YOLO
# تم تغيير libgl1-mesa-glx إلى libgl1 لتتوافق مع التحديثات الجديدة
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    git \
    && rm -rf /var/lib/apt/lists/*

# تحديد مجلد العمل
WORKDIR /app

# نسخ ملف المكتبات وتسطيبها
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# نسخ كل ملفات المشروع (الكود والموديلات)
COPY . .

# البورت الخاص بـ Hugging Face
ENV PORT=7860

# تشغيل السيرفر
CMD ["python", "app.py"]