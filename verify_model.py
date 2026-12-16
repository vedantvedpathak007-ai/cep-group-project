import os

model_path = r"C:/Users/LOQ/Desktop/cep group project/runs/detect/plastic-yolo/runs/detect/train-enhanced/weights/best.pt"

print(f"Checking model existence: {os.path.exists(model_path)}")

if os.path.exists(model_path):
    print("✅ Model file exists")
    # Try to load with ultralytics (if available)
    try:
        from ultralytics import YOLO
        model = YOLO(model_path)
        print("✅ Model loaded successfully")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
else:
    print("❌ Model file does not exist")