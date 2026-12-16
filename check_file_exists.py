import os

model_path = r"C:/Users/LOQ/Desktop/cep group project/runs/detect/plastic-yolo/runs/detect/train-enhanced/weights/best.pt"

print(f"Checking if model file exists: {os.path.exists(model_path)}")

if os.path.exists(model_path):
    print("✅ Model file exists")
    # Try to get file size
    try:
        size = os.path.getsize(model_path)
        print(f"✅ File size: {size} bytes")
    except Exception as e:
        print(f"⚠️  Could not get file size: {e}")
else:
    print("❌ Model file does not exist")