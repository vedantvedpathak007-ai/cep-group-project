"""
Test YOLO Installation
Run this to verify everything is working correctly
"""

from ultralytics import YOLO
import torch
import cv2
import sys

print("=" * 60)
print("🧪 TESTING YOLO INSTALLATION")
print("=" * 60)

# Test 1: Check PyTorch
print("\n1️⃣ Testing PyTorch...")
print(f"   ✅ PyTorch version: {torch.__version__}")
print(f"   ✅ CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"   ✅ CUDA device: {torch.cuda.get_device_name(0)}")
else:
    print("   ℹ️  Using CPU (this is fine for testing!)")

# Test 2: Check OpenCV
print("\n2️⃣ Testing OpenCV...")
print(f"   ✅ OpenCV version: {cv2.__version__}")

# Test 3: Load YOLO model
print("\n3️⃣ Testing YOLO model loading...")
try:
    print("   ⏳ Downloading YOLOv8n model (first time only)...")
    model = YOLO('yolov8n.pt')
    print("   ✅ YOLOv8n model loaded successfully!")
except Exception as e:
    print(f"   ❌ Error loading model: {e}")
    sys.exit(1)

# Test 4: Run inference on sample image
print("\n4️⃣ Testing inference on sample image...")
try:
    print("   ⏳ Running detection on test image...")
    results = model('https://ultralytics.com/images/bus.jpg', verbose=False)

    num_detections = len(results[0].boxes)
    print(f"   ✅ Detection successful!")
    print(f"   ✅ Found {num_detections} objects in the image")

    # Show what was detected
    if num_detections > 0:
        print("\n   Detected objects:")
        for i, box in enumerate(results[0].boxes):
            class_id = int(box.cls[0])
            class_name = results[0].names[class_id]
            confidence = float(box.conf[0])
            print(f"      • {class_name} (confidence: {confidence:.2%})")

except Exception as e:
    print(f"   ❌ Error during inference: {e}")
    sys.exit(1)

# Final message
print("\n" + "=" * 60)
print("✅ ALL TESTS PASSED!")
print("=" * 60)
print("\n🎉 YOLO is ready to use!")
print("\nNext steps:")
print("1. Read START_HERE.md in PROJECT_DOCS folder")
print("2. Start collecting/downloading datasets")
print("3. Learn basic YOLO commands")
print("\n" + "=" * 60)
