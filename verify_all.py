from ultralytics import YOLO
import cv2
import os

# Configuration
model_path = r"C:/Users/LOQ/Desktop/cep group project/runs/detect/plastic-yolo/runs/detect/train-enhanced/weights/best.pt"
video_path = r"C:/Users/LOQ/Desktop/cep group project/plastic-yolo/test_output.mp4"

print("=== Model Verification ===")
print(f"Model path: {model_path}")
print(f"Model exists: {os.path.exists(model_path)}")

if os.path.exists(model_path):
    print("✅ Model file found")
    try:
        print("Loading model...")
        model = YOLO(model_path)
        print("✅ Model loaded successfully")
        print(f"Model names: {model.names}")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
else:
    print("❌ Model file not found")

print("\n=== Video Processing Verification ===")
print(f"Video path: {video_path}")
print(f"Video exists: {os.path.exists(video_path)}")

if os.path.exists(video_path):
    print("✅ Video file found")
    try:
        print("Opening video...")
        cap = cv2.VideoCapture(video_path)
        if cap.isOpened():
            print("✅ Video source accessible")
            # Read one frame to verify
            ret, frame = cap.read()
            if ret:
                print("✅ Frame captured successfully")
                # Display frame briefly
                cv2.imshow("Test Frame", frame)
                cv2.waitKey(1000)
                cv2.destroyAllWindows()
            else:
                print("❌ Could not read frame")
        else:
            print("❌ Could not open video")
    except Exception as e:
        print(f"❌ Video processing failed: {e}")
else:
    print("❌ Video file not found")

print("\n=== Verification Complete ===")