from ultralytics import YOLO
import cv2
import time

# Verify model loads correctly
model_path = r"C:/Users/LOQ/Desktop/cep group project/runs/detect/plastic-yolo/runs/detect/train-enhanced/weights/best.pt"
print(f"Loading model from: {model_path}")

try:
    model = YOLO(model_path)
    print("✅ Model loaded successfully!")
    print(f"Model names: {model.names}")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit(1)

# Test with a simple video file
video_path = r"C:/Users/LOQ/Desktop/cep group project/plastic-yolo/test_output.mp4"
print(f"Opening video: {video_path}")

cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("❌ Could not open video file")
    exit(1)

print("✅ Video source accessible")
cap.release()
print("✅ All checks passed")