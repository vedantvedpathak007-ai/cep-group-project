from ultralytics import YOLO
import cv2

# Verify model loads
model_path = r"C:/Users/LOQ/Desktop/cep group project/runs/detect/plastic-yolo/runs/detect/train-enhanced/weights/best.pt"
print(f"Loading model from: {model_path}")

try:
    model = YOLO(model_path)
    print("✅ Model loaded successfully")
except Exception as e:
    print(f"❌ Model load failed: {e}")
    exit(1)

# Test video file
video_path = r"C:/Users/LOQ/Desktop/cep group project/plastic-yolo/test_output.mp4"
print(f"Opening video: {video_path}")

cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("❌ Could not open video")
    exit(1)

# Read one frame
ret, frame = cap.read()
if ret:
    print("✅ Frame captured successfully")
    cv2.imshow("Test Frame", frame)
    cv2.waitKey(1000)
    cv2.destroyAllWindows()
else:
    print("❌ Could not read frame")

cap.release()