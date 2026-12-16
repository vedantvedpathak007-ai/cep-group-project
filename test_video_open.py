import cv2
import os

video_path = r"C:/Users/LOQ/Desktop/cep group project/plastic-yolo/test_output.mp4"

print(f"Checking video file: {video_path}")
print(f"File exists: {os.path.exists(video_path)}")

cap = cv2.VideoCapture(video_path)
if cap.isOpened():
    print("✅ Video file is accessible")
    # Try to read a frame
    ret, frame = cap.read()
    if ret:
        print("✅ Frame captured successfully")
        print(f"Frame shape: {frame.shape}")
    else:
        print("❌ Could not read frame")
    cap.release()
else:
    print("❌ Video file is not accessible")