import cv2

# Try to open the video file
cap = cv2.VideoCapture("C:/Users/LOQ/Desktop/cep group project/plastic-yolo/test_output.mp4")

if not cap.isOpened():
    print("Error: Could not open video file")
    print("Check the file path and format")
    exit(1)

# Read first frame
ret, frame = cap.read()
if not ret:
    print("Error: Could not read first frame")
    exit(1)

print("Video opened successfully")
print(f"Frame shape: {frame.shape}")
print(f"FPS: {cap.get(cv2.CAP_PROP_FPS)}")

# Read a few frames
for i in range(5):
    ret, frame = cap.read()
    if not ret:
        print(f"Error: Could not read frame {i}")
        break
    print(f"Frame {i} shape: {frame.shape}")

cap.release()
print("Done")