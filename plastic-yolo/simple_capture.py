import cv2

# Try to open the video file
cap = cv2.VideoCapture("C:/Users/LOQ/Desktop/cep group project/plastic-yolo/test_output.mp4")

if not cap.isOpened():
    print("Error: Could not open video file")
    print("Check the file path and format")
    exit(1)

# Read first frame without setting properties
ret, frame = cap.read()
if not ret:
    print("Error: Could not read first frame")
    exit(1)

print("Video opened successfully")
print(f"Frame shape: {frame.shape}")
print(f"FPS: {cap.get(cv2.CAP_PROP_FPS)}")
print(f"Width: {cap.get(cv2.CAP_PROP_FRAME_WIDTH)}")
print(f"Height: {cap.get(cv2.CAP_PROP_FRAME_HEIGHT)}")

# Read a few frames
frame_count = 0
while frame_count < 10:
    ret, frame = cap.read()
    if not ret:
        print(f"Error: Could not read frame {frame_count}")
        break
    print(f"Frame {frame_count} shape: {frame.shape}")
    frame_count += 1

cap.release()
print("Done")