from ultralytics import YOLO
import cv2
import time

# Path to the model
model_path = r"C:/Users/LOQ/Desktop/cep group project/runs/detect/plastic-yolo/runs/detect/train-enhanced/weights/best.pt"

print(f"Loading model from: {model_path}")

try:
    model = YOLO(model_path)
    print("Model loaded successfully!")
    print(f"Model names: {model.names}")
except Exception as e:
    print(f"Error loading model: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# Source for video (use test video file or command line argument)
import argparse

parser = argparse.ArgumentParser(description='Live Plastic Detection')
parser.add_argument('--source', type=str, default=r"C:/Users/LOQ/Desktop/cep group project/plastic-yolo/test_output.mp4",
                    help='Video source (file path or camera index)')
args = parser.parse_args()

video_source = args.source

print(f"Opening video source: {video_source}")
cap = cv2.VideoCapture(video_source)

if not cap.isOpened():
    print("Error: Could not open video source")
    exit(1)

print("Starting detection...")
print("Press 'q' to quit, 's' to save current frame")

frame_count = 0
start_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to capture frame")
        break

    # Run YOLO detection
    results = model(frame, conf=0.5, verbose=False)

    # Extract detection data
    raw_boxes = results[0].boxes.xyxy.cpu().numpy()
    raw_classes = results[0].boxes.cls.cpu().numpy().astype(int)
    raw_confidences = results[0].boxes.conf.cpu().numpy()

    # Filter for plastic classes
    plastic_class_set = set(model.names.values())
    annotated_frame = results[0].plot()  # base annotation (all detections)

    # Display frame
    cv2.putText(annotated_frame, 'Plastic Detection',
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow('Live Plastic Detection - Press Q to quit', annotated_frame)

    # Key handling
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        print("Quitting...")
        break
    elif key == ord('s'):
        save_path = f"detection_frame_{int(time.time())}.jpg"
        cv2.imwrite(save_path, annotated_frame)
        print(f"Frame saved as {save_path}")

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("Webcam released and windows closed.")