"""
Live Plastic Detection using YOLOv8 and Webcam
This script performs real-time plastic waste detection using a webcam feed.
\"\"\"
from ultralytics import YOLO
import cv2
import os
import time
import yaml
import argparse

def draw_grid(frame, cols=8, rows=6):
    h, w = frame.shape[:2]
    step_x = w / cols
    step_y = h / rows
    for i in range(1, cols):
        cv2.line(frame, (int(i*step_x), 0), (int(i*step_x), h), (0, 255, 0), 1)
    for j in range(1, rows):
        cv2.line(frame, (0, int(j*step_y)), (w, int(j*step_y)), (0, 255, 0), 1)
    return frame

# ========== CONFIGURATION ==========
# ========== CONFIGURATION ==========
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(SCRIPT_DIR)
MODEL_PATH = \"C:/Users/LOQ/Desktop/cep group project/runs/detect/plastic-yolo/runs/detect/train-enhanced/weights/best.pt\"
DATA_YAML_PATH = os.path.join(PROJECT_ROOT, 'data', 'taco', 'data.yaml')

# Confidence threshold for plastic detection (higher to reduce false positives)
CONFIDENCE_THRESHOLD = 0.5

# Plastic class names – will be overridden if data.yaml provides them
DEFAULT_PLASTIC_CLASSES = ['Plastic bottle', 'Plastic bag', 'Plastic wrapper', 'Plastic container', 'Other plastic']

# Size/area validation parameters
MIN_OBJECT_AREA_RATIO = 0.002   # 0.2% of frame area
MAX_OBJECT_AREA_RATIO = 0.4   # 40% of frame area
MIN_ASPECT_RATIO = 0.15
MAX_ASPECT_RATIO = 5.0

def parse_args():
    parser = argparse.ArgumentParser(description='Live Plastic Detection')
    parser.add_argument('--source', type=str, default='0',
    help='Camera index (0) or path to video file')
    return parser.parse_args()

def is_valid_detection(box, frame_shape):
    \"\"\"Return True if a bounding box is likely a real plastic object.\"\"\"\"
    x1, y1, x2, y2 = box
    width = max(0, x2 - x1)
    height = max(0, y2 - y1)

    if width <= 0 or height <= 0:
        return False

    frame_h, frame_w = frame_shape[:2]
    frame_area = frame_w * frame_h
    if frame_area == 0:
        return False

    area = width * height
    area_ratio = area / frame_area
    if area_ratio < MIN_OBJECT_AREA_RATIO or area_ratio > MAX_OBJECT_AREA_RATIO:
        return False

    if height > 0:
        aspect_ratio = width / height
        if aspect_ratio < MIN_ASPECT_RATIO or aspect_ratio > MAX_ASPECT_RATIO:
            return False

    return True

def main(args):
    # Check for custom trained model
    if os.path.exists(MODEL_PATH):
        print(f\"Loading custom trained model from: {MODEL_PATH}\")
        model = YOLO(MODEL_PATH)
        # Load class names from data.yaml if available
        if os.path.exists(DATA_YAML_PATH):
            with open(DATA_YAML_PATH, 'r') as f:
                data = yaml.safe_load(f)
            class_names = data.get('names', [])
            if class_names:
                model.model.names = class_names
                print(f\"Loaded {len(class_names)} class names from data.yaml\")
    else:
        print(f\"Custom model not found at {MODEL_PATH}\")
        print(\"Using pre-trained YOLOv8n model (general object detection\")
        model = YOLO('yolov8n.pt')  # will download if missing

    # Determine plastic class set
    PLASTIC_CLASS_SET = set(getattr(model, 'names', []))

    # Initialize webcam
    print(\"Initializing source...\")
    if args.source.isdigit():
        cap = cv2.VideoCapture(int(args.source))
    else:
        cap = cv2.VideoCapture(args.source)

    if not cap.isOpened():
        print(\"Error: Could not open webcam\")
        print(\"Try changing the camera index (0, 1, 2, ...) in cv2.VideoCapture()\")
        return

    # Set camera properties for better performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    print(\"Starting live detection...\")
    print(\"Press 'q' to quit, 's' to save current frame\")

    frame_count = 0
    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print(\"Error: Failed to capture frame\")
            break

        # Run YOLO detection
        results = model(frame, conf=CONFIDENCE_THRESHOLD, verbose=False)

        # Extract detection data
        raw_boxes = results[0].boxes.xyxy.cpu().numpy()
        raw_classes = results[0].boxes.cls.cpu().numpy().astype(int)
        raw_confidences = results[0].boxes.conf.cpu().numpy()

        # Filter for plastic classes and valid size
        valid_boxes = []
        valid_classes = []
        valid_confidences = []

        for i in range(len(raw_boxes)):
            cls_id = int(raw_classes[i])
            cls_name = model.names[cls_id] if hasattr(model, 'names') else ''
            conf = raw_confidences[i]
            print(f\"Detected {cls_name} (conf {conf:.2f}) – box {raw_boxes[i]}\")
            if cls_name in PLASTIC_CLASS_SET:
                # Validate size/aspect
                x1, y1, x2, y2 = map(int, raw_boxes[i])
                if is_valid_detection([x1, y1, x2, y2], frame.shape):
                    valid_boxes.append(raw_boxes[i])
                    valid_classes.append(cls_id)
                    valid_confidences.append(raw_confidences[i])

        # Annotate frame – draw only the valid plastic detections
        annotated_frame = results[0].plot()  # base annotation (all detections)
        annotated_frame = draw_grid(annotated_frame, cols=8, rows=6)

        for box, cls_id, conf in zip(valid_boxes, valid_classes, valid_confidences):
            x1, y1, x2, y2 = map(int, box)
            label = f\"{model.names[cls_id]} {conf:.2f}\"
            print(f\"Detected {model.names[cls_id]} (conf {conf:.2f}) – box {box}\")
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated_frame, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

        # FPS calculation
        frame_count += 1
        if frame_count >= 30:
            end_time = time.time()
            fps = frame_count / (end_time - start_time)
            frame_count = 0
            start_time = end_time
        else:
            fps = getattr(globals(), 'last_fps', 0.0)
        globals()['last_fps'] = fps

        cv2.putText(annotated_frame, f'FPS: {fps:.1f}',
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Model info
        model_type = \"Custom (TACO)\" if os.path.exists(MODEL_PATH) else \"YOLOv8n (General)\"
        cv2.putText(annotated_frame, f'Model: {model_type}',
                    (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        cv2.imshow('Live Plastic Detection - Press Q to quit', annotated_frame)

        # Key handling
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print(\"Quitting...\")
            break
        elif key == ord('s'):
            save_path = f\"detection_frame_{int(time.time())}.jpg\"
            cv2.imwrite(save_path, annotated_frame)
            print(f\"Frame saved as {save_path}\")

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print(\"Webcam released and windows closed.\")

if __name__ == \"__main__\":
    args = parse_args()
    main(args)
