"""
Webcam detection with verbose output to see what the model detects
"""

import cv2
import numpy as np
from ultralytics import YOLO
import os

# Grid appearance
GRID_COLOR = (0, 255, 255)         # Bright cyan
GRID_THICKNESS = 2
GRID_SPACING = 20
GRID_ALPHA = 0.3

def draw_grid_on_detections(frame, detections):
    """Draw grid on all detections"""
    if len(detections) == 0:
        return frame

    h, w = frame.shape[:2]
    overlay = frame.copy()

    for detection in detections:
        x1, y1, x2, y2, class_id, confidence = detection
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

        # Clamp to frame boundaries
        x1 = max(0, min(x1, w-1))
        y1 = max(0, min(y1, h-1))
        x2 = max(0, min(x2, w-1))
        y2 = max(0, min(y2, h-1))

        if x2 <= x1 or y2 <= y1:
            continue

        # Draw grid
        for x in range(x1 + GRID_SPACING, x2, GRID_SPACING):
            cv2.line(overlay, (x, y1), (x, y2), GRID_COLOR, GRID_THICKNESS)
        for y in range(y1 + GRID_SPACING, y2, GRID_SPACING):
            cv2.line(overlay, (x1, y), (x2, y), GRID_COLOR, GRID_THICKNESS)

    cv2.addWeighted(overlay, GRID_ALPHA, frame, 1 - GRID_ALPHA, 0, frame)
    return frame

def main():
    # Load model
    script_dir = os.path.dirname(os.path.abspath(__file__))
    weights_path = os.path.join(script_dir, 'runs', 'detect', 'train', 'weights', 'best.pt')

    print("Loading YOLO model...")
    if os.path.exists(weights_path):
        model = YOLO(weights_path)
        print(f"Custom model loaded: {weights_path}")
        print(f"Classes: {list(model.names.values())}")
    else:
        print("Custom model not found, using YOLOv8n")
        model = YOLO('yolov8n.pt')

    # Open webcam
    print("Opening webcam...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam")
        return

    print("Webcam opened. Starting detection...")
    print("Press 'q' to quit")
    print("=" * 50)

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        frame_count += 1

        # Run detection with very low confidence
        results = model(frame, conf=0.01, iou=0.45, verbose=False)

        # Process detections
        if len(results) > 0 and hasattr(results[0], 'boxes'):
            boxes = results[0].boxes.xyxy.cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()
            clss = results[0].boxes.cls.cpu().numpy().astype(int)

            if len(boxes) > 0:
                detections = np.hstack((boxes, clss.reshape(-1, 1), confs.reshape(-1, 1)))
            else:
                detections = np.empty((0, 6))
        else:
            detections = np.empty((0, 6))

        # Print detection info every 30 frames
        if frame_count % 30 == 0:
            print(f"[FRAME {frame_count}] {len(detections)} detections")
            if len(detections) > 0:
                # Show unique classes detected
                unique_classes = np.unique(detections[:, 4].astype(int))
                class_names = [model.names[int(cls)] if int(cls) in model.names else f"Class_{int(cls)}" for cls in unique_classes]
                print(f"  Classes: {class_names}")
                # Show first few detections
                for i in range(min(5, len(detections))):
                    x1, y1, x2, y2, class_id, conf = detections[i]
                    class_name = model.names[int(class_id)] if int(class_id) in model.names else f"Class_{int(class_id)}"
                    print(f"    {class_name}: {conf:.3f}")

        # Create display frame
        display_frame = frame.copy()

        # Draw YOLO's bounding boxes
        if len(results) > 0:
            display_frame = results[0].plot()

        # Draw our grid on ALL detections
        display_frame = draw_grid_on_detections(display_frame, detections)

        # Add info text
        info_text = f"Frame: {frame_count} | Detections: {len(detections)}"
        cv2.putText(display_frame, info_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Show frame
        cv2.imshow('Webcam Detection - Press q to quit', display_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Detection stopped.")

if __name__ == "__main__":
    main()