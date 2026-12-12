"""
Direct grid drawing on raw detections - bypass tracking and validation
"""

import cv2
import numpy as np
from ultralytics import YOLO
import os

# Grid appearance
GRID_COLOR = (0, 255, 255)         # Bright cyan - excellent visibility (BGR format)
GRID_THICKNESS = 2
GRID_SPACING = 18                  # Pixels between grid lines
GRID_ALPHA = 0.22                  # Grid transparency

def draw_grid_on_detections(frame, detections, class_names):
    """
    Draw grid on all detections that are plastic classes
    detections: numpy array of [x1, y1, x2, y2, class_id, confidence]
    """
    if len(detections) == 0:
        return frame

    # Plastic class IDs from our model (0,1,2,3,4)
    PLASTIC_CLASS_IDS = {0, 1, 2, 3, 4}

    h, w = frame.shape[:2]
    overlay = frame.copy()  # Create overlay for transparency effect

    for detection in detections:
        x1, y1, x2, y2, class_id, confidence = detection
        class_id = int(class_id)

        # Only draw grid for plastic classes
        if class_id not in PLASTIC_CLASS_IDS:
            continue

        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

        # Clamp to frame boundaries
        x1 = max(0, min(x1, w-1))
        y1 = max(0, min(y1, h-1))
        x2 = max(0, min(x2, w-1))
        y2 = max(0, min(y2, h-1))

        # Ensure valid box dimensions
        if x2 <= x1 or y2 <= y1:
            continue

        # Draw grid lines inside the bounding box
        # Vertical lines
        for x in range(x1 + GRID_SPACING, x2, GRID_SPACING):
            cv2.line(overlay, (x, y1), (x, y2), GRID_COLOR, GRID_THICKNESS)

        # Horizontal lines
        for y in range(y1 + GRID_SPACING, y2, GRID_SPACING):
            cv2.line(overlay, (x1, y), (x2, y), GRID_COLOR, GRID_THICKNESS)

    # Apply the overlay with transparency
    cv2.addWeighted(overlay, GRID_ALPHA, frame, 1 - GRID_ALPHA, 0, frame)

    return frame

def main():
    # Load model
    script_dir = os.path.dirname(os.path.abspath(__file__))
    weights_path = os.path.join(script_dir, 'runs', 'detect', 'train', 'weights', 'best.pt')

    print("Loading YOLO model...")
    if os.path.exists(weights_path):
        model = YOLO(weights_path)
        print(f"Custom model loaded from: {weights_path}")
        print(f"Classes: {list(model.names.values())}")
    else:
        print("Custom model not found, using YOLOv8n")
        model = YOLO('yolov8n.pt')

    # Initialize webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return

    print("Starting direct grid drawing test...")
    print("Press 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        # Run detection with low confidence to see more
        results = model(frame, conf=0.1, iou=0.45, verbose=False)

        # Extract detections: [x1, y1, x2, y2, class_id, confidence]
        if len(results) > 0 and hasattr(results[0], 'boxes'):
            boxes = results[0].boxes.xyxy.cpu().numpy()  # x1, y1, x2, y2
            confs = results[0].boxes.conf.cpu().numpy()  # confidence
            clss = results[0].boxes.cls.cpu().numpy().astype(int)  # class

            if len(boxes) > 0:
                detections = np.hstack((boxes, clss.reshape(-1, 1), confs.reshape(-1, 1)))
            else:
                detections = np.empty((0, 6))
        else:
            detections = np.empty((0, 6))

        # Draw grids on plastic detections
        frame_with_grid = draw_grid_on_detections(frame.copy(), detections, model.names)

        # Also show raw detections for comparison
        if len(results) > 0:
            annotated_frame = results[0].plot()  # YOLO's own visualization
            # Combine side by side for comparison
            combined = np.hstack((annotated_frame, frame_with_grid))
            cv2.imshow('Left: YOLO Detections | Right: Grid on Plastic', combined)
        else:
            cv2.imshow('Grid on Plastic', frame_with_grid)

        # Print detection count occasionally
        if len(detections) > 0:
            # Count plastic detections
            plastic_count = sum(1 for d in detections if int(d[4]) in {0,1,2,3,4})
            if plastic_count > 0:
                print(f"[DETECTION] {plastic_count} plastic objects detected")

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Test completed.")

if __name__ == "__main__":
    main()