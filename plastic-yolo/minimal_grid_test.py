"""
Minimal test: Draw grid on EVERY detection to verify the drawing mechanism works
"""

import cv2
import numpy as np
from ultralytics import YOLO
import os

# Grid appearance - make it very visible
GRID_COLOR = (0, 255, 255)         # Bright cyan
GRID_THICKNESS = 3                 # Thicker lines
GRID_SPACING = 15                  # Denser grid
GRID_ALPHA = 0.4                   # More opaque

def draw_grid_on_all_detections(frame, detections):
    """
    Draw grid on ALL detections - used for testing the drawing mechanism
    detections: numpy array of [x1, y1, x2, y2, class_id, confidence]
    """
    if len(detections) == 0:
        return frame

    h, w = frame.shape[:2]
    overlay = frame.copy()  # Create overlay for transparency effect

    for detection in detections:
        x1, y1, x2, y2, class_id, confidence = detection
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

    print("Starting MINIMAL GRID TEST...")
    print("This will draw grids on ALL detections to verify the drawing mechanism works")
    print("Press 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        # Run detection with very low confidence to see everything
        results = model(frame, conf=0.01, iou=0.45, verbose=False)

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

        # Draw grids on ALL detections (for testing)
        frame_with_grid = draw_grid_on_all_detections(frame.copy(), detections)

        # Show YOLO's original detections for comparison
        if len(results) > 0:
            annotated_frame = results[0].plot()  # YOLO's own visualization
            # Combine side by side for comparison
            combined = np.hstack((annotated_frame, frame_with_grid))
            cv2.imshow('LEFT: YOLO Detections | RIGHT: Grid on ALL detections', combined)
        else:
            cv2.imshow('Grid on ALL detections', frame_with_grid)

        # Print detection info
        if len(detections) > 0:
            print(f"[FRAME] {len(detections)} total detections")
            # Show first few detections
            for i in range(min(3, len(detections))):
                x1, y1, x2, y2, class_id, confidence = detections[i]
                class_name = model.names[int(class_id)] if int(class_id) in model.names else f"Class_{int(class_id)}"
                print(f"  {class_name}: {confidence:.3f}")
        else:
            print("[FRAME] 0 detections")

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Test completed.")

if __name__ == "__main__":
    main()