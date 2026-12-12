"""
Test the model and grid drawing on a static image
"""

import cv2
import numpy as np
from ultralytics import YOLO
import os

# Grid appearance
GRID_COLOR = (0, 255, 255)         # Bright cyan - excellent visibility (BGR format)
GRID_THICKNESS = 2
GRID_SPACING = 18                  # Pixels between grid lines
GRID_ALPHA = 0.22                  # Grid transparency (0.0 = transparent, 1.0 = opaque)

def draw_grid_on_detections(frame, detections, class_names):
    """
    Draw grid on detections that are plastic classes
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

    # Test on an image
    image_path = os.path.join(script_dir, 'bus.jpg')
    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        # Try to find any image
        import glob
        images = glob.glob(os.path.join(script_dir, '*.jpg'))
        if images:
            image_path = images[0]
            print(f"Using image: {image_path}")
        else:
            print("No image found for testing")
            return

    # Read image
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Failed to read image: {image_path}")
        return

    print(f"Processing image: {image_path}")

    # Run detection
    results = model(frame, conf=0.25, iou=0.45, verbose=False)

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

    print(f"Found {len(detections)} detections")

    # Draw grids on plastic detections
    frame_with_grid = draw_grid_on_detections(frame.copy(), detections, model.names)

    # Also show YOLO's original detections for comparison
    if len(results) > 0:
        annotated_frame = results[0].plot()  # YOLO's own visualization
        # Combine side by side for comparison
        combined = np.hstack((annotated_frame, frame_with_grid))
        # Save the result
        output_path = os.path.join(script_dir, 'detection_result.jpg')
        cv2.imwrite(output_path, combined)
        print(f"Saved comparison image to: {output_path}")
        # Also save the grid-only version
        grid_only_path = os.path.join(script_dir, 'grid_only.jpg')
        cv2.imwrite(grid_only_path, frame_with_grid)
        print(f"Saved grid-only image to: {grid_only_path}")
    else:
        output_path = os.path.join(script_dir, 'detection_result.jpg')
        cv2.imwrite(output_path, frame_with_grid)
        print(f"Saved image to: {output_path}")

    # Print detection details
    if len(detections) > 0:
        print("\nDetection details:")
        for i, detection in enumerate(detections):
            x1, y1, x2, y2, class_id, confidence = detection
            class_id = int(class_id)
            class_name = model.names[class_id] if class_id in model.names else f"Class_{class_id}"
            print(f"  {i}: {class_name} (conf: {confidence:.3f}) at box [{int(x1)}, {int(y1)}, {int(x2)}, {int(y2)}]")
    else:
        print("No detections found.")

    print("Test completed.")

if __name__ == "__main__":
    main()