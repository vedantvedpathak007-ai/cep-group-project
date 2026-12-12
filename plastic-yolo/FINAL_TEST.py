#!/usr/bin/env python3
"""
FINAL TEST: Simple webcam detection with grid overlay on plastic objects
This combines everything we know works:
- Uses the custom YOLO model trained on plastic
- Draws grids on ALL plastic detections (for testing)
- Very low confidence threshold to catch weak signals
- Simple and direct approach
"""

import cv2
import numpy as np
from ultralytics import YOLO
import os

# =============================
# CONFIGURATION
# =============================

# Model path
MODEL_PATH = 'runs/detect/train/weights/best.pt'

# Detection settings - VERY low to catch everything
CONFIDENCE_THRESHOLD = 0.01      # 1% confidence - will catch almost anything
IOU_THRESHOLD = 0.45             # Standard NMS threshold

# Grid appearance - HIGHLY visible
GRID_COLOR = (0, 255, 255)       # Bright cyan (BGR)
GRID_THICKNESS = 3               # Thick lines
GRID_SPACING = 15                # Densely spaced
GRID_ALPHA = 0.4                 # Quite opaque

# Plastic class IDs (from our trained model)
PLASTIC_CLASS_IDS = {0, 1, 2, 3, 4}  # bottle, bag, wrapper, container, other plastic

# =============================
# CORE FUNCTIONS
# =============================

def draw_grid_on_detections(frame, detections):
    """
    Draw grid on plastic detections
    detections: numpy array of [x1, y1, x2, y2, class_id, confidence]
    """
    if len(detections) == 0:
        return frame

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

# =============================
# MAIN EXECUTION
# =============================

def main():
    print("=" * 60)
    print("FINAL TEST: PLASTIC DETECTION WITH GRID OVERLAY")
    print("=" * 60)

    # Load model
    print("1. Loading YOLO model...")
    if os.path.exists(MODEL_PATH):
        model = YOLO(MODEL_PATH)
        print(f"   ✓ Custom model loaded from: {MODEL_PATH}")
        print(f"   ✓ Classes: {list(model.names.values())}")
    else:
        print(f"   ✗ Custom model NOT FOUND at {MODEL_PATH}")
        print("   Using YOLOv8n as fallback")
        model = YOLO('yolov8n.pt')

    # Open webcam
    print("\n2. Opening webcam...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("   ✗ ERROR: Could not open webcam")
        print("   Try changing the camera index in cv2.VideoCapture(0)")
        return
    print("   ✓ Webcam opened successfully")

    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\n3. Starting detection...")
    print("   Point your webcam at plastic items (bottles, bags, etc.)")
    print("   Grids will be drawn on ALL detected plastic objects")
    print("   Press 'q' to quit")
    print("-" * 60)

    frame_count = 0
    detection_count = 0

    try:
        while True:
            # Capture frame
            ret, frame = cap.read()
            if not ret:
                print("   Warning: Failed to grab frame")
                continue

            frame_count += 1

            # Run detection with very low confidence
            results = model(frame, conf=CONFIDENCE_THRESHOLD, iou=IOU_THRESHOLD, verbose=False)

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

            # Count plastic detections
            if len(detections) > 0:
                plastic_detections = [d for d in detections if int(d[4]) in PLASTIC_CLASS_IDS]
                if len(plastic_detections) > detection_count:
                    print(f"   Frame {frame_count}: {len(plastic_detections)} plastic objects detected")
                    detection_count = len(plastic_detections)

                    # Show first detection details for verification
                    if len(plastic_detections) > 0:
                        first = plastic_detections[0]
                        x1, y1, x2, y2, class_id, conf = first
                        class_name = model.names[int(class_id)] if int(class_id) in model.names else f"Class_{int(class_id)}"
                        print(f"     Example: {class_name} ({conf:.3f}) at [{int(x1)},{int(y1)},{int(x2)},{int(y2)}]")

            # Periodic status update
            if frame_count % 90 == 0:  # Every 3 seconds at 30fps
                print(f"   Status: Processed {frame_count} frames")

            # Create display frame
            display_frame = frame.copy()

            # Draw YOLO's bounding boxes and labels
            if len(results) > 0:
                display_frame = results[0].plot()

            # Draw our grid on plastic detections
            display_frame = draw_grid_on_detections(display_frame, detections)

            # Add status information
            status_text = f"Frame: {frame_count}"
            cv2.putText(display_frame, status_text, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            if len(detections) > 0:
                plastic_count = sum(1 for d in detections if int(d[4]) in PLASTIC_CLASS_IDS)
                status_text = f"Plastic Objects: {plastic_count}"
                cv2.putText(display_frame, status_text, (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            else:
                status_text = "No objects detected"
                cv2.putText(display_frame, status_text, (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # Instructions
            cv2.putText(display_frame, "'q' to quit", (10, 470),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # Show the frame
            cv2.imshow('PLASTIC DETECTION - GRID OVERLAY ON PLASTIC OBJECTS', display_frame)

            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n   User requested quit")
                break

    except KeyboardInterrupt:
        print("\n   Interrupted by user")
    except Exception as e:
        print(f"\n   Error occurred: {e}")
    finally:
        # Clean up
        print("\n4. Cleaning up...")
        cap.release()
        cv2.destroyAllWindows()
        print("   ✓ Webcam released")
        print("   ✓ Windows closed")

    print("\n" + "=" * 60)
    print("TEST COMPLETED")
    print("=" * 60)
    print(f"Total frames processed: {frame_count}")
    print("If you saw cyan grids on plastic objects, the system is working!")
    print("If not, check:")
    print("  1. Is webcam working? (Try other applications)")
    print("  2. Is there plastic in front of the camera?")
    print("  3. Try adjusting lighting")
    print("  4. The model might need retraining for your specific plastics")
    print("=" * 60)

if __name__ == "__main__":
    main()