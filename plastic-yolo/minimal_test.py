#!/usr/bin/env python3
"""
Minimal test to see if webcam and YOLO are working together
"""

import cv2
from ultralytics import YOLO

def main():
    print("Testing webcam and YOLO...")

    # Test webcam
    print("Opening webcam...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam")
        return
    print("Webcam opened successfully")

    # Test model loading
    print("Loading YOLO model...")
    try:
        model = YOLO('yolov8n.pt')  # Use nano model for fast testing
        print("YOLO model loaded successfully")
    except Exception as e:
        print(f"ERROR loading YOLO model: {e}")
        cap.release()
        return

    print("Starting detection loop (press 'q' to quit)...")
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        frame_count += 1
        if frame_count % 30 == 0:  # Print every 30 frames
            print(f"Processing frame {frame_count}")

        # Run detection
        results = model(frame, conf=0.25, verbose=False)

        # Check if we have detections
        if len(results) > 0 and hasattr(results[0], 'boxes'):
            num_boxes = len(results[0].boxes)
            if frame_count % 30 == 0:
                print(f"  Found {num_boxes} detections")
                if num_boxes > 0:
                    # Show first detection details
                    box = results[0].boxes[0]
                    cls = int(box.cls.item())
                    conf = float(box.conf.item())
                    xyxy = box.xyxy.tolist()  # Convert to list instead of item()
                    print(f"    First detection: class={cls}, conf={conf:.3f}, box={xyxy}")

        # Show annotated frame
        annotated_frame = results[0].plot()
        cv2.imshow('YOLO Detection Test', annotated_frame)

        # Break on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    print("Cleaning up...")
    cap.release()
    cv2.destroyAllWindows()
    print("Test completed successfully!")

if __name__ == "__main__":
    main()