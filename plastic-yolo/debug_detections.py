"""
Simple test to see what YOLO detects without any filtering
"""

import cv2
from ultralytics import YOLO
import os

def main():
    # Load model
    script_dir = os.path.dirname(os.path.abspath(__file__))
    weights_path = os.path.join(script_dir, 'runs', 'detect', 'train', 'weights', 'best.pt')

    print("Loading YOLO model...")
    if os.path.exists(weights_path):
        model = YOLO(weights_path)
        print("Custom model loaded")
    else:
        print("Custom model not found, using YOLOv8n")
        model = YOLO('yolov8n.pt')

    # Initialize webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return

    print("Starting raw detection test...")
    print("Press 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Run detection with very low confidence
        results = model(frame, conf=0.01, iou=0.1, verbose=False)

        # Print detection info
        if len(results) > 0 and hasattr(results[0], 'boxes') and len(results[0].boxes) > 0:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()
            clss = results[0].boxes.cls.cpu().numpy().astype(int)

            print(f"Frame: {len(boxes)} detections")
            for i in range(min(5, len(boxes))):  # Show first 5
                x1, y1, x2, y2 = boxes[i]
                conf = confs[i]
                cls = clss[i]
                # Try to get class name
                try:
                    name = model.names[cls] if hasattr(model, 'names') and cls in model.names else f"Class_{cls}"
                except:
                    name = f"Class_{cls}"
                print(f"  {name}: {conf:.3f} at [{int(x1)},{int(y1)},{int(x2)},{int(y2)}]")
        else:
            print("Frame: 0 detections")

        # Show frame with detections
        if len(results) > 0:
            annotated_frame = results[0].plot()
            cv2.imshow('Raw Detections', annotated_frame)
        else:
            cv2.imshow('Raw Detections', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()