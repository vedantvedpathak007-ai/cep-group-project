#!/usr/bin/env python3
"""
Test the model on the bus.jpg image to see what it detects.
"""

import cv2
from ultralytics import YOLO
import os

def main():
    # Load the model
    model_path = 'runs/detect/train/weights/best.pt'
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        return

    model = YOLO(model_path)
    print(f"Model loaded. Classes: {list(model.names.values())}")

    # Load the image
    image_path = 'bus.jpg'
    if not os.path.exists(image_path):
        print(f"Image not found at {image_path}")
        return

    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Failed to read image {image_path}")
        return

    print(f"Image shape: {frame.shape}")

    # Run inference with a low confidence threshold to see detections
    results = model(frame, conf=0.1, iou=0.45, verbose=False)

    # Process results
    if len(results) > 0 and hasattr(results[0], 'boxes'):
        boxes = results[0].boxes.xyxy.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()
        clss = results[0].boxes.cls.cpu().numpy().astype(int)

        print(f"Number of detections: {len(boxes)}")
        for i in range(len(boxes)):
            x1, y1, x2, y2 = boxes[i]
            conf = confs[i]
            cls = clss[i]
            class_name = model.names[cls] if cls in model.names else f"Class_{cls}"
            print(f"  Detection {i}: {class_name} (confidence: {conf:.3f}) at box [{int(x1)}, {int(y1)}, {int(x2)}, {int(y2)}]")
    else:
        print("No detections found.")

    # Save the image with detections drawn
    if len(results) > 0:
        annotated_frame = results[0].plot()
        output_path = 'bus_detection_result.jpg'
        cv2.imwrite(output_path, annotated_frame)
        print(f"Saved annotated image to {output_path}")
    else:
        print("No detections to annotate.")

if __name__ == "__main__":
    main()