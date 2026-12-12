#!/usr/bin/env python3
"""
Real-time plastic waste detection using webcam or video input
Uses the exported ONNX model from YOLOv8n training
"""

import cv2
import numpy as np
from ultralytics import YOLO
import time

# Class names from your training
CLASS_NAMES = ['Plastic bottle', 'Plastic bag', 'Plastic wrapper', 'Plastic container', 'Other plastic']

def main():
    # Load the exported ONNX model
    model_path = "runs/detect/train-8/weights/best.onnx"

    print(f"Loading model from: {model_path}")
    model = YOLO(model_path)

    # Initialize webcam = cv2.VideoCapture(0)  # Change to video file path for video input

    if not webcam.isOpened():
        print("Error: Could not open webcam")
        return

    print("Real-time plastic waste detection started...")
    print("Press 'q' to quit")

    # For FPS calculation
    prev_time = 0

    while True:
        ret, frame = webcam.read()
        if not ret:
            print("Failed to grab frame")
            break

        # Run inference
        results = model(frame, conf=0.25)  # conf threshold

        # Process results
        annotated_frame = results[0].plot()

        # Calculate and display FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time > 0 else 0
        prev_time = curr_time

        cv2.putText(annotated_frame, f'FPS: {int(fps)}', (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Display detection counts
        if len(results[0].boxes) > 0:
            classes = results[0].boxes.cls.cpu().numpy().astype(int)
            unique, counts = np.unique(classes, return_counts=True)
            detection_text = []
            for cls_id, count in zip(unique, counts):
                if cls_id < len(CLASS_NAMES):
                    detection_text.append(f"{CLASS_NAMES[cls_id]}: {count}")

            y_pos = 60
            for text in detection_text:
                cv2.putText(annotated_frame, text, (10, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                y_pos += 25

        # Show the frame
        cv2.imshow('Plastic Waste Detection', annotated_frame)

        # Break on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup
    webcam.release()
    cv2.destroyAllWindows()
    print("Detection stopped.")

if __name__ == "__main__":
    main()