#!/usr/bin/env python3
"""
Enhanced real-time plastic waste detection with output saving capabilities
Supports webcam, video file, and image folder input
Can save annotated output video
Uses the exported ONNX model from YOLOv8n training
"""

import cv2
import numpy as np
from ultralytics import YOLO
import time
import argparse
import os
from pathlib import Path

# Class names from your training
CLASS_NAMES = ['Plastic bottle', 'Plastic bag', 'Plastic wrapper', 'Plastic container', 'Other plastic']


def draw_grid_on_boxes(frame, boxes, color=(0, 255, 255), thickness=1, grid_size=20):
    """
    Draw a grid pattern inside each bounding box to highlight the detected area.
    :param frame: image to draw on
    :param boxes: YOLO boxes tensor (xyxy format)
    :param color: BGR color for grid lines
    :param thickness: line thickness
    :param grid_size: spacing between grid lines in pixels
    """
    if boxes is None or len(boxes) == 0:
        return frame
    for box in boxes:
        # box format: x1, y1, x2, y2, confidence, class (but we only need xyxy)
        x1, y1, x2, y2 = map(int, box[:4])
        # Ensure coordinates are within frame
        h, w = frame.shape[:2]
        x1 = max(0, min(w-1, x1))
        x2 = max(0, min(w-1, x2))
        y1 = max(0, min(h-1, y1))
        y2 = max(0, min(h-1, y2))
        # Draw vertical lines
        for x in range(x1 + grid_size, x2, grid_size):
            cv2.line(frame, (x, y1), (x, y2), color, thickness)
        # Draw horizontal lines
        for y in range(y1 + grid_size, y2, grid_size):
            cv2.line(frame, (x1, y), (x2, y), color, thickness)
    return frame

def main():
    parser = argparse.ArgumentParser(description='Real-time plastic waste detection')
    parser.add_argument('--source', type=str, default='0',
                       help='Source: 0 for webcam, or path to video/image file/folder')
    parser.add_argument('--output', type=str, default=None,
                       help='Path to save output video (e.g., output.mp4)')
    parser.add_argument('--conf', type=float, default=0.25,
                       help='Confidence threshold (default: 0.25)')
    parser.add_argument('--show', action='store_true',
                       help='Display results in real-time window')
    parser.add_argument('--save-txt', action='store_true',
                       help='Save detection results to text files')

    args = parser.parse_args()

    # Load the exported ONNX model
    model_path = "runs/detect/train-8/weights/best.onnx"

    print(f"Loading model from: {model_path}")
    model = YOLO(model_path)

    # Determine source type
    is_webcam = args.source.isdigit() and int(args.source) >= 0
    is_video = not is_webcam and os.path.isfile(args.source)
    is_folder = not is_webcam and os.path.isdir(args.source)

    if is_webcam:
        cap = cv2.VideoCapture(int(args.source))
        print(f"Using webcam: {args.source}")
    elif is_video:
        cap = cv2.VideoCapture(args.source)
        print(f"Using video file: {args.source}")
    elif is_folder:
        print(f"Processing image folder: {args.source}")
        # Get all image files in folder
        image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
        image_files = []
        for ext in image_extensions:
            image_files.extend(Path(args.source).glob(f"*{ext}"))
            image_files.extend(Path(args.source).glob(f"*{ext.upper()}"))
        image_files = sorted(image_files)

        if not image_files:
            print(f"No image files found in {args.source}")
            return

        print(f"Found {len(image_files)} images to process")
        cap = None  # We'll handle images differently
    else:
        print(f"Invalid source: {args.source}")
        print("Use: 0 for webcam, or path to video file/image folder")
        return

    # Setup video writer if output is specified
    out = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        # Get properties from first frame/source
        if is_webcam or is_video:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read first frame")
                return
            height, width = frame.shape[:2]
            # Reset capture for webcam/video
            if is_webcam:
                cap = cv2.VideoCapture(int(args.source))
            elif is_video:
                cap = cv2.VideoCapture(args.source)
        else:
            # For folder, get properties from first image
            first_img = cv2.imread(str(image_files[0]))
            if first_img is None:
                print("Error: Could not read first image")
                return
            height, width = first_img.shape[:2]

        out = cv2.VideoWriter(args.output, fourcc, 20.0, (width, height))
        print(f"Saving output to: {args.output}")

    # Setup text file saving
    if args.save_txt:
        output_dir = Path(args.output).parent if args.output else Path("detections")
        output_dir.mkdir(exist_ok=True)
        print(f"Saving detection text files to: {output_dir}")

    frame_count = 0
    prev_time = 0

    print("Starting processing...")
    print("Press 'q' to quit early (if displaying)")

    try:
        if is_folder:
            # Process image folder
            for img_path in image_files:
                frame = cv2.imread(str(img_path))
                if frame is None:
                    print(f"Warning: Could not read {img_path}")
                    continue

                # Run inference
                results = model(frame, conf=args.conf)

                # Process results
                annotated_frame = results[0].plot()
                # Draw grid on detected boxes
                if len(results[0].boxes) > 0:
                    boxes_xyxy = results[0].boxes.xyxy.cpu().numpy()
                    annotated_frame = draw_grid_on_boxes(annotated_frame, boxes_xyxy)

                # Save text file if requested
                if args.save_txt and len(results[0].boxes) > 0:
                    txt_path = output_dir / f"{img_path.stem}.txt"
                    boxes = results[0].boxes
                    with open(txt_path, 'w') as f:
                        for box in boxes:
                            cls_id = int(box.cls.item())
                            conf = float(box.conf.item())
                            # YOLO format: class x_center y_center width height (normalized)
                            x1, y1, x2, y2 = box.xyxy[0].tolist()
                            x_center = (x1 + x2) / 2 / width
                            y_center = (y1 + y2) / 2 / height
                            box_width = (x2 - x1) / width
                            box_height = (y2 - y1) / height
                            f.write(f"{cls_id} {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f} {conf:.6f}\n")

                # Save to video if output specified
                if out:
                    out.write(annotated_frame)

                # Display if requested
                if args.show:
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

                    cv2.imshow('Plastic Waste Detection', annotated_frame)

                    # Break on 'q' key press
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break

                frame_count += 1
                if frame_count % 10 == 0:
                    print(f"Processed {frame_count}/{len(image_files)} images")

        else:
            # Process webcam or video
            while True:
                ret, frame = cap.read()
                if not ret:
                    if is_video:
                        print("End of video file reached")
                    else:
                        print("Failed to grab frame from webcam")
                    break

                # Run inference
                results = model(frame, conf=args.conf)

                # Process results
                annotated_frame = results[0].plot()
                # Draw grid on detected boxes
                if len(results[0].boxes) > 0:
                    boxes_xyxy = results[0].boxes.xyxy.cpu().numpy()
                    annotated_frame = draw_grid_on_boxes(annotated_frame, boxes_xyxy)

                # Save text file if requested
                if args.save_txt and len(results[0].boxes) > 0:
                    txt_path = output_dir / f"frame_{frame_count:06d}.txt"
                    boxes = results[0].boxes
                    with open(txt_path, 'w') as f:
                        for box in boxes:
                            cls_id = int(box.cls.item())
                            conf = float(box.conf.item())
                            # YOLO format: class x_center y_center width height (normalized)
                            x1, y1, x2, y2 = box.xyxy[0].tolist()
                            x_center = (x1 + x2) / 2 / frame.shape[1]
                            y_center = (y1 + y2) / 2 / frame.shape[0]
                            box_width = (x2 - x1) / frame.shape[1]
                            box_height = (y2 - y1) / frame.shape[0]
                            f.write(f"{cls_id} {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f} {conf:.6f}\n")

                # Save to video if output specified
                if out:
                    out.write(annotated_frame)

                # Display if requested
                if args.show:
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

                    cv2.imshow('Plastic Waste Detection', annotated_frame)

                    # Break on 'q' key press
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break

                frame_count += 1
                if frame_count % 30 == 0:
                    print(f"Processed {frame_count} frames")

    finally:
        # Cleanup
        if cap:
            cap.release()
        if out:
            out.release()
        if args.show:
            cv2.destroyAllWindows()
        print(f"Processing completed. Total frames processed: {frame_count}")
        if args.output:
            print(f"Output saved to: {args.output}")
        if args.save_txt:
            print(f"Detection text files saved to: {output_dir}")

if __name__ == "__main__":
    main()