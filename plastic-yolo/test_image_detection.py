#!/usr/bin/env python3
"""
Test the improved plastic detection on a single image from the test_video_input folder.
This script will show what detections are found and whether they pass our plastic validation.
"""

import cv2
import numpy as np
import os
from ultralytics import YOLO

# Configuration (same as improved_detection.py)
CONFIDENCE_THRESHOLD = 0.10  # We use a low threshold to see what the model detects
NMS_THRESHOLD = 0.25
IOU_THRESHOLD = 0.3
STABLE_FRAMES_REQUIRED = 2
MAX_TRACKED_OBJECTS = 20
MAX_AGE = 30
GRID_COLOR = (0, 255, 255)
GRID_THICKNESS = 2
GRID_SPACING = 18
GRID_ALPHA = 0.22
PROCESS_WIDTH = 420
TARGET_FPS = 30
MIN_OBJECT_AREA_RATIO = 0.0003
MAX_OBJECT_AREA_RATIO = 0.8
MIN_ASPECT_RATIO = 0.05
MAX_ASPECT_RATIO = 20.0
CLASS_NAMES = ['Plastic bottle', 'Plastic bag', 'Plastic wrapper', 'Plastic container', 'Other plastic']

def is_valid_detection(box, frame_shape):
    """
    Validate if a detection is likely to be a plastic object
    More lenient for partial objects near frame edges
    """
    x1, y1, x2, y2 = box
    width = max(0, x2 - x1)
    height = max(0, y2 - y1)

    # Must have positive dimensions (even if tiny)
    if width <= 0 or height <= 0:
        return False

    frame_h, frame_w = frame_shape[:2]
    frame_area = frame_w * frame_h

    if frame_area == 0:
        return False

    # Area checks - very lenient to catch small/partial objects
    area = width * height
    area_ratio = area / frame_area

    # More lenient area requirements to allow very small areas for partial objects
    if area_ratio < MIN_OBJECT_AREA_RATIO or area_ratio > MAX_OBJECT_AREA_RATIO:
        return False  # Too small or too large

    # Aspect ratio checks - helps distinguish humans from plastic
    # Very lenient for varied shapes and partials
    if height > 0:
        aspect_ratio = width / height
        if aspect_ratio < MIN_ASPECT_RATIO or aspect_ratio > MAX_ASPECT_RATIO:
            return False  # Extreme aspect ratios unlikely for plastic

    # Additional check: reject detections that are almost certainly not plastic
    # Very wide and very short (like a horizon line) or very tall and very narrow
    if width > 0 and height > 0:
        if width > frame_w * 0.9 and height < frame_h * 0.1:  # Nearly full width, very short
            return False
        if height > frame_h * 0.9 and width < frame_w * 0.1:  # Nearly full height, very narrow
            return False

    return True

def main():
    print("Testing Improved Plastic Detection on a Single Image")
    print("=" * 55)

    # Load model
    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        weights_path = os.path.join(script_dir, 'runs', 'detect', 'train', 'weights', 'best.pt')
        if os.path.exists(weights_path):
            print(f"Loading custom model: {weights_path}")
            model = YOLO(weights_path)
        else:
            print("Custom model not found, using YOLOv8n (general purpose)")
            model = YOLO('yolov8n.pt')
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # Get the first image from test_video_input
    image_folder = os.path.join(script_dir, 'test_video_input')
    if not os.path.exists(image_folder):
        print(f"Image folder not found: {image_folder}")
        return

    image_files = sorted([f for f in os.listdir(image_folder) if f.endswith('.jpg')])
    if not image_files:
        print(f"No JPG images found in {image_folder}")
        return

    first_image = os.path.join(image_folder, image_files[0])
    print(f"Loading image: {first_image}")

    # Read the image
    frame = cv2.imread(first_image)
    if frame is None:
        print("Error: Could not read image")
        return

    print(f"Image shape: {frame.shape}")

    # Process at fixed width for consistent performance
    h, w = frame.shape[:2]
    if w != PROCESS_WIDTH:
        scale = PROCESS_WIDTH / w
        new_h = int(h * scale)
        process_frame = cv2.resize(frame, (PROCESS_WIDTH, new_h))
    else:
        process_frame = frame
        scale = 1.0

    # Run YOLO detection on the processed frame
    try:
        results = model(process_frame, conf=CONFIDENCE_THRESHOLD, iou=NMS_THRESHOLD, verbose=False)
    except Exception as e:
        print(f"Detection error: {e}")
        return

    # Extract detections: [x1, y1, x2, y2, class_id, confidence]
    if len(results) > 0 and hasattr(results[0], 'boxes'):
        boxes = results[0].boxes.xyxy.cpu().numpy()  # x1, y1, x2, y2
        confs = results[0].boxes.conf.cpu().numpy()  # confidence
        clss = results[0].boxes.cls.cpu().numpy().astype(int)  # class

        # Combine into detection array
        if len(boxes) > 0:
            detections = np.hstack((boxes, clss.reshape(-1, 1), confs.reshape(-1, 1)))
        else:
            detections = np.empty((0, 6))
    else:
        detections = np.empty((0, 6))

    print(f"\nRaw detections from model: {len(detections)}")
    if len(detections) > 0:
        print("First 5 raw detections (class_id, confidence):")
        for i in range(min(5, len(detections))):
            class_id = int(detections[i, 4])
            confidence = detections[i, 5]
            class_name = model.names[class_id] if hasattr(model, 'names') else str(class_id)
            print(f"  {class_name} (ID {class_id}): {confidence:.3f}")

    # Scale detections back to original frame size if we resized
    if scale != 1.0:
        detections[:, [0, 2]] /= scale  # x coordinates
        detections[:, [1, 3]] /= scale  # y coordinates

    # Validate detections and keep only valid ones
    validated_indices = []
    for i in range(len(detections)):
        if is_valid_detection(detections[i], frame.shape):
            validated_indices.append(i)

    valid_detections = detections[validated_indices] if len(validated_indices) > 0 else np.empty((0, 6))
    print(f"\nValid detections (after plastic validation): {len(valid_detections)}")
    if len(valid_detections) > 0:
        print("Valid detections (class_id, confidence):")
        for i in range(len(valid_detections)):
            class_id = int(valid_detections[i, 4])
            confidence = valid_detections[i, 5]
            # Use our CLASS_NAMES for plastic classes, fallback to model names
            if class_id < len(CLASS_NAMES):
                class_name = CLASS_NAMES[class_id]
            else:
                class_name = model.names.get(class_id, str(class_id)) if hasattr(model, 'names') else str(class_id)
            print(f"  {class_name} (ID {class_id}): {confidence:.3f}")

    # Now, let's simulate what the tracker would do with these detections (as if they were from a video stream)
    # We'll create a simple tracker state for demonstration
    print("\n--- Simulated Tracking State (for first frame) ---")
    if len(valid_detections) > 0:
        # For the first frame, each valid detection becomes a new tracked object with hit_streak=1
        print(f"Number of new tracked objects: {len(valid_detections)}")
        print("Objects would need to be detected again in the next frame to reach stability (hit_streak>=2)")
        print("Thus, no grids would be drawn on the first frame.")
    else:
        print("No valid detections, so no objects to track.")

    # Let's draw the valid detections on the image for visualization
    # We'll draw bounding boxes and labels for valid detections
    vis_frame = frame.copy()
    for det in valid_detections:
        x1, y1, x2, y2 = map(int, det[:4])
        class_id = int(det[4])
        confidence = det[5]

        # Use our CLASS_NAMES for plastic classes, fallback to model names
        if class_id < len(CLASS_NAMES):
            class_name = CLASS_NAMES[class_id]
        else:
            class_name = model.names.get(class_id, str(class_id)) if hasattr(model, 'names') else str(class_id)

        # Draw bounding box
        color = (0, 255, 0)  # Green for valid plastic detections
        cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)

        # Draw label
        label = f"{class_name}: {confidence:.2f}"
        (label_width, label_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(vis_frame, (x1, y1 - label_height - baseline),
                      (x1 + label_width, y1), color, -1)
        cv2.putText(vis_frame, label, (x1, y1 - baseline),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    # Save the visualization image
    output_path = os.path.join(script_dir, 'detection_vis_result.jpg')
    cv2.imwrite(output_path, vis_frame)
    print(f"\nSaved visualization image to: {output_path}")
    print("   Green boxes indicate detections that passed our plastic validation.")
    print("   In a live system, these would need to be detected again in the next frame")
    print("   to show a stable grid (requiring 2 consecutive detections).")

    print("\n" + "=" * 55)
    print("TEST COMPLETE")
    if len(valid_detections) > 0:
        print("✅ The detection system is capable of identifying plastic-like objects in the image.")
        print("   The improved validation criteria are working to filter detections.")
        print("   For live video, stability requires 2 consecutive detections per object.")
    else:
        print("⚠️  No plastic-like objects detected in this image with current settings.")
        print("   This could be due to:")
        print("   - The image not containing plastic items")
        print("   - The model not being trained for the specific plastic types")
        print("   - The confidence threshold being too low/high (we used 0.10)")
        print("   - Try adjusting CONFIDENCE_THRESHOLD in the script")

if __name__ == "__main__":
    main()