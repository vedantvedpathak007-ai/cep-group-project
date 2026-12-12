"""
Test plastic detection on a video file
"""

import cv2
import numpy as np
from collections import deque
import time
import os

# =============================
# CONFIGURATION - TUNE THESE VALUES
# =============================

# Detection settings - balanced for accuracy and false positive reduction
CONFIDENCE_THRESHOLD = 0.25        # Lowered to catch more detections including partials/weak signals
NMS_THRESHOLD = 0.45               # Non-maximum suppression threshold
IOU_THRESHOLD = 0.3                # IoU threshold for object matching/tracking

# Stability settings - prevents grid flickering
STABLE_FRAMES_REQUIRED = 2         # Need this many consecutive detections to show grid
MAX_TRACKED_OBJECTS = 20           # Maximum number of objects to track simultaneously
MAX_AGE = 30                       # Max frames before removing unseen object

# Grid appearance - optimized for visibility
GRID_COLOR = (0, 255, 255)         # Bright cyan - excellent visibility (BGR format)
GRID_THICKNESS = 2
GRID_SPACING = 18                  # Pixels between grid lines (slightly denser for better coverage)
GRID_ALPHA = 0.22                  # Grid transparency (0.0 = transparent, 1.0 = opaque)

# Performance settings
PROCESS_WIDTH = 420                # Process at this width (balance speed/detail)
TARGET_FPS = 30                    # Desired webcam FPS

# False positive filtering - adjusted for better partial object handling
MIN_OBJECT_AREA_RATIO = 0.0003     # Much reduced to detect tiny plastic fragments/wrapper edges
MAX_OBJECT_AREA_RATIO = 0.8        # Increased to allow larger objects and growing partial detections
MIN_ASPECT_RATIO = 0.05            # Very reduced to catch thin plastics (like wrapper edges)
MAX_ASPECT_RATIO = 20.0            # Very increased to catch varied partial shapes

# Class names for plastic items (customize based on your training)
CLASS_NAMES = [
    'Plastic bottle',
    'Plastic bag',
    'Plastic wrapper',
    'Plastic container',
    'Other plastic'
]

# =============================
# CORE CLASSES & FUNCTIONS
# =============================

class TrackedObject:
    """Represents a tracked plastic object with individual stability"""

    def __init__(self, obj_id, box, class_id, confidence):
        self.id = obj_id
        self.box = box.copy()  # [x1, y1, x2, y2]
        self.class_id = class_id
        self.confidence = confidence
        self.age = 0                   # Frames since first seen
        self.hits = 1                  # Total number of successful matches
        self.hit_streak = 0            # Consecutive successful matches (for stability)
        self.time_since_update = 0     # Frames since last update
        self.stable = False            # Whether object has reached stability
        self.stability_count = 0       # Counter for consecutive stable frames

    def update(self, new_box, new_class_id, new_confidence):
        """Update tracked object with new detection"""
        self.class_id = new_class_id
        self.confidence = new_confidence
        self.age = 0
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1

        # Update stability: object is stable after STABLE_FRAMES_REQUIRED consecutive hits
        if self.hit_streak >= STABLE_FRAMES_REQUIRED:
            self.stable = True
            self.stability_count = self.hit_streak
        else:
            # If we break the streak, reset stability tracking
            self.stable = False
            self.stability_count = 0

    def predict(self):
        """Age the object when no update (missed detection)"""
        self.age += 1
        self.time_since_update += 1
        self.hit_streak = 0  # Reset hit streak on missed detection (object possibly obscured)
        # For simplicity, we don't implement velocity prediction
        # In a more advanced version, we would use Kalman filter or similar

    def get_state(self):
        """Get current state for drawing"""
        return self.box.copy(), self.class_id, self.confidence, self.stable


def box_iou(box1, box2):
    """Calculate Intersection over Union (IoU) of two bounding boxes"""
    # Determine coordinates of intersection rectangle
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    # Compute area of intersection
    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    # Compute area of both boxes
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])

    # Compute IoU
    union = box1_area + box2_area - intersection
    iou = intersection / union if union > 0 else 0

    return iou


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


class MultiObjectStableTracker:
    """Tracks multiple plastic objects with individual stability tracking"""

    def __init__(self, max_age=MAX_AGE, min_hits=STABLE_FRAMES_REQUIRED,
                 iou_threshold=IOU_THRESHOLD, max_tracked=MAX_TRACKED_OBJECTS):
        self.max_age = max_age          # Max frames to keep object without update
        self.min_hits = min_hits       # Min hits to consider object for return
        self.iou_threshold = iou_threshold  # IoU threshold for matching
        self.max_tracked = max_tracked  # Maximum number of objects to track
        self.objects = {}              # Dictionary of tracked objects: {id: TrackedObject}
        self.next_id = 0                # Next available ID

    def update(self, detections, frame_shape=None):
        """
        Update tracked objects with new detections
        detections: numpy array of [x1, y1, x2, y2, class_id, confidence] or empty
        frame_shape: tuple of (height, width) for validation, optional
        Returns list of tracked objects that are stable (ready for grid display)
        """
        # If no detections, age all existing objects
        if len(detections) == 0:
            for obj in self.objects.values():
                obj.predict()
            # Remove old objects
            self.objects = {obj_id: obj for obj_id, obj in self.objects.items()
                           if obj.time_since_update <= self.max_age}
            # Return objects that are stable (have enough hits and recently updated)
            return [obj for obj in self.objects.values()
                   if obj.hits >= self.min_hits and obj.time_since_update <= 2]

        # Separate detection components
        boxes = detections[:, :4] if detections.shape[1] >= 4 else np.empty((0, 4))
        class_ids = detections[:, 4].astype(int) if detections.shape[1] >= 5 else np.empty((0,))
        confidences = detections[:, 5] if detections.shape[1] >= 6 else np.ones(len(boxes))

        # Validate detections and keep only valid ones
        validated_indices = []
        for i in range(len(boxes)):
            if is_valid_detection(boxes[i], frame_shape):
                validated_indices.append(i)

        if len(validated_indices) == 0:
            # No valid detections, age all objects
            for obj in self.objects.values():
                obj.predict()
            self.objects = {obj_id: obj for obj_id, obj in self.objects.items()
                           if obj.time_since_update <= self.max_age}
            return [obj for obj in self.objects.values()
                   if obj.hits >= self.min_hits and obj.time_since_update <= 2]

        valid_boxes = boxes[validated_indices]
        valid_class_ids = class_ids[validated_indices]
        valid_confidences = confidences[validated_indices]

        # If no existing objects, create new ones for all valid detections
        if len(self.objects) == 0:
            for i in range(len(valid_boxes)):
                obj = TrackedObject(self.next_id, valid_boxes[i],
                                  valid_class_ids[i], valid_confidences[i])
                self.objects[self.next_id] = obj
                self.next_id += 1
            # Limit total tracked objects
            if len(self.objects) > self.max_tracked:
                # Remove oldest objects
                sorted_items = sorted(self.objects.items(),
                                    key=lambda x: x[1].time_since_update, reverse=True)
                self.objects = dict(sorted_items[:self.max_tracked])
            return [obj for obj in self.objects.values() if obj.stable]

        # Match existing objects to new detections using IoU
        obj_ids = list(self.objects.keys())
        obj_list = list(self.objects.values())

        # Build IoU matrix
        iou_matrix = np.zeros((len(obj_list), len(valid_boxes)))
        for i, obj in enumerate(obj_list):
            for j, box in enumerate(valid_boxes):
                iou_matrix[i, j] = box_iou(obj.box, box)

        # Find matches using greedy algorithm (highest IoU first)
        matches = []
        for i in range(len(obj_list)):
            for j in range(len(valid_boxes)):
                if iou_matrix[i, j] >= self.iou_threshold:
                    matches.append((iou_matrix[i, j], i, j))

        matches.sort(key=lambda x: x[0], reverse=True)  # Highest IoU first

        matched_obj_indices = set()
        matched_det_indices = set()

        # Apply matches
        for iou, obj_idx, det_idx in matches:
            if obj_idx not in matched_obj_indices and det_idx not in matched_det_indices:
                # Match this object to this detection
                obj_list[obj_idx].update(
                    valid_boxes[det_idx],
                    valid_class_ids[det_idx],
                    valid_confidences[det_idx]
                )
                matched_obj_indices.add(obj_idx)
                matched_det_indices.add(det_idx)

        # Update unmatched existing objects (age them)
        for i, obj in enumerate(obj_list):
            if i not in matched_obj_indices:
                obj.predict()

        # Create new objects for unmatched detections
        for j in range(len(valid_boxes)):
            if j not in matched_det_indices:
                if len(self.objects) < self.max_tracked:
                    obj = TrackedObject(self.next_id, valid_boxes[j],
                                      valid_class_ids[j], valid_confidences[j])
                    self.objects[self.next_id] = obj
                    self.next_id += 1

        # Remove old objects (those not updated for too long)
        self.objects = {obj_id: obj for obj_id, obj in self.objects.items()
                       if obj.time_since_update <= self.max_age}

        # Return objects that are stable (have enough hits and recently updated)
        stable_objects = []
        for obj in self.objects.values():
            # Object is stable if it has enough hits and was seen recently (within last 1-2 frames)
            if obj.hits >= self.min_hits and obj.time_since_update <= 2:
                stable_objects.append(obj)

        return stable_objects


def draw_precise_grid(frame, tracked_objects):
    """
    Draw precise grid highlighting ONLY on stable tracked objects
    Grid appears exclusively inside detected plastic bounding boxes
    """
    if len(tracked_objects) == 0:
        return frame

    # Whitelist: only these class IDs are allowed to get a grid.
    # Adjust this list if you ever change the order in data.yaml.
    PLASTIC_CLASS_IDS = {0, 1, 2, 3, 4}   # bottle, bag, wrapper, container, other plastic

    h, w = frame.shape[:2]
    overlay = frame.copy()  # Create overlay for transparency effect

    for obj in tracked_objects:
        box, class_id, confidence, stable = obj.get_state()
        # Only draw grid for stable objects and for a plastic class
        if not stable or class_id not in PLASTIC_CLASS_IDS:
            continue

        x1, y1, x2, y2 = map(int, box)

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
    # Import ultralytics here to handle missing dependency gracefully
    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: Ultralytics not installed. Please install with:")
        print("pip install ultralytics")
        return

    # Define paths for custom model and data (relative to script location)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    weights_path = os.path.join(script_dir, 'runs', 'detect', 'train', 'weights', 'best.pt')
    data_yaml_path = os.path.join(script_dir, 'data', 'taco', 'data.yaml')

    # Load model
    print("Loading YOLO model...")
    try:
        # Check if custom trained model exists
        if os.path.exists(weights_path):
            print(f"Loading custom trained model from: {weights_path}")
            model = YOLO(weights_path)

            # Try to load class names from data.yaml if available
            if os.path.exists(data_yaml_path):
                import yaml
                with open(data_yaml_path, 'r') as f:
                    data = yaml.safe_load(f)
                custom_names = data.get('names', [])
                if custom_names:
                    # Update CLASS_NAMES with custom names if available
                    global CLASS_NAMES
                    CLASS_NAMES = custom_names
                    print(f"Loaded {len(CLASS_NAMES)} class names from data.yaml: {CLASS_NAMES}")
        else:
            print(f"Custom model not found at {weights_path}")
            print("Using pre-trained YOLOv8n model (will detect general objects, not specifically plastic)")
            print("To detect plastic specifically:")
            print("  1. Train a model first, or")
            print("  2. Place your best.pt file in:", weights_path)
            model = YOLO('yolov8n.pt')  # Will download if not present

    except Exception as e:
        print(f"Error loading model: {e}")
        print("Make sure you have internet connection to download YOLOv8n if needed.")
        return

    # Open video file
    video_path = os.path.join(script_dir, 'test_output.mp4')
    if not os.path.exists(video_path):
        print(f"Video file not found: {video_path}")
        # Try the other test video
        video_path = os.path.join(script_dir, 'test_video_from_images.mp4')
        if not os.path.exists(video_path):
            print(f"Also not found: {video_path}")
            return

    print(f"Opening video file: {video_path}")
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Error: Could not open video file")
        return

    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps if fps > 0 else 0
    print(f"Video properties: {fps} FPS, {frame_count} frames, {duration:.2f} seconds")

    print("Starting plastic detection on video...")
    print("=" * 60)
    print("FEATURES:")
    print("  ✓ Multiple plastic types tracking (no interference)")
    print("  ✓ Partial object detection (edges, occluded items)")
    print("  ✓ Stable grids (no flickering/jumping)")
    print("  ✓ Reduced false positives")
    print("  ✓ Optimized performance")
    print("=" * 60)
    print("CONTROLS:")
    print("  'q' - Quit application")
    print("  's' - Save current frame")
    print("  'r' - Reset tracker (if tracking gets stuck)")
    print("  'l' - Show recent detection log")
    print("  'f' - Toggle detailed FPS display")
    print("=" * 60)

    # Initialize multi-object tracker
    tracker = MultiObjectStableTracker()
    frame_idx = 0
    fps_history = deque(maxlen=30)
    detection_log = []
    last_log_time = 0
    show_detailed_fps = False
    prev_time = time.time()

    while True:
        # Capture frame-by-frame
        ret, frame = cap.read()

        if not ret:
            print("End of video or failed to capture frame")
            break

        # Resize frame for processing (maintain aspect ratio for display)
        display_frame = frame.copy()
        h, w = frame.shape[:2]

        # Process at fixed width for consistent performance
        if w != PROCESS_WIDTH:
            scale = PROCESS_WIDTH / w
            new_h = int(h * scale)
            process_frame = cv2.resize(frame, (PROCESS_WIDTH, new_h))
        else:
            process_frame = frame
            new_h = h
            scale = 1.0

        # Run YOLO detection on the processed frame
        try:
            results = model(process_frame, conf=CONFIDENCE_THRESHOLD,
                           iou=NMS_THRESHOLD, verbose=False)
        except Exception as e:
            print(f"Detection error: {e}")
            break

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

        # Scale detections back to original frame size if we resized
        if scale != 1.0:
            detections[:, [0, 2]] /= scale  # x coordinates
            detections[:, [1, 3]] /= scale  # y coordinates

        # Update tracker with raw detections
        tracked_objects = tracker.update(detections, process_frame.shape)

        # Log detections periodically (every 2 seconds if we have detections)
        current_time = time.time()
        if current_time - last_log_time > 2.0 and len(tracked_objects) > 0:
            timestamp = time.strftime("%H:%M:%S")
            class_names = [CLASS_NAMES[min(int(obj.class_id), len(CLASS_NAMES)-1)]
                          for obj in tracked_objects]
            log_entry = f"[{timestamp}] Frame {frame_idx}: {len(tracked_objects)} STABLE objects - {', '.join(class_names[:3])}"
            if len(tracked_objects) > 3:
                log_entry += f" (+{len(tracked_objects)-3} more)"
            detection_log.append(log_entry)
            if len(detection_log) > 5:  # Keep last 5 log entries
                detection_log.pop(0)
            last_log_time = current_time

            # Print to console for immediate feedback
            print(log_entry)

        # Create display frame with YOLO's default visualization
        if len(results) > 0:
            display_frame = results[0].plot()  # This includes boxes, labels, confidences
        else:
            display_frame = frame.copy()

        # OVERLAY our stable grid highlighting on tracked stable objects only
        if len(tracked_objects) > 0:
            display_frame = draw_precise_grid(display_frame, tracked_objects)

        # Calculate and track FPS
        curr_time = time.time()
        fps_current = 1.0 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
        fps_history.append(fps_current)
        prev_time = curr_time
        avg_fps = np.mean(fps_history) if len(fps_history) > 0 else 0

        # Prepare info text
        info_y = 30
        line_height = 25

        # FPS display
        fps_text = f'FPS: {avg_fps:.1f}'
        cv2.putText(display_frame, fps_text, (10, info_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Model info
        model_type = "Custom (TACO)" if os.path.exists(weights_path) else "YOLOv8n (General)"
        cv2.putText(display_frame, f'Model: {model_type}', (10, info_y + line_height),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        # Tracking counts
        tracked_count = len(tracker.objects) if hasattr(tracker, 'objects') else 0
        stable_count = len(tracked_objects)
        count_text = f'Tracked: {tracked_count} | Stable: {stable_count}'
        cv2.putText(display_frame, count_text, (10, info_y + 2*line_height),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Detection status
        if len(tracked_objects) == 0:
            status_text = "Status: SEARCHING..."
            status_color = (0, 165, 255)  # Orange
        else:
            status_text = f"Status: STABLE ✓ ({len(tracked_objects)} object{'s' if len(tracked_objects)!=1 else ''})"
            status_color = (0, 255, 0)  # Green
        cv2.putText(display_frame, status_text, (10, info_y + 3*line_height),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

        # Instructions (bottom)
        instruction_text = "'q'=quit 's'=save 'r'=reset 'l'=log 'f'=fps detail"
        cv2.putText(display_frame, instruction_text, (10, h - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Show the final frame
        cv2.imshow('Plastic Detection on Video - MULTI-OBJECT & PARTIAL SUPPORT', display_frame)

        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("Quitting...")
            break
        elif key == ord('s'):
            # Save current frame
            save_path = f"detection_frame_{int(time.time())}.jpg"
            cv2.imwrite(save_path, display_frame)
            print(f"[SAVED] {save_path}")
        elif key == ord('r'):
            # Reset tracker
            tracker = MultiObjectStableTracker()
            print("[RESET] Multi-object tracker cleared")
        elif key == ord('l'):
            # Show log
            print("\n--- RECENT DETECTION LOG ---")
            for entry in detection_log:
                print(entry)
            print("--- END LOG ---\n")
        elif key == ord('f'):
            # Toggle detailed FPS display
            show_detailed_fps = not show_detailed_fps
            print(f"[INFO] Detailed FPS display: {'ON' if show_detailed_fps else 'OFF'}")

        frame_idx += 1

    # Clean up
    cap.release()
    cv2.destroyAllWindows()
    print("Video released and windows closed.")
    print("Thank you for using the plastic detection system!")


if __name__ == "__main__":
    main()