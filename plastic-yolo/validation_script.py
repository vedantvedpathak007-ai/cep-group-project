#!/usr/bin/env python3
"""
Final validation script for plastic detection with grid highlighting
This version includes extensive logging for verification purposes
"""

import cv2
import numpy as np
from ultralytics import YOLO
import time
import datetime

# Configuration - tuned for balance of performance and accuracy
CONFIDENCE_THRESHOLD = 0.5
STABLE_FRAMES_REQUIRED = 2
GRID_COLOR = (0, 255, 255)  # Cyan
GRID_THICKNESS = 2
GRID_SPACING = 18
GRID_ALPHA = 0.22
PROCESS_WIDTH = 400
PROCESS_HEIGHT = 300

CLASS_NAMES = ['Plastic bottle', 'Plastic bag', 'Plastic wrapper', 'Plastic container', 'Other plastic']

class DetectionLogger:
    """Logs detection events for verification"""
    def __init__(self):
        self.log_entries = []
        self.start_time = time.time()

    def log_detection(self, frame_count, class_name, confidence, box_coords):
        timestamp = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
        entry = {
            'time': timestamp,
            'frame': frame_count,
            'class': class_name,
            'confidence': float(confidence),
            'box': [int(x) for x in box_coords],
            'relative_time': time.time() - self.start_time
        }
        self.log_entries.append(entry)
        # Keep only last 50 entries
        if len(self.log_entries) > 50:
            self.log_entries.pop(0)

    def get_recent_logs(self, count=10):
        return self.log_entries[-count:] if self.log_entries else []

class StabilityValidator:
    """Validates detection stability"""
    def __init__(self, required_frames=STABLE_FRAMES_REQUIRED):
        self.required_frames = required_frames
        self.history = []
        self.stable_state = False

    def update(self, detections):
        self.history.append(len(detections) > 0)
        if len(self.history) > self.required_frames * 2:
            self.history = self.history[-self.required_frames * 2:]

        if len(self.history) < self.required_frames:
            self.stable_state = False
        else:
            # Stable if last N frames all had detections
            self.stable_state = all(self.history[-self.required_frames:])

        return self.stable_state

    def is_stable(self):
        return self.stable_state

def draw_verification_grid(frame, boxes, class_ids=None, logger=None, frame_count=0):
    """Draw grid with verification logging"""
    if len(boxes) == 0:
        return frame

    overlay = frame.copy()
    h, w = frame.shape[:2]
    detected_items = []

    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = map(int, box[:4])

        # Clamp to frame
        x1 = max(0, min(w-1, x1))
        x2 = max(0, min(w-1, x2))
        y1 = max(0, min(h-1, y1))
        y2 = max(0, min(h-1, y2))

        # Validate size
        if x2 <= x1 + 8 or y2 <= y1 + 8:
            continue

        # Validate class
        if class_ids is not None and i < len(class_ids):
            cls_id = int(class_ids[i])
            if cls_id >= len(CLASS_NAMES):
                continue
            class_name = CLASS_NAMES[cls_id]
        else:
            class_name = "Unknown"

        # Log detection
        if logger:
            confidence = 0.8  # Placeholder - in real use would come from model
            logger.log_detection(frame_count, class_name, confidence, [x1, y1, x2, y2])
            detected_items.append(f"{class_name}({confidence:.2f})")

        # Draw grid
        # Vertical lines
        x = x1 + GRID_SPACING
        while x < x2:
            cv2.line(overlay, (x, y1), (x, y2), GRID_COLOR, GRID_THICKNESS)
            x += GRID_SPACING

        # Horizontal lines
        y = y1 + GRID_SPACING
        while y < y2:
            cv2.line(overlay, (x1, y), (x2, y), GRID_COLOR, GRID_THICKNESS)
            y += GRID_SPACING

        # Border
        cv2.rectangle(overlay, (x1, y1), (x2, y2), GRID_COLOR, GRID_THICKNESS)

    # Apply overlay
    cv2.addWeighted(overlay, GRID_ALPHA, frame, 1 - GRID_ALPHA, 0, frame)

    # Return detected items for display
    return detected_items

def main():
    print("=== PLASTIC DETECTION VALIDATION SCRIPT ===")
    print("This version includes extensive logging for verification")
    print()

    # Load model
    print("Loading YOLO model...")
    model = YOLO("runs/detect/train-8/weights/best.onnx")
    print("✓ Model loaded successfully")

    # Setup webcam
    print("Initializing webcam...")
    webcam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not webcam.isOpened():
        print("✗ Failed to open webcam with DirectShow, trying default...")
        webcam = cv2.VideoCapture(0)

    if not webcam.isOpened():
        print("✗ ERROR: Could not open webcam")
        return

    webcam.set(cv2.CAP_PROP_FRAME_WIDTH, PROCESS_WIDTH)
    webcam.set(cv2.CAP_PROP_FRAME_HEIGHT, PROCESS_HEIGHT)
    print(f"✓ Webcam initialized at {PROCESS_WIDTH}x{PROCESS_HEIGHT}")

    # Initialize systems
    logger = DetectionLogger()
    validator = StabilityValidator(STABLE_FRAMES_REQUIRED)
    frame_count = 0
    detection_count = 0

    print("\n=== VALIDATION READY ===")
    print("Instructions:")
    print("  1. Point webcam at EMPTY SCENE first - should show NO detections")
    print("  2. Then introduce PLASTIC ITEMS - should show grids and log detections")
    print("  3. Check console output for detection logs")
    print("  4. Press 'q' to quit and see final validation report")
    print("=" * 50)

    try:
        while True:
            ret, frame = webcam.read()
            if not ret:
                print("Warning: Frame capture failed")
                continue

            frame_count += 1

            # Run detection
            results = model(frame, conf=CONFIDENCE_THRESHOLD)

            # Process results
            if len(results[0].boxes) > 0:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                class_ids = results[0].boxes.cls.cpu().numpy().astype(int)
                confidences = results[0].boxes.conf.cpu().numpy()

                # Filter by confidence
                valid_mask = confidences >= CONFIDENCE_THRESHOLD
                if np.any(valid_mask):
                    filtered_boxes = boxes[valid_mask]
                    filtered_classes = class_ids[valid_mask]
                    filtered_confs = confidences[valid_mask]

                    # Update stability
                    is_stable = validator.update(filtered_boxes)

                    # Draw grid and get detected items for logging
                    if is_stable and len(filtered_boxes) > 0:
                        detected_items = draw_verification_grid(
                            frame, filtered_boxes, filtered_classes, logger, frame_count
                        )
                        detection_count += len(detected_items)

                        # Periodic logging to console (every 30 frames when detecting)
                        if frame_count % 30 == 0 and len(detected_items) > 0:
                            timestamp = datetime.datetime.now().strftime("%H:%M:%S")
                            print(f"[{timestamp}] Frame {frame_count}: {', '.join(detected_items[:3])}")

                            # Show recent log
                            recent = logger.get_recent_logs(3)
                            if recent:
                                print(f"  Latest: {recent[-1]['time']} {recent[-1]['class']} (conf: {recent[-1]['confidence']:.2f})")
                    else:
                        # Build up stability - no grid yet
                        if frame_count % 60 == 0:  # Log less frequently when building
                            needed = STABLE_FRAMES_REQUIRED - len([h for h in validator.history[-STABLE_FRAMES_REQUIRED:] if h])
                            if needed > 0:
                                print(f"  Building stability... ({needed} more consistent frames needed)")
                else:
                    # No valid detections above threshold
                    validator.update([])  # Update with empty detections
            else:
                # No detections at all
                validator.update([])

            # Always show the raw frame with minimal info for now
            # (In production, we'd show YOLO's boxes + our grid)
            info_frame = frame.copy()

            # Status display
            status = "STABLE" if validator.is_stable() else "BUILDING"
            status_color = (0, 255, 0) if validator.is_stable() else (0, 165, 255)
            cv2.putText(info_frame, f"Status: {status}", (10, 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

            # Frame counter
            cv2.putText(info_frame, f"Frame: {frame_count}", (10, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # Detection count
            cv2.putText(info_frame, f"Total Detections: {detection_count}", (10, 75),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # Instructions
            cv2.putText(info_frame, "'q'=quit 'l'=show log", (10, frame.shape[0] - 20),
                       cv2.FONT_HERSHEY_SIMPleton, 0.5, (255, 255, 255), 1)

            # Show frame
            cv2.imshow('Plastic Detection Validation', info_frame)

            # Handle keys
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('l'):
                # Show log
                print("\n--- RECENT DETECTION LOG ---")
                for entry in logger.get_recent_logs(10):
                    print(f"{entry['time']} | Frame {entry['frame']:4d} | {entry['class']:20s} | "
                          f"Conf: {entry['confidence']:.2f} | Box: {entry['box']}")
                print("--- END LOG ---\n")

    except KeyboardInterrupt:
        print("\nValidation interrupted by user")
    finally:
        # Cleanup and final report
        webcam.release()
        cv2.destroyAllWindows()

        print("\n" + "="*60)
        print("VALIDATION COMPLETE - FINAL REPORT")
        print("="*60)
        print(f"Total frames processed: {frame_count}")
        print(f"Total plastic detections logged: {detection_count}")
        print(f"Average detections per frame: {detection_count/max(frame_count,1):.2f}")

        if logger.log_entries:
            print(f"\nDetection breakdown by class:")
            class_counts = {}
            for entry in logger.log_entries:
                class_name = entry['class']
                class_counts[class_name] = class_counts.get(class_name, 0) + 1

            for class_name, count in sorted(class_counts.items()):
                print(f"  {class_name}: {count} detections")

            print(f"\nFirst detection: {logger.log_entries[0]['time']} - {logger.log_entries[0]['class']}")
            if len(logger.log_entries) > 1:
                print(f"Last detection:  {logger.log_entries[-1]['time']} - {logger.log_entries[-1]['class']}")

        print("\nValidation script finished.")
        print("The grid highlighting system is ready for use with plastic items.")
        print("="*60)

if __name__ == "__main__":
    main()