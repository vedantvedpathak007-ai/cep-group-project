#!/usr/bin/env python3
"""
Simple test to verify plastic detection with grid highlighting
Focuses on: stability, no lag, correct grid placement
"""

import cv2
import numpy as np
from ultralytics import YOLO
import time

# Classes
CLASS_NAMES = ['Plastic bottle', 'Plastic bag', 'Plastic wrapper', 'Plastic container', 'Other plastic']

# Settings - optimized for stability and performance
CONF_THRESH = 0.5
STABLE_FRAMES_NEEDED = 2  # Need 2 consecutive frames for stability
GRID_COLOR = (0, 255, 255)  # Cyan
GRID_THICK = 2
GRID_SPACE = 22
GRID_ALPHA = 0.2
PROC_W, PROC_H = 420, 320  # Good balance of speed and accuracy

class SimpleStabilizer:
    """Simple detection stabilizer"""
    def __init__(self, needed_frames=STABLE_FRAMES_NEEDED):
        self.needed = needed_frames
        self.history = []  # True/False for detection in each frame
        self.stable_boxes = None

    def update(self, has_detection, boxes=None):
        self.history.append(has_detection)
        if len(self.history) > self.needed * 2:
            self.history = self.history[-self.needed * 2:]

        # Stable if last N frames all had detections
        if len(self.history) < self.needed:
            self.stable = False
            self.stable_boxes = None
        else:
            self.stable = all(self.history[-self.needed:])
            if self.stable and boxes is not None and len(boxes) > 0:
                self.stable_boxes = boxes.copy()
            else:
                self.stable_boxes = None

        return self.stable, self.stable_boxes

def draw_clean_grid(frame, boxes):
    """Draw clean, stable grid on boxes"""
    if boxes is None or len(boxes) == 0:
        return frame

    overlay = frame.copy()
    h, w = frame.shape[:2]

    for box in boxes:
        x1, y1, x2, y2 = map(int, box)
        # Clamp to frame
        x1 = max(0, min(w-2, x1))
        x2 = max(x1+1, min(w-1, x2))
        y1 = max(0, min(h-2, y1))
        y2 = max(y1+1, min(h-1, y2))

        # Skip if too small
        if x2 - x1 < 5 or y2 - y1 < 5:
            continue

        # Draw grid
        # Vertical
        x = x1 + GRID_SPACE
        while x < x2:
            cv2.line(overlay, (x, y1), (x, y2), GRID_COLOR, GRID_THICK)
            x += GRID_SPACE
        # Horizontal
        y = y1 + GRID_SPACE
        while y < y2:
            cv2.line(overlay, (x1, y), (x2, y), GRID_COLOR, GRID_THICK)
            y += GRID_SPACE
        # Border
        cv2.rectangle(overlay, (x1, y1), (x2, y2), GRID_COLOR, GRID_THICK)

    cv2.addWeighted(overlay, GRID_ALPHA, frame, 1 - GRID_ALPHA, 0, frame)
    return frame

def main():
    print("Initializing plastic detection test...")

    # Load model
    model = YOLO("runs/detect/train-8/weights/best.onnx")
    print("✓ Model loaded")

    # Webcam
    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cam.isOpened():
        cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("✗ Cannot open webcam")
        return

    cam.set(cv2.CAP_PROP_FRAME_WIDTH, PROC_W)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, PROC_H)
    print(f"✓ Webcam: {PROC_W}x{PROC_H}")

    stabilizer = SimpleStabilizer()
    frame_count = 0
    fps_times = []

    print("\n=== TEST INSTRUCTIONS ===")
    print("1. POINT CAMERA AT EMPTY SCENE FIRST")
    print("   - Should see: 'Status: WAITING' and NO grid")
    print("   - Console: 'Frame X: NO DETECTIONS'")
    print()
    print("2. THEN SHOW A PLASTIC ITEM (bottle, bag, etc.)")
    print("   - Should see: 'Status: STABLE' and GRID on item")
    print("   - Console: 'Frame X: DETECTED [item type]'")
    print("   - Grid should stay FIXED on item, not flicker/jump")
    print()
    print("3. MOVE ITEM SLOWLY - grid should move smoothly with it")
    print("4. REMOVE ITEM - should go back to waiting state")
    print()
    print("CONTROLS: 'q'=quit, 's'=save frame, 'r'=reset stabilizer")
    print("=" * 50)

    try:
        while True:
            start = time.time()
            ret, frame = cam.read()
            if not ret:
                print("Frame capture failed")
                time.sleep(0.01)
                continue

            frame_count += 1

            # Detect
            results = model(frame, conf=CONF_THRESH)
            has_det = len(results[0].boxes) > 0

            if has_det:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                class_ids = results[0].boxes.cls.cpu().numpy().astype(int)
                # Get first detection for logging
                if len(boxes) > 0:
                    first_cls = CLASS_NAMES[min(class_ids[0], len(CLASS_NAMES)-1)] if len(class_ids) > 0 else "unknown"
                    print(f"Frame {frame_count}: DETECTED {first_cls}")
                else:
                    print(f"Frame {frame_count}: DETECTION (no class)")
            else:
                if frame_count % 30 == 0:  # Log empty frames less frequently
                    print(f"Frame {frame_count}: NO DETECTIONS")

            # Update stabilizer
            is_stable, stable_boxes = stabilizer.update(has_det, boxes if has_det else None)

            # Visualize
            vis = results[0].plot()  # YOLO's boxes + labels
            if is_stable and stable_boxes is not None:
                vis = draw_clean_grid(vis, stable_boxes)

            # Info overlay
            status = "STABLE" if is_stable else "WAITING"
            color = (0, 255, 0) if is_stable else (0, 165, 255)
            cv2.putText(vis, f"Status: {status}", (10, 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            # FPS
            fps_times.append(time.time() - start)
            if len(fps_times) > 30:
                fps_times.pop(0)
            if len(fps_times) >= 5:
                avg_fps = 1.0 / (np.mean(fps_times))
                cv2.putText(vis, f"FPS: {avg_fps:.1f}", (10, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

            # Count
            count_text = f"Objects: {len(boxes) if has_det else 0}"
            cv2.putText(vis, count_text, (10, 75),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # Instructions
            cv2.putText(vis, "'q'=quit 's'=save 'r'=reset", (10, frame.shape[0]-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            cv2.imshow('Plastic Detection Test', vis)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                fname = f"test_frame_{frame_count:04d}.jpg"
                cv2.imwrite(fname, vis)
                print(f"[SAVED] {fname}")
            elif key == ord('r'):
                stabilizer = SimpleStabilizer()
                print("[RESET] Stabilizer cleared")

    except Exception as e:
        print(f"Error: {e}")
    finally:
        cam.release()
        cv2.destroyAllWindows()
        print("\nTest ended.")

if __name__ == "__main__":
    main()