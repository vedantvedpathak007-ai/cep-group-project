
---plastic_detection_test.py
import cv2
import numpy as np
import os
import time
from ultralytics import YOLO

# =============================
# USER‑CONFIGURED PATHS (CHANGE IF NEEDED)
# =============================
# These are the paths you confirmed exist:
MODEL_PATH = "C:/Users/LOQ/Desktop/plastic-yolo/runs/detect/train/weights/best.pt"
DATA_YAML_PATH = "C:/Users/LOQ/Desktop/plastic-yolo/data/taco/data.yaml"

# Detection parameters – start low to see if anything is detected at all
CONF_THRESH = 0.25      # confidence threshold
IOU_THRESH  = 0.45      # NMS threshold

# Visualisation – make boxes impossible to miss
BOX_THICK   = 3
FONT_SCALE  = 0.7
FONT_THICK  = 2# =============================
# STARTUP & VALIDATION
# =============================
print("=" * 60)
print("PLASTIC DETECTION TEST – VERIFYING MODEL & WEBCAM")
print("=" * 60)

# Check that the files exist
if not os.path.isfile(MODEL_PATH):
    print(f"ERROR: Model file not found at:\n{MODEL_PATH}")
    exit(1)
if not os.path.isfile(DATA_YAML_PATH):
    print(f"ERROR: Data yaml not found at:\n{DATA_YAML_PATH}")
    exit(1)

print(f"Model file    : {MODEL_PATH}")
print(f"Data yaml file: {DATA_YAML_PATH}")

# Load the YOLO model
print("\nLoading YOLO model ...")
try:
    model = YOLO(MODEL_PATH)
    print("Model loaded successfully.")
    if hasattr(model, "names"):
        print(f"Model classes: {model.names}")
    else:
        print("Model class names not available.")
except Exception as e:
    print(f"Failed to load model: {e}")
    exit(1)

# Try to open a webcam (indices 0, 1, 2)
print("\nOpening webcam ...")
cap = None
for idx in [0, 1, 2]:
    print(f"  Trying camera index {idx} …")
    cap = cv2.VideoCapture(idx)
    if cap.isOpened():
        print(f"Webcam opened on index {idx}.")
        break else:
        cap.release()

if cap is None or not cap.isOpened():
    print("ERROR: Could not open any webcam.")
    print("Close other apps using the camera, check Windows privacy settings,")
    print("or try a different USB port.")
    exit(1)

# Set a reasonable resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("\nStarting detection …")
print("Look for THICK GREEN BOXES around objects.")
print("Console output will show each detection.")
print("Press 'q' to quit, 's' to save a frame.")
print("-" * 60)

frame_count = 0
start_time = time.time()
total_detections = 0

# =============================
# MAIN LOOP
# =============================
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Warning: Failed to read frame from webcam.")
            time.sleep(0.1)
            continue

        frame_count += 1

        # Run YOLO detection
        results = model(frame, conf=CONF_THRESH, iou=IOU_THRESH, verbose=False)

        detections_this_frame = 0
        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()
            clss  = results[0].boxes.cls.cpu().numpy().astype(int)

            detections_this_frame = len(boxes)
            total_detections += detections_this_frame

            # Draw each detection for box, conf, cls in zip(boxes, confs, clss):
                x1, y1, x2, y2 = map(int, box)

                # Class name (fallback to numeric id if names missing)
                if hasattr(model, "names") and int(cls) < len(model.names):
                    name = model.names[int(cls)]
                else:
                    name = str(int(cls))

                label = f"{name}: {conf:.2f}"

                # Box colour – bright green (BGR)
                color = (0, 255, 0)

                # Draw thick rectangle
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, BOX_THICK)

                # Text background
                (tw, th), baseline = cv2.getTextSize(label,
                                                    cv2.FONT_HERSHEY_SIMPLEX,
                                                    FONT_SCALE, FONT_THICK)
                cv2.rectangle(frame,
                              (x1, y1 - th - baseline),
                              (x1 + tw, y1),
                              color,
                              thickness=cv2.FILLED)

                # Text
                cv2.putText(frame,
                            label,
                            (x1, y1 - baseline),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            FONT_SCALE,
                            (0, 0, 0),  # black text
                            FONT_THICK,
                            cv2.LINE_AA)

        # FPS overlay (updated every 30 frames)
        if frame_count % 30 == 0:
            elapsed = time.time() - start_time
            fps = frame_count / elapsed if elapsed > 0 else 0
            cv2.putText(frame,
                        f"FPS: {fps:.1f} Frames: {frame_count}  Dets: {total_detections}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 255),  # yellow 2,
                        cv2.LINE_AA)

        # Show the frame
        cv2.imshow("PLASTIC DETECTION TEST", frame)

        # Key handling
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\nQuit requested by user.")
            break
        elif key == ord('s'):
            fname = f"detection_save_{int(time.time())}.jpg"
            cv2.imwrite(fname, frame)
            print(f"Frame saved as {fname}")

except KeyboardInterrupt:
    print("\nInterrupted by user (Ctrl‑C).")
except Exception as e:
    print(f"\nUnexpected error: {e}")
    import traceback
    traceback.print_exc()
finally:
    # Cleanup
    print("\nReleasing resources …")
    cap.release()
    cv2.destroyAllWindows()

    # Final statistics
    elapsed_total = time.time() - start_time
    avg_fps = frame_count / elapsed_total if elapsed_total > 0 else 0
    print("=" * 60)
    print("TEST FINISHED")
    print(f"Frames processed : {frame_count}")
    print(f"Total detections : {total_detections}")
    print(f"Average FPS      : {avg_fps:.1f}")
    print(f"Elapsed time     : {elapsed_total:.1f} s")
    print("=" * 60)
    print("INTERPRETATION:")
    print("  • If you saw GREEN BOXES and console detections →")
    print("    your TACO model is working and the webcam is fine.")
    print("  • If you saw NO detections at all →")
    print("    check model validity, confidence threshold, or webcam feed.")
    print("  • Once detection works, we can add back the tracking/grid logic.")
    print("=" * 60)