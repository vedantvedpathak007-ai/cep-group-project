import cv2
from ultralytics import YOLO

def main():
    print("=== SIMPLE DETECTION TEST ===")

    # Load the custom model
    model = YOLO('runs/detect/train/weights/best.pt')
    print(f"Model loaded. Classes: {list(model.names.values())}")

    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam")
        return

    print("Webcam opened. Starting detection...")
    print("Press 'q' to quit")

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        frame_count += 1

        # Run detection with very low threshold to see everything
        results = model(frame, conf=0.05, iou=0.45, verbose=False)

        # Count detections
        if len(results) > 0 and hasattr(results[0], 'boxes'):
            num_detections = len(results[0].boxes)
            if frame_count % 15 == 0:  # Print every 15 frames to avoid spam
                print(f"Frame {frame_count}: {num_detections} detections")

                # Show first few detections
                if num_detections > 0:
                    boxes = results[0].boxes.xyxy.cpu().numpy()
                    confs = results[0].boxes.conf.cpu().numpy()
                    clss = results[0].boxes.cls.cpu().numpy().astype(int)

                    for i in range(min(3, num_detections)):
                        x1, y1, x2, y2 = boxes[i]
                        conf = confs[i]
                        cls = clss[i]
                        class_name = model.names[cls] if cls in model.names else f"Class_{cls}"
                        print(f"  {class_name}: {conf:.3f} at [{int(x1)},{int(y1)},{int(x2)},{int(y2)}]")
        else:
            if frame_count % 15 == 0:
                print(f"Frame {frame_count}: 0 detections")

        # Always show the annotated frame
        annotated_frame = results[0].plot() if len(results) > 0 else frame
        cv2.imshow('Detection Test - Press q to quit', annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Test completed.")

if __name__ == "__main__":
    main()