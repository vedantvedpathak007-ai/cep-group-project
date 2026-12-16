from ultralytics import YOLO
import cv2
import os

# Configuration
model_path = r"C:/Users/LOQ/Desktop/cep group project/runs/detect/plastic-yolo/runs/detect/train-enhanced/weights/best.pt"
video_path = r"C:/Users/LOQ/Desktop/cep group project/plastic-yolo/test_output.mp4"

print("=== Model Verification ===")
print(f"Model path: {model_path}")
print(f"Model exists: {os.path.exists(model_path)}")

if os.path.exists(model_path):
    print("✅ Model file found")
    try:
        print("Loading model...")
        model = YOLO(model_path)
        print("✅ Model loaded successfully")
        print(f"Model names: {model.names}")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
else:
    print("❌ Model file not found")

print("\n=== Video Processing Test ===")
print(f"Video path: {video_path}")
print(f"Video exists: {os.path.exists(video_path)}")

if os.path.exists(video_path):
    print("✅ Video file found")
    try:
        print("Opening video...")
        cap = cv2.VideoCapture(video_path)
        if cap.isOpened():
            print("✅ Video source accessible")

            # Process 5 frames to test
            frame_count = 0
            plastic_detections = 0

            while frame_count < 5 and cap.isOpened():
                ret, frame = cap.read()
                if ret:
                    frame_count += 1

                    # Run YOLO detection
                    results = model(frame, conf=0.5, verbose=False)

                    # Check for plastic detections
                    for box in results[0].boxes:
                        cls_id = int(box.cls[0])
                        cls_name = model.names[cls_id] if hasattr(model, 'names') else ''
                        if cls_name in ['Plastic bottle', 'Plastic bag', 'Plastic wrapper', 'Plastic container', 'Other plastic']:
                            plastic_detections += 1
                            # Draw bounding box
                            cv2.rectangle(frame, (int(box.xyxy[0][0]), int(box.xyxy[0][1])),
                                        (int(box.xyxy[0][2]), int(box.xyxy[0][3])),
                                        (0, 255, 0), 2)

                    # Show frame
                    cv2.imshow('Plastic Detection Test', frame)
                    if cv2.waitKey(1000) & 0xFF == ord('q'):
                        break
                else:
                    break

            cap.release()
            cv2.destroyAllWindows()
            print(f"✅ Processed {frame_count} frames")
            print(f"✅ Found {plastic_detections} plastic detection(s)")
        else:
            print("❌ Could not open video")
    except Exception as e:
        print(f"❌ Video processing failed: {e}")
else:
    print("❌ Video file not found")

print("\n=== Test Complete ===")