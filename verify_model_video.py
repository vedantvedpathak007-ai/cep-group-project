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

print("\n=== Video Processing Verification ===")
print(f"Video path: {video_path}")
print(f"Video exists: {os.path.exists(video_path)}")

if os.path.exists(video_path):
    print("✅ Video file found")
    try:
        print("Opening video...")
        cap = cv2.VideoCapture(video_path)
        if cap.isOpened():
            print("✅ Video source accessible")

            # Process video frames
            frame_count = 0
            detection_count = 0
            last_detection_time = time.time()

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1

                # Run YOLO detection
                results = model(frame, conf=0.5, verbose=False)

                # Check for plastic detections
                plastic_detected = False
                for box in results[0].boxes:
                    cls_id = int(box.cls[0])
                    cls_name = model.names[cls_id] if hasattr(model, 'names') else ''
                    if cls_name in ['Plastic bottle', 'Plastic bag', 'Plastic wrapper', 'Plastic container', 'Other plastic']:
                        plastic_detected = True
                        detection_count += 1
                        break

                # Performance monitoring
                if frame_count % 30 == 0:
                    elapsed = time.time() - last_detection_time
                    if elapsed > 0:
                        fps = 30 / elapsed
                        print(f"Processing: {frame_count} frames, FPS: {fps:.1f}, Detections: {detection_count}")
                        detection_count = 0
                    last_detection_time = time.time()

    except Exception as e:
        print(f"❌ Video processing failed: {e}")
        import traceback
        traceback.print_exc()
else:
    print("❌ Video file not found")

print("\n=== Verification Complete ===")