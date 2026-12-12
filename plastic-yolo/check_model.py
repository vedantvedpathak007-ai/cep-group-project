from ultralytics import YOLO
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
weights_path = os.path.join(script_dir, 'runs', 'detect', 'train', 'weights', 'best.pt')

print("Checking model...")
if os.path.exists(weights_path):
    model = YOLO(weights_path)
    print(f"Model loaded from: {weights_path}")
    print(f"Model names: {model.names}")
    print(f"Number of classes: {len(model.names)}")
else:
    print("Custom model not found")
    model = YOLO('yolov8n.pt')
    print(f"Using YOLOv8n model")
    print(f"Model names: {model.names}")
    print(f"Number of classes: {len(model.names)}")