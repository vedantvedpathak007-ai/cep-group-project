import os
import torch

model_path = r"C:/Users/LOQ/Desktop/cep group project/runs/detect/plastic-yolo/runs/detect/train-enhanced/weights/best.pt"

print(f"Checking model existence: {os.path.exists(model_path)}")

if os.path.exists(model_path):
    print("Model file exists")
    # Try to load the model
    try:
        model = torch.load(model_path, map_location='cpu')
        print("Model loaded successfully")
    except Exception as e:
        print(f"Error loading model: {e}")
else:
    print("Model file does not exist")