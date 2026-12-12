from ultralytics import YOLO
import yaml
import os
import sys

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.utils.config import load_config

def train_model(dataset_yaml, model_name="yolov8n.pt", epochs=100, batch_size=16, imgsz=640, project="experiments/baseline", name="run1"):
    """Train YOLO model on plastic waste dataset."""
    
    # Load pretrained model
    model = YOLO(model_name)
    
    # Train the model
    results = model.train(
        data=dataset_yaml,
        epochs=epochs,
        batch=batch_size,
        imgsz=imgsz,
        project=project,
        name=name,
        patience=15,
        save=True,
        plots=True,
        device='cpu'  # Use CPU since no CUDA available
    )
    
    print(f"Training complete. Results saved to {project}/{name}")
    return results

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train YOLO model for plastic waste detection")
    parser.add_argument("--data", default="data/processed/dataset_v1/dataset.yaml", help="Path to dataset YAML")
    parser.add_argument("--model", default="yolov8n.pt", help="Model variant (yolov8n.pt, yolo11n.pt, etc)")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--project", default="experiments/baseline", help="Project directory")
    parser.add_argument("--name", default="run1", help="Experiment name")
    
    args = parser.parse_args()
    
    train_model(
        dataset_yaml=args.data,
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch,
        imgsz=args.imgsz,
        project=args.project,
        name=args.name
    )
