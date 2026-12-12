from ultralytics import YOLO

def export_model(weights_path, format="onnx"):
    """Export trained YOLO model to ONNX or other formats for edge deployment."""
    model = YOLO(weights_path)
    
    # Export model
    model.export(format=format, imgsz=640)
    print(f"Model exported to {format} format")
    
    return True

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Export YOLO model for deployment")
    parser.add_argument("--weights", required=True, help="Path to trained weights (.pt)")
    parser.add_argument("--format", default="onnx", choices=["onnx", "ncnn", "tflite"], help="Export format")
    args = parser.parse_args()
    
    export_model(args.weights, args.format)
