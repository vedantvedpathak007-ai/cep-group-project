from ultralytics import YOLO
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

def evaluate_model(weights_path, dataset_yaml, split="test"):
    """Evaluate YOLO model on val or test split."""
    model = YOLO(weights_path)
    metrics = model.val(data=dataset_yaml, split=split, plots=True)
    
    print(f"\n--- Evaluation Results ({split} Split) ---")
    print(f"mAP@0.5: {metrics.results_dict['metrics/mAP50(B)']:.4f}")
    print(f"mAP@0.5:0.95: {metrics.results_dict['metrics/mAP50-95(B)']:.4f}")
    print(f"Precision: {metrics.results_dict['metrics/precision(B)']:.4f}")
    print(f"Recall: {metrics.results_dict['metrics/recall(B)']:.4f}")
    return metrics

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True, help="Path to weights (.pt)")
    parser.add_argument("--data", default="data/processed/dataset_v1/dataset.yaml")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    args = parser.parse_args()
    evaluate_model(args.weights, args.data, args.split)
