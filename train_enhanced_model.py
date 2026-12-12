"""
Train Enhanced Plastic Detection Model
Uses expanded dataset with more TACO and TrashNet images
"""

from ultralytics import YOLO
from pathlib import Path
import yaml


def train_enhanced_model(epochs=100, batch_size=16, img_size=640):
    """
    Train YOLOv8 model on enhanced plastic dataset

    Args:
        epochs: Number of training epochs (default: 100)
        batch_size: Batch size (default: 16)
        img_size: Image size (default: 640)
    """

    project_root = Path(__file__).parent

    # Paths
    enhanced_data_yaml = project_root / "plastic-yolo" / "data" / "enhanced_plastic" / "data.yaml"
    base_model = project_root / "yolov8n.pt"
    previous_best = project_root / "plastic-yolo" / "runs" / "detect" / "train-9" / "weights" / "best.pt"

    print("=" * 70)
    print("ENHANCED PLASTIC DETECTION MODEL TRAINING")
    print("=" * 70)

    # Check if enhanced dataset exists
    if not enhanced_data_yaml.exists():
        print("\n❌ Enhanced dataset not found!")
        print("Please run dataset preparation first:")
        print("   python prepare_enhanced_dataset.py")
        return None

    # Load dataset config
    with open(enhanced_data_yaml, 'r') as f:
        data_config = yaml.safe_load(f)

    print(f"\n📊 Dataset Configuration:")
    print(f"   Training path: {data_config['train']}")
    print(f"   Validation path: {data_config['val']}")
    print(f"   Number of classes: {data_config['nc']}")
    print(f"   Classes: {data_config['names']}")

    # Count images
    train_images = len(list(Path(data_config['train']).glob("*.jpg")))
    val_images = len(list(Path(data_config['val']).glob("*.jpg")))

    print(f"\n📈 Dataset Size:")
    print(f"   Training images: {train_images}")
    print(f"   Validation images: {val_images}")
    print(f"   Total: {train_images + val_images} images")

    # Compare with previous training
    previous_train = 605  # From current TACO dataset
    increase = ((train_images + val_images) - previous_train) / previous_train * 100

    print(f"\n📊 Improvement over previous training:")
    print(f"   Previous: {previous_train} images")
    print(f"   New: {train_images + val_images} images")
    print(f"   Increase: {increase:.1f}%")

    # Choose starting model
    print(f"\n🤖 Model Selection:")

    if previous_best.exists():
        print(f"   ✓ Found trained model: {previous_best}")
        print(f"   ✓ Using transfer learning from previous best model")
        model_path = previous_best
        model_type = "transfer"
    elif base_model.exists():
        print(f"   ✓ Using base model: {base_model}")
        model_path = base_model
        model_type = "base"
    else:
        print(f"   ⚠ No local model found, will download YOLOv8n")
        model_path = "yolov8n.pt"
        model_type = "download"

    # Load model
    print(f"\n🔧 Loading model...")
    model = YOLO(str(model_path))

    if model_type == "transfer":
        print(f"   ✓ Loaded previous best model")
        print(f"   ✓ Transfer learning enabled")
    elif model_type == "base":
        print(f"   ✓ Loaded YOLOv8n base model")

    # Training configuration
    print(f"\n⚙️  Training Configuration:")
    print(f"   Epochs: {epochs}")
    print(f"   Batch size: {batch_size}")
    print(f"   Image size: {img_size}")
    print(f"   Device: auto (GPU if available)")

    # Start training
    print(f"\n🚀 Starting training...")
    print("=" * 70)

    try:
        results = model.train(
            data=str(enhanced_data_yaml),
            epochs=epochs,
            batch=batch_size,
            imgsz=img_size,
            project="plastic-yolo/runs/detect",
            name="train-enhanced",
            exist_ok=True,
            pretrained=True if model_type != "transfer" else False,
            optimizer='auto',
            verbose=True,
            seed=42,
            deterministic=True,
            save=True,
            save_period=10,  # Save every 10 epochs
            device='',  # Auto-detect
            workers=8,
            patience=50,  # Early stopping patience
            amp=True,  # Automatic Mixed Precision
            close_mosaic=10,
            lr0=0.01,  # Initial learning rate
            lrf=0.01,  # Final learning rate
            momentum=0.937,
            weight_decay=0.0005,
            warmup_epochs=3,
            warmup_momentum=0.8,
            warmup_bias_lr=0.1,
            box=7.5,  # Box loss gain
            cls=0.5,  # Classification loss gain
            dfl=1.5,  # Distribution focal loss gain
        )

        print("\n" + "=" * 70)
        print("✅ TRAINING COMPLETE!")
        print("=" * 70)

        # Display results
        print(f"\n📊 Final Results:")
        print(f"   Best model saved to: {results.save_dir / 'weights' / 'best.pt'}")
        print(f"   Last model saved to: {results.save_dir / 'weights' / 'last.pt'}")

        # Try to load and display metrics
        try:
            import pandas as pd
            results_csv = results.save_dir / 'results.csv'
            if results_csv.exists():
                df = pd.read_csv(results_csv)
                final_metrics = df.iloc[-1]

                print(f"\n📈 Final Metrics (epoch {int(final_metrics['epoch'])}):")
                print(f"   mAP50: {final_metrics['metrics/mAP50(B)']:.4f}")
                print(f"   mAP50-95: {final_metrics['metrics/mAP50-95(B)']:.4f}")
                print(f"   Precision: {final_metrics['metrics/precision(B)']:.4f}")
                print(f"   Recall: {final_metrics['metrics/recall(B)']:.4f}")
        except Exception as e:
            print(f"   Note: Could not load final metrics: {e}")

        # Update live detection script
        print(f"\n🔄 Updating live detection script...")
        new_weights = results.save_dir / 'weights' / 'best.pt'
        print(f"   New model path: {new_weights}")
        print(f"   Run: python plastic-yolo/live_detect.py")

        return results

    except Exception as e:
        print("\n" + "=" * 70)
        print("❌ TRAINING FAILED!")
        print("=" * 70)
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return None


def compare_models():
    """Compare old vs new model performance"""

    project_root = Path(__file__).parent

    old_model_path = project_root / "plastic-yolo" / "runs" / "detect" / "train-9" / "weights" / "best.pt"
    new_model_path = project_root / "plastic-yolo" / "runs" / "detect" / "train-enhanced" / "weights" / "best.pt"

    print("=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)

    if not old_model_path.exists():
        print("❌ Old model not found")
        return

    if not new_model_path.exists():
        print("❌ New model not found. Train the enhanced model first.")
        return

    # Load results
    import pandas as pd

    old_results = project_root / "plastic-yolo" / "runs" / "detect" / "train-9" / "results.csv"
    new_results = project_root / "plastic-yolo" / "runs" / "detect" / "train-enhanced" / "results.csv"

    old_df = pd.read_csv(old_results)
    new_df = pd.read_csv(new_results)

    print("\n📊 Performance Comparison:")
    print("-" * 70)
    print(f"{'Metric':<25} {'Old Model':<20} {'New Model':<20} {'Improvement':<20}")
    print("-" * 70)

    metrics = [
        ('mAP50', 'metrics/mAP50(B)'),
        ('mAP50-95', 'metrics/mAP50-95(B)'),
        ('Precision', 'metrics/precision(B)'),
        ('Recall', 'metrics/recall(B)')
    ]

    for metric_name, metric_key in metrics:
        old_val = old_df[metric_key].iloc[-1]
        new_val = new_df[metric_key].iloc[-1]
        improvement = ((new_val - old_val) / old_val) * 100

        print(f"{metric_name:<25} {old_val:<20.4f} {new_val:<20.4f} {improvement:>+.2f}%")

    print("-" * 70)

    # Model sizes
    old_size = old_model_path.stat().st_size / (1024 * 1024)
    new_size = new_model_path.stat().st_size / (1024 * 1024)

    print(f"\n💾 Model Size:")
    print(f"   Old: {old_size:.2f} MB")
    print(f"   New: {new_size:.2f} MB")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Train Enhanced Plastic Detection Model')
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--batch', type=int, default=16, help='Batch size')
    parser.add_argument('--img-size', type=int, default=640, help='Image size')
    parser.add_argument('--compare', action='store_true', help='Compare old and new models')

    args = parser.parse_args()

    if args.compare:
        compare_models()
    else:
        results = train_enhanced_model(
            epochs=args.epochs,
            batch_size=args.batch,
            img_size=args.img_size
        )

        if results:
            print("\n✓ Training completed successfully!")
            print("Run 'python train_enhanced_model.py --compare' to see improvement")
