"""
Auto-label TrashNet plastic images using the trained TACO model
This generates pseudo-labels that can be reviewed and corrected
"""

import os
from pathlib import Path
from ultralytics import YOLO
import shutil


def auto_label_trashnet():
    """
    Use trained TACO model to generate bounding boxes for TrashNet images
    These can be added to the training set after manual review
    """

    project_root = Path(__file__).parent

    # Paths
    model_path = project_root / "plastic-yolo" / "runs" / "detect" / "train-9" / "weights" / "best.pt"
    trashnet_plastic = project_root / "data" / "trashnet" / "Garbage classification" / "Garbage classification" / "plastic"

    output_dir = project_root / "plastic-yolo" / "data" / "trashnet_labeled"
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "images").mkdir(exist_ok=True)
    (output_dir / "labels").mkdir(exist_ok=True)

    print("=" * 60)
    print("AUTO-LABELING TRASHNET PLASTIC IMAGES")
    print("=" * 60)

    # Load trained model
    print(f"\nLoading trained model from: {model_path}")
    model = YOLO(str(model_path))
    print(f"Model classes: {model.names}")

    # Get all plastic images
    image_files = list(trashnet_plastic.glob("*.jpg"))
    print(f"\nFound {len(image_files)} TrashNet plastic images")

    # Run detection on all images
    print("\nRunning detection (this may take a few minutes)...")
    results = model(
        [str(img) for img in image_files],
        conf=0.25,  # Confidence threshold
        save=False,
        verbose=False
    )

    # Process results
    labeled_count = 0
    low_confidence = 0

    print("\nProcessing detections...")
    for img_path, result in zip(image_files, results):
        # Check if any detections
        if len(result.boxes) > 0:
            # Get image dimensions
            img_height, img_width = result.orig_shape

            # Convert to YOLO format
            yolo_labels = []
            for box in result.boxes:
                # Get class and confidence
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])

                # Get bounding box (xyxy format)
                x1, y1, x2, y2 = box.xyxy[0].tolist()

                # Convert to YOLO format (normalized center coordinates)
                x_center = (x1 + x2) / 2 / img_width
                y_center = (y1 + y2) / 2 / img_height
                width = (x2 - x1) / img_width
                height = (y2 - y1) / img_height

                # Add confidence as comment for review
                yolo_labels.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")

            # Copy image
            shutil.copy(img_path, output_dir / "images" / f"trashnet_{img_path.name}")

            # Save labels
            label_file = output_dir / "labels" / f"trashnet_{img_path.stem}.txt"
            with open(label_file, 'w') as f:
                f.write('\n'.join(yolo_labels))

            labeled_count += 1

            if confidence < 0.5:
                low_confidence += 1
        else:
            # No detection - create empty label file
            shutil.copy(img_path, output_dir / "images" / f"trashnet_{img_path.name}")
            label_file = output_dir / "labels" / f"trashnet_{img_path.stem}.txt"
            open(label_file, 'w').close()

    # Summary
    print("\n" + "=" * 60)
    print("AUTO-LABELING RESULTS")
    print("=" * 60)
    print(f"Total images processed: {len(image_files)}")
    print(f"Images with detections: {labeled_count}")
    print(f"Images with no detections: {len(image_files) - labeled_count}")
    print(f"Low confidence detections (< 0.5): {low_confidence}")

    print(f"\nOutput saved to: {output_dir}")
    print(f"  - Images: {output_dir / 'images'}")
    print(f"  - Labels: {output_dir / 'labels'}")

    print("\n" + "=" * 60)
    print("IMPORTANT: REVIEW THE LABELS!")
    print("=" * 60)
    print("1. Auto-generated labels may not be perfect")
    print("2. Review and correct labels in: " + str(output_dir / "labels"))
    print("3. Use a tool like LabelImg or CVAT for review")
    print("4. After review, add to training set:")

    # Create script to add to training set
    add_script = output_dir / "add_to_training.py"
    with open(add_script, 'w') as f:
        f.write(f'''"""
Add reviewed TrashNet labels to the enhanced training set
Run this after manually reviewing the auto-generated labels
"""

import shutil
from pathlib import Path

# Paths
trashnet_labeled = Path(r"{output_dir}")
enhanced_train = Path(r"{project_root / 'plastic-yolo' / 'data' / 'enhanced_plastic' / 'images' / 'train'}")
enhanced_labels = Path(r"{project_root / 'plastic-yolo' / 'data' / 'enhanced_plastic' / 'labels' / 'train'}")

# Copy images and labels
for img in (trashnet_labeled / "images").glob("*.jpg"):
    shutil.copy(img, enhanced_train / img.name)

for label in (trashnet_labeled / "labels").glob("*.txt"):
    shutil.copy(label, enhanced_labels / label.name)

print("TrashNet data added to training set!")
''')

    print(f"5. Run: python {add_script}")

    return output_dir


if __name__ == "__main__":
    try:
        output = auto_label_trashnet()
        print("\n✓ Auto-labeling complete!")
    except Exception as e:
        print(f"\n✗ Error during auto-labeling: {e}")
        import traceback
        traceback.print_exc()
