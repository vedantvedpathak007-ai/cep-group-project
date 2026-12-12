"""
Enhanced Dataset Preparation for Plastic Detection
Combines TACO and TrashNet datasets for improved accuracy
"""

import os
import shutil
import json
from pathlib import Path
import yaml

def prepare_enhanced_dataset():
    """
    Prepare enhanced dataset by combining:
    1. All available TACO images (currently 605 used, 228 more available)
    2. TrashNet plastic images (482 images) - need YOLO format conversion
    """

    # Define paths
    project_root = Path(__file__).parent
    taco_master = project_root / "plastic-yolo" / "TACO-master"
    taco_current = project_root / "plastic-yolo" / "data" / "taco"
    trashnet_path = project_root / "data" / "trashnet" / "Garbage classification" / "Garbage classification"

    # Output directory for enhanced dataset
    enhanced_data = project_root / "plastic-yolo" / "data" / "enhanced_plastic"
    enhanced_data.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("ENHANCED PLASTIC DETECTION DATASET PREPARATION")
    print("=" * 60)

    # Step 1: Analyze available data
    print("\n1. ANALYZING AVAILABLE DATA")
    print("-" * 60)

    # TACO data
    taco_used_train = len(list(taco_current.glob("images/train/*.jpg")))
    taco_used_val = len(list(taco_current.glob("images/val/*.jpg")))
    taco_available = len(list(taco_master.glob("data/images/*/*.jpg")))

    print(f"TACO Dataset:")
    print(f"  - Currently used: {taco_used_train} train + {taco_used_val} val = {taco_used_train + taco_used_val}")
    print(f"  - Available in TACO-master: {taco_available}")
    print(f"  - Unused images available: {taco_available - taco_used_train - taco_used_val}")

    # TrashNet data
    trashnet_plastic = len(list((trashnet_path / "plastic").glob("*.jpg")))
    print(f"\nTrashNet Dataset:")
    print(f"  - Plastic images: {trashnet_plastic}")
    print(f"  - Note: These are classification images, need YOLO format conversion")

    # Step 2: Copy existing TACO data
    print("\n2. COPYING EXISTING TACO DATA")
    print("-" * 60)

    # Create directory structure
    (enhanced_data / "images" / "train").mkdir(parents=True, exist_ok=True)
    (enhanced_data / "images" / "val").mkdir(parents=True, exist_ok=True)
    (enhanced_data / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (enhanced_data / "labels" / "val").mkdir(parents=True, exist_ok=True)

    # Copy existing TACO train data
    print("Copying TACO train data...")
    for img in taco_current.glob("images/train/*.jpg"):
        shutil.copy(img, enhanced_data / "images" / "train" / img.name)

    for label in taco_current.glob("labels/train/*.txt"):
        shutil.copy(label, enhanced_data / "labels" / "train" / label.name)

    # Copy existing TACO val data
    print("Copying TACO val data...")
    for img in taco_current.glob("images/val/*.jpg"):
        shutil.copy(img, enhanced_data / "images" / "val" / img.name)

    for label in taco_current.glob("labels/val/*.txt"):
        shutil.copy(label, enhanced_data / "labels" / "val" / label.name)

    print(f"[OK] Copied {taco_used_train + taco_used_val} TACO images")

    # Step 3: Add remaining TACO images
    print("\n3. ADDING REMAINING TACO IMAGES")
    print("-" * 60)

    # Find TACO images not yet used
    used_images = set([img.name for img in taco_current.glob("images/train/*.jpg")])
    used_images.update([img.name for img in taco_current.glob("images/val/*.jpg")])

    # Check TACO annotations for unused images
    annotations_file = taco_master / "data" / "annotations.json"
    if annotations_file.exists():
        print(f"Processing TACO annotations from {annotations_file}")

        with open(annotations_file, 'r') as f:
            taco_data = json.load(f)

        # Map category IDs to plastic categories
        # TACO categories: We'll map them to our 5 plastic classes
        categories = {cat['id']: cat['name'] for cat in taco_data['categories']}

        # Plastic-related category IDs from TACO
        plastic_keywords = ['plastic', 'bottle', 'bag', 'wrapper', 'container', 'cup', 'lid']

        # Get all images with plastic annotations
        added_count = 0
        for img_info in taco_data['images']:
            img_name = img_info['file_name'].split('/')[-1]

            # Skip if already used
            if img_name in used_images:
                continue

            # Get annotations for this image
            img_id = img_info['id']
            annotations = [ann for ann in taco_data['annotations'] if ann['image_id'] == img_id]

            # Check if any annotation is plastic-related
            has_plastic = False
            for ann in annotations:
                cat_name = categories.get(ann['category_id'], '').lower()
                if any(keyword in cat_name for keyword in plastic_keywords):
                    has_plastic = True
                    break

            if has_plastic and annotations:
                # Copy image
                src_img = taco_master / "data" / img_info['file_name']
                if src_img.exists():
                    # Add to training set (80% train, 20% val)
                    subset = "train" if hash(img_name) % 5 != 0 else "val"

                    dst_img = enhanced_data / "images" / subset / img_name
                    shutil.copy(src_img, dst_img)

                    # Convert annotations to YOLO format
                    yolo_labels = []
                    for ann in annotations:
                        cat_name = categories.get(ann['category_id'], '').lower()

                        # Map to our 5 classes
                        if 'bottle' in cat_name:
                            class_id = 0  # Plastic bottle
                        elif 'bag' in cat_name:
                            class_id = 1  # Plastic bag
                        elif 'wrapper' in cat_name or 'wrapper' in cat_name:
                            class_id = 2  # Plastic wrapper
                        elif 'container' in cat_name:
                            class_id = 3  # Plastic container
                        else:
                            class_id = 4  # Other plastic

                        # Convert bbox from [x, y, width, height] to YOLO format [x_center, y_center, width, height] normalized
                        bbox = ann['bbox']
                        img_width = img_info['width']
                        img_height = img_info['height']

                        x_center = (bbox[0] + bbox[2] / 2) / img_width
                        y_center = (bbox[1] + bbox[3] / 2) / img_height
                        width = bbox[2] / img_width
                        height = bbox[3] / img_height

                        yolo_labels.append(f"{class_id} {x_center} {y_center} {width} {height}")

                    # Write label file
                    label_file = enhanced_data / "labels" / subset / (img_name.replace('.jpg', '.txt'))
                    with open(label_file, 'w') as f:
                        f.write('\n'.join(yolo_labels))

                    added_count += 1

        print(f"[OK] Added {added_count} additional TACO images")

    # Step 4: Add TrashNet plastic images
    print("\n4. ADDING TRASHNET PLASTIC IMAGES")
    print("-" * 60)
    print("Note: TrashNet images are for classification, not detection.")
    print("For detection, we need bounding boxes. Options:")
    print("  1. Use TrashNet for classification verification only")
    print("  2. Create pseudo-labels using current model (auto-labeling)")
    print("  3. Manually annotate TrashNet images (time-consuming)")
    print("\nFor now, we'll create a separate classification dataset.")

    # Create classification dataset structure
    class_data = project_root / "plastic-yolo" / "data" / "plastic_classification"
    class_data.mkdir(parents=True, exist_ok=True)

    (class_data / "plastic").mkdir(parents=True, exist_ok=True)

    # Copy TrashNet plastic images
    trashnet_plastic_count = 0
    for img in (trashnet_path / "plastic").glob("*.jpg"):
        shutil.copy(img, class_data / "plastic" / f"trashnet_{img.name}")
        trashnet_plastic_count += 1

    print(f"[OK] Copied {trashnet_plastic_count} TrashNet plastic images for classification")

    # Step 5: Create enhanced data.yaml
    print("\n5. CREATING ENHANCED DATASET CONFIGURATION")
    print("-" * 60)

    # Count final dataset size
    final_train = len(list((enhanced_data / "images" / "train").glob("*.jpg")))
    final_val = len(list((enhanced_data / "images" / "val").glob("*.jpg")))

    enhanced_yaml = {
        'train': str((enhanced_data / "images" / "train").absolute()),
        'val': str((enhanced_data / "images" / "val").absolute()),
        'nc': 5,
        'names': ['Plastic bottle', 'Plastic bag', 'Plastic wrapper', 'Plastic container', 'Other plastic']
    }

    yaml_path = enhanced_data / "data.yaml"
    with open(yaml_path, 'w') as f:
        yaml.dump(enhanced_yaml, f, default_flow_style=False)

    print(f"[OK] Created data.yaml at {yaml_path}")

    # Final summary
    print("\n" + "=" * 60)
    print("ENHANCED DATASET SUMMARY")
    print("=" * 60)
    print(f"Training images: {final_train}")
    print(f"Validation images: {final_val}")
    print(f"Total: {final_train + final_val} images")
    print(f"\nDataset saved to: {enhanced_data}")
    print(f"\nClasses (5):")
    for i, name in enumerate(enhanced_yaml['names']):
        print(f"  {i}: {name}")

    print(f"\nClassification dataset:")
    print(f"  Plastic images: {trashnet_plastic_count}")
    print(f"  Location: {class_data}")

    print("\n" + "=" * 60)
    print("NEXT STEPS:")
    print("=" * 60)
    print("1. To train with enhanced dataset, run:")
    print(f"   python plastic-yolo/train_model.py --data {yaml_path}")
    print("\n2. Or use the YOLO CLI:")
    print(f"   yolo detect train data={yaml_path} model=yolov8n.pt epochs=100")
    print("\n3. For auto-labeling TrashNet images, run the detection model on them")
    print("   and review/adjust the generated labels")

    return enhanced_data, class_data


if __name__ == "__main__":
    try:
        enhanced_data, class_data = prepare_enhanced_dataset()
        print("\n[OK] Dataset preparation complete!")
    except Exception as e:
        print(f"\n[ERROR] Error during dataset preparation: {e}")
        import traceback
        traceback.print_exc()
