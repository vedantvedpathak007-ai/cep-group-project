#!/usr/bin/env python

# scripts/run_yolo_on_test.py
"""
Run YOLO model on the TACO test set (images/val) and save predictions in COCO format.
Requires ultralytics and pycocotools.
"""

import os, json
from tqdm import tqdm
from ultralytics import YOLO
import cv2

# ---------------------- CONFIG -----------------------
DATA_ROOT   = r".\data\taco"
# We will evaluate on val set as test
IMG_DIR     = os.path.join(DATA_ROOT, "images", "val")
# Ground truth annotation file to get image IDs and sizes
ANN_FILE    = os.path.join(DATA_ROOT, "annotations", "instances_plastic.json")
MODEL_PATH  = r".\runs\detect\train\weights\best.pt"     # <-- adjust if needed
OUT_JSON    = os.path.join(DATA_ROOT, "annotations", "yolo_test_predictions.json")
CONF_THRESH = 0.25  # confidence threshold for detections
# -----------------------------------------------------

def main():
    print(f"Loading ground truth from {ANN_FILE}")
    from pycocotools.coco import COCO
    coco_gt = COCO(ANN_FILE)
    # Build mapping from relative path (w.r.t DATA_ROOT) to image info
    file_to_info = {}
    for img_id, img_info in coco_gt.imgs.items():
        file_name = img_info['file_name']  # e.g., "images/train/000000000002.jpg"
        # Normalize path separators to forward slash
        file_name = file_name.replace('\\', '/')
        file_to_info[file_name] = {
            'id': img_id,
            'width': img_info['width'],
            'height': img_info['height']
        }

    print(f"Loading YOLO model from {MODEL_PATH}")
    model = YOLO(MODEL_PATH)

    # Get list of images in IMG_DIR
    img_files = [f for f in os.listdir(IMG_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    print(f"Found {len(img_files)} images in {IMG_DIR}")

    # COCO format for predictions: we only need to save the annotations list
    # because loadRes will use the images from the ground truth.
    coco_predictions = []

    annotation_id = 1
    for fname in tqdm(sorted(img_files), desc="Running YOLO"):
        # Construct relative path from DATA_ROOT: images/val/xxxxxx
        rel_path = os.path.join("images", "val", fname).replace('\\', '/')
        if rel_path not in file_to_info:
            print(f"Warning: {rel_path} not found in ground truth annotations, skipping")
            continue
        info = file_to_info[rel_path]
        img_id = info['id']
        width = info['width']
        height = info['height']
        img_path = os.path.join(IMG_DIR, fname)

        # Run YOLO with low confidence threshold to get detections
        results = model(img_path, conf=0.001, verbose=False)[0]
        # Process detections
        if results.boxes is not None:
            for box in results.boxes:
                # box: [x1, y1, x2, y2, conf, cls]
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = box.conf[0].cpu().numpy()
                cls = int(box.cls[0].cpu().numpy())
                # We consider all detections as plastic because the dataset only contains plastic classes.
                # Map any class ID to our plastic class (ID 1).
                # Convert to COCO bbox: [x, y, width, height]
                bbox = [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]
                coco_predictions.append({
                    "id": annotation_id,
                    "image_id": img_id,
                    "category_id": 1,  # plastic
                    "bbox": bbox,
                    "score": float(conf)
                })
                annotation_id += 1

    # Save predictions as a list of annotations (COCO format expects list for loadRes)
    with open(OUT_JSON, 'w') as f:
        json.dump(coco_predictions, f, indent=2)
    print(f"\nSaved YOLO predictions to {OUT_JSON}")
    print(f"Number of detections: {len(coco_predictions)}")

if __name__ == "__main__":
    main()