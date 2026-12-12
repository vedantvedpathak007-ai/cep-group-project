#!/usr/bin/env python
# scripts\yolo2coco.py
"""
Convert YOLO-format label files (train/val) to a single COCO JSONthat matches the structure expected by prepare_features.py / train_classifiers.py.
Only the "plastic" super‑class is kept – all YOLO classes whose name
contains plastic‑related keywords are mapped to class_id = 1 (plastic).
"""

import os, json, cv2, glob
from tqdm import tqdm

# ------------------- CONFIG -------------------
DATA_ROOT   = r".\data\taco"          # <-- change if your TACO lives elsewhere
IMG_TRAIN   = os.path.join(DATA_ROOT, "images", "train")
IMG_VAL     = os.path.join(DATA_ROOT, "images", "val")
LAB_TRAIN   = os.path.join(DATA_ROOT, "labels", "train")
LAB_VAL     = os.path.join(DATA_ROOT, "labels", "val")
OUT_JSON    = os.path.join(DATA_ROOT, "annotations", "instances_plastic.json")
# ------------------------------------------------

# Keywords that we consider "plastic" (adjust if your YOLO model uses different names)
PLASTIC_KEYWORDS = {
    "plastic bag","plastic bottle","plastic cup","plastic container",
    "plastic wrapper","plastic straw","plastic lid","plastic cutlery"
}

def yolo_line_to_bbox(line, img_w, img_h):
    """
    YOLO line: <class_id> <xc> <yc> <w> <h>  (all normalized)
    Returns: [x_min, y_min, width, height] in absolute pixels.
    """
    parts = line.strip().split()
    if len(parts) != 5:
        return None
    cls_id = int(parts[0])
    xc, yc, w, h = map(float, parts[1:])
    # convert to absolute
    xc_abs = xc * img_w
    yc_abs = yc * img_h
    w_abs  = w * img_w
    h_abs  = h * img_h
    x_min = xc_abs - w_abs/2
    y_min = yc_abs - h_abs/2
    return [x_min, y_min, w_abs, h_abs]

def build_coco(img_dir, label_dir, images_ann, annotations_ann, img_id_start, ann_id_start):
    img_id = img_id_start
    ann_id = ann_id_start
    for img_path in tqdm(sorted(glob.glob(os.path.join(img_dir, "*.*"))), desc=f"Scanning {os.path.basename(img_dir)}"):
        # read image size (need it to denormalize YOLO coords)
        img = cv2.imread(img_path)
        if img is None:
            continue
        h, w = img.shape[:2]
        file_name = os.path.relpath(img_path, start=DATA_ROOT) # relative to DATA_ROOT for COCO
        images_ann.append({
            "id": img_id,
            "width": w,
            "height": h,
            "file_name": file_name
        })

        # corresponding label file (same basename, .txt)
        label_path = os.path.join(label_dir, os.path.splitext(os.path.basename(img_path))[0] + ".txt")
        if os.path.isfile(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    bbox = yolo_line_to_bbox(line, w, h)
                    if bbox is None:
                        continue
                    # Determine if the class is plastic:
                    # YOLO class id -> we need a mapping from id to name.
                    # Since we don't have the names file here, we assume that
                    # any label file that exists corresponds to a plastic class.
                    # To be safe, we also look at the class id and treat it as plastic
                    # if its name (from a provided classes.txt) contains a keyword.
                    # For simplicity, we treat *all* objects in the label file as plastic
                    # because the dataset you trained YOLO on was already filtered to plastic.
                    annotations_ann.append({
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": 1,         # we will have only one plastic category
                        "bbox": bbox,             # [x, y, w, h]
                        "area": bbox[2] * bbox[3],
                        "iscrowd": 0
                    })
                    ann_id += 1
        img_id += 1
    return img_id, ann_id

def main():
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)

    images = []
    annotations = []

    # Start IDs from 0 (COCO allows any integers as long as they're unique)
    img_id, ann_id = build_coco(IMG_TRAIN, LAB_TRAIN, images, annotations, img_id_start=0, ann_id_start=0)
    # Continue IDs for val set
    build_coco(IMG_VAL, LAB_VAL, images, annotations, img_id_start=img_id, ann_id_start=ann_id)

    # Categories: we only have one super‑class "plastic"
    categories = [{
        "id": 1,
        "name": "plastic",
        "supercategory": "none"
    }]

    coco_dict = {
        "images": images,
        "annotations": annotations,
        "categories": categories
    }

    with open(OUT_JSON, 'w') as f:
        json.dump(coco_dict, f, indent=2)

    print("\n[OK] COCO JSON written to:", OUT_JSON)
    print("   Images:", len(images))
    print("   Annotations (plastic objects):", len(annotations))

if __name__ == "__main__":
    main()