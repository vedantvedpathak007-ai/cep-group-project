#!/usr/bin/env python
# scripts/prepare_features.py
"""
Extract HSV + LBP + HOG + shape features from Selective Search proposals
and label each proposal as plastic (IoU>=0.5 with a GT plastic box) or background.
Saves X.npy and y.npy in the ./features folder.
"""

import os, json, cv2, numpy as np
from skimage import feature, color
from skimage.measure import moments, moments_hu
from tqdm import tqdm
import random

# ----------------------- CONFIG -----------------------
DATA_ROOT   = r".\data\taco"          # <-- change if you placed TACO elsewhere
ANN_FILE    = os.path.join(DATA_ROOT, "annotations", "instances_plastic.json")
OUT_DIR     = r".\features"
os.makedirs(OUT_DIR, exist_ok=True)

# Feature parameters (must match the inference script later)
HSV_BINS   = 16
LBP_P, LBP_R = 8, 1          # 8 points at radius 1
HOG_PIX_PER_CELL = (8, 8)
HOG_CELL_PER_BLOCK = (2, 2)
# -----------------------------------------------------

def load_coco_anns(json_path):
    """Returns:
    img_id_to_file: dict {image_id: file_name}
        img_id_to_boxes: dict {image_id: list of [x, y, w, h] for plastic categories}
    """
    with open(json_path, 'r') as f:
        data = json.load(f)

    img_id_to_file = {img['id']: img['file_name'] for img in data['images']}

    # Determine which COCO categories are plastic (we only have one category id=1 named 'plastic')
    plastic_cat_ids = {1}  # since we only kept plastic class

    img_id_to_boxes = {}
    for ann in data['annotations']:
        if ann['category_id'] in plastic_cat_ids:
            img_id_to_boxes.setdefault(ann['image_id'], []).append(ann['bbox'])  # [x,y,w,h]
    return img_id_to_file, img_id_to_boxes

def iou(boxA, boxB):
    """Both boxes are [x, y, w, h]."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0]+boxA[2], boxB[0]+boxB[2])
    yB = min(boxA[1]+boxA[3], boxB[1]+boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = boxA[2] * boxA[3]
    areaB = boxB[2] * boxB[3]
    return inter / float(areaA + areaB - inter + 1e-6)

def extract_features(patch):
    """
    patch: RGB numpy array, already resized to 128×128.
    Returns a 1‑D feature vector.
    """
    # ---- HSV histogram (16 bins per channel) ----
    hsv = color.rgb2hsv(patch)
    h_hist, _ = np.histogram(hsv[:,:,0], bins=HSV_BINS, range=(0,1), density=True)
    s_hist, _ = np.histogram(hsv[:,:,1], bins=HSV_BINS, range=(0,1), density=True)
    v_hist, _ = np.histogram(hsv[:,:,2], bins=HSV_BINS, range=(0,1), density=True)
    color_hist = np.concatenate([h_hist, s_hist, v_hist])   # 48

    # ---- LBP (uniform) ----
    gray = color.rgb2gray(patch)
    lbp = feature.local_binary_pattern(gray, P=LBP_P, R=LBP_R, method='uniform')
    (lbp_hist, _) = np.histogram(lbp.ravel(),
                                 bins=np.arange(0, LBP_P+3),
                                 range=(0, LBP_P+2),
                                 density=True)   # (P+2) = 10

    # ---- HOG ----
    hog_feat = feature.hog(gray,
                           orientations=9,
                           pixels_per_cell=HOG_PIX_PER_CELL,
                           cells_per_block=HOG_CELL_PER_BLOCK,
                           block_norm='L2-Hys',
                           feature_vector=True)   # 3780 for 128×128

    # ---- Shape descriptors (log‑Hu moments) ----
    moments_raw = moments(gray)
    hu = moments_hu(moments_raw)
    hu = -np.sign(hu) * np.log(np.abs(hu) + 1e-6)   # 7 values, log‑scaled

    return np.concatenate([color_hist, lbp_hist, hog_feat, hu])

def main():
    img_id_to_file, img_id_to_boxes = load_coco_anns(ANN_FILE)

    # For speed we sample a subset of images; remove the sampling line to use the full set.
    sampled_ids = random.sample(list(img_id_to_file.keys()),
                                min(20, len(img_id_to_file)))   # just 20 images for test

    X, y = [], []
    for img_id in tqdm(sampled_ids, desc="Extracting features"):
        fname = img_id_to_file[img_id]
        img_path = os.path.join(DATA_ROOT, fname)
        img = cv2.imread(img_path)
        if img is None:
            print(f"Warning: could not read {img_path}")
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # ---- Selective Search (fast mode) with resizing for speed ----
        max_dim = 100  # max dimension for selective search input (reduced for speed)
        h, w = img.shape[:2]
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            new_w, new_h = int(w * scale), int(h * scale)
            img_for_ss = cv2.resize(img, (new_w, new_h))
        else:
            scale = 1.0
            img_for_ss = img

        ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
        ss.setBaseImage(img_for_ss)
        ss.switchToSelectiveSearchFast()   # ~2k proposals per image
        rects = ss.process()               # list of (x, y, w, h) in the resized image
        # Limit number of rects for speed
        rects = rects[:50]   # further reduce to 50

        gt_boxes = img_id_to_boxes.get(img_id, [])
        for (x, y_coord, w, h) in rects:
            # Scale back to original image coordinates
            x_orig = int(x / scale)
            y_orig = int(y_coord / scale)
            w_orig = int(w / scale)
            h_orig = int(h / scale)

            if w_orig < 20 or h_orig < 20:   # ignore tiny regions in original scale
                continue
            patch = img[y_orig:y_orig+h_orig, x_orig:x_orig+w_orig]
            patch_resized = cv2.resize(patch, (128, 128), interpolation=cv2.INTER_LINEAR)
            feat = extract_features(patch_resized)

            # Label: max IoU with any GT plastic box (in original coordinates)
            max_iou = 0.0
            for gt in gt_boxes:
                i = iou([x_orig, y_orig, w_orig, h_orig], gt)
                if i > max_iou:
                    max_iou = i
            label = 1 if max_iou >= 0.5 else 0   # plastic vs background

            X.append(feat)
            y.append(label)
        print(f"  Image {fname}: {len(rects)} proposals, {len([l for l in y[-len(rects):] if l==1])} positives")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)
    print(f"\nExtracted {X.shape[0]} regions, {X.shape[1]} features each")
    print(f"   Positive (plastic): {y.sum()} |  Negative: {len(y)-y.sum()}")

    # Save for later training
    np.save(os.path.join(OUT_DIR, "X_train.npy"), X)
    np.save(os.path.join(OUT_DIR, "y_train.npy"), y)
    print(f"Saved features to {OUT_DIR}")

if __name__ == "__main__":
    main()