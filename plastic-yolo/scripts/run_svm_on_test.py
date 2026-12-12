#!/usr/bin/env python

# scripts/run_svm_on_test.py
"""
Run SVM (and Random Forest) classifiers on the TACO test set (images/val) using Selective Search proposals.
Loads the trained models and scaler, extracts features for each proposal, and saves predictions in COCO format.
"""

import os, json, cv2, numpy as np
from skimage import feature, color
from skimage.measure import moments, moments_hu
from tqdm import tqdm
import joblib

# ---------------------- CONFIG -----------------------
DATA_ROOT   = r".\data\taco"
IMG_DIR     = os.path.join(DATA_ROOT, "images", "val")   # using val as test
MODELS_DIR  = r".\models"
SVM_MODEL_PATH   = os.path.join(MODELS_DIR, "svm_model.pkl")
RF_MODEL_PATH    = os.path.join(MODELS_DIR, "rf_model.pkl")
SCALER_PATH      = os.path.join(MODELS_DIR, "scaler.pkl")
OUT_JSON         = os.path.join(DATA_ROOT, "annotations", "svm_test_predictions.json")
CONF_THRESH      = 0.5   # threshold for classifying as plastic (probability or decision function)
# Feature parameters (must match prepare_features.py)
HSV_BINS   = 16
LBP_P, LBP_R = 8, 1
HOG_PIX_PER_CELL = (8, 8)
HOG_CELL_PER_BLOCK = (2, 2)
# -----------------------------------------------------

def extract_features(img):
    """Extract HSV, LBP, HOG, and Hu moments features from an image."""
    # Convert to HSV for color histogram
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h_hist = cv2.calcHist([hsv], [0], None, [HSV_BINS], [0, 180])
    s_hist = cv2.calcHist([hsv], [1], None, [HSV_BINS], [0, 256])
    v_hist = cv2.calcHist([hsv], [2], None, [HSV_BINS], [0, 256])
    color_hist = np.concatenate([h_hist, s_hist, v_hist]).flatten()
    # LBP on grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    lbp = feature.local_binary_pattern(gray, LBP_P, LBP_R, method='uniform')
    (lbp_hist, _) = np.histogram(lbp, bins=LBP_P+2, range=(0, LBP_P+2), density=True)
    # HOG
    hog_feat = feature.hog(gray, pixels_per_cell=HOG_PIX_PER_CELL,
                           cells_per_block=HOG_CELL_PER_BLOCK, feature_vector=True)
    # Hu moments
    moments_raw = moments(gray)
    hu = moments_hu(moments_raw)
    hu = -np.sign(hu) * np.log10(np.abs(hu))  # log transform as in original paper
    return np.concatenate([color_hist, lbp_hist, hog_feat, hu])

def main():
    print(f"Loading models and scaler from {MODELS_DIR}")
    svm = joblib.load(SVM_MODEL_PATH)
    rf  = joblib.load(RF_MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    # Build mapping from relative path (w.r.t DATA_ROOT) to image info from ground truth
    from pycocotools.coco import COCO
    ANN_FILE = os.path.join(DATA_ROOT, "annotations", "instances_plastic.json")
    coco_gt = COCO(ANN_FILE)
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

    # Get list of images
    img_files = [f for f in os.listdir(IMG_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    print(f"Found {len(img_files)} images in {IMG_DIR}")

    # We will store predictions as a list of annotations (COCO format expects list for loadRes)
    coco_predictions = []

    annotation_id = 1
    for fname in tqdm(sorted(img_files), desc="Running SVM/RF"):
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

        img = cv2.imread(img_path)
        if img is None:
            print(f"Warning: could not read {img_path}")
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # ---- Selective Search (fast mode) with resizing for speed ----
        max_dim = 500  # max dimension for selective search input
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
        # Limit number of rects for speed (same as in prepare_features.py)
        rects = rects[:50]

        # Process each proposal
        for (x, y_coord, w, h) in rects:
            # Scale back to original image coordinates
            x_orig = int(x / scale)
            y_orig = int(y_coord / scale)
            w_orig = int(w / scale)
            h_orig = int(h / scale)

            if w_orig < 20 or h_orig < 20:   # ignore tiny regions
                continue
            patch = img[y_orig:y_orig+h_orig, x_orig:x_orig+w_orig]
            patch_resized = cv2.resize(patch, (128, 128), interpolation=cv2.INTER_LINEAR)
            feat = extract_features(patch_resized)
            feat_scaled = scaler.transform([feat])  # shape (1, n_features)

            # Get score from SVM (distance to hyperplane) and RF (probability of positive class)
            # We'll use SVM's decision function as score (higher means more likely plastic)
            svm_score = svm.decision_function(feat_scaled)[0]
            # For RF, we can use predict_proba
            rf_prob = rf.predict_proba(feat_scaled)[0][1]  # probability of class 1 (plastic)
            # Combine? We'll just use SVM score for now, as per the task we are comparing YOLO vs SVM.
            # We'll use SVM score as the confidence.
            score = svm_score

            # Convert to COCO bbox: [x, y, width, height]
            bbox = [float(x_orig), float(y_orig), float(w_orig), float(h_orig)]
            coco_predictions.append({
                "id": annotation_id,
                "image_id": img_id,
                "category_id": 1,  # plastic
                "bbox": bbox,
                "score": float(score)
            })
            annotation_id += 1

    # Save predictions as a list of annotations (COCO format expects list for loadRes)
    with open(OUT_JSON, 'w') as f:
        json.dump(coco_predictions, f, indent=2)
    print(f"\nSaved SVM predictions to {OUT_JSON}")
    print(f"Number of proposals (detections): {len(coco_predictions)}")

if __name__ == "__main__":
    main()