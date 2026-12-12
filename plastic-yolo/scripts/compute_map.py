#!/usr/bin/env python

# scripts/compute_map.py
"""
Compute mAP and AP50 for YOLO and SVM predictions against ground truth.
Uses pycocotools for evaluation.
"""

import os, json
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# ---------------------- CONFIG -----------------------
DATA_ROOT   = r".\data\taco"
ANN_FILE    = os.path.join(DATA_ROOT, "annotations", "instances_plastic.json")  # ground truth
YOLO_PRED   = os.path.join(DATA_ROOT, "annotations", "yolo_test_predictions.json")
SVM_PRED    = os.path.join(DATA_ROOT, "annotations", "svm_test_predictions.json")
# -----------------------------------------------------

def evaluate(prediction_file, ann_file, img_ids=None):
    """Run COCO evaluation and return mAP and AP50."""
    # Load ground truth
    coco_gt = COCO(ann_file)
    # Load predictions
    if not os.path.exists(prediction_file):
        print(f"Prediction file not found: {prediction_file}")
        return None, None
    coco_dt = coco_gt.loadRes(prediction_file)
    # Run evaluation
    coco_eval = COCOeval(coco_gt, coco_dt, iouType='bbox')
    if img_ids is not None:
        coco_eval.params.imgIds = img_ids
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    # coco_eval.stats[0] is mAP@[0.5:0.95]
    # coco_eval.stats[1] is AP50
    mAP = coco_eval.stats[0]
    ap50 = coco_eval.stats[1]
    return mAP, ap50

def main():
    print("Loading ground truth annotations...")
    if not os.path.exists(ANN_FILE):
        print(f"Ground truth file not found: {ANN_FILE}")
        return
    # Get image IDs from ground truth (for the test set, we assume val)
    coco_gt = COCO(ANN_FILE)
    img_ids = list(coco_gt.imgs.keys())
    print(f"Found {len(img_ids)} images in ground truth.")

    print("\nEvaluating YOLO predictions...")
    mAP_yolo, ap50_yolo = evaluate(YOLO_PRED, ANN_FILE, img_ids)
    if mAP_yolo is not None:
        print(f"YOLO: mAP@[.5:.95] = {mAP_yolo:.4f}, AP50 = {ap50_yolo:.4f}")

    print("\nEvaluating SVM predictions...")
    mAP_svm, ap50_svm = evaluate(SVM_PRED, ANN_FILE, img_ids)
    if mAP_svm is not None:
        print(f"SVM: mAP@[.5:.95] = {mAP_svm:.4f}, AP50 = {ap50_svm:.4f}")

    # Print summary table
    print("\nSummary:")
    print("Model       mAP@[.5:.95]      AP50")
    if mAP_yolo is not None:
        print(f"YOLO        {mAP_yolo:.4f}            {ap50_yolo:.4f}")
    if mAP_svm is not None:
        print(f"SVM         {mAP_svm:.4f}            {ap50_svm:.4f}")

if __name__ == "__main__":
    main()