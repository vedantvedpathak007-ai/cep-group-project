# Plastic Waste Detection Dataset

This directory contains data files for training the YOLO model. Data is separated into raw, processed, and external categories.

**NOTE:** Do not commit raw or processed datasets to Git. Large bin files and folders of thousands of JPEG/PNG images should be ignored using `.gitignore`. Only commit metadata, configuration configs, and small utility scripts.

---

## Dataset Structure

For YOLO training, datasets must be formatted as:

```
data/
└── processed/
    └── dataset_v1/
        ├── dataset.yaml        # YOLO data config file
        ├── train/
        │   ├── images/
        │   └── labels/
        ├── val/
        │   ├── images/
        │   └── labels/
        └── test/
            ├── images/
            └── labels/
```

---

## YAML Configuration Template

The `dataset.yaml` file looks like:

```yaml
path: ../data/processed/dataset_v1  # dataset root dir (relative to training script)
train: train/images
val: val/images
test: test/images

# Classes
names:
  0: PET-Bottle
  1: HDPE-Packaging
  2: Other-Plastic
```

---

## Data Collection & Curation Instructions

### 1. External Datasets (Roboflow & Kaggle)

Combine high-quality, pre-labeled datasets:
- **TACO Dataset:** Standard trash-in-the-environment dataset (can extract plastic specific classes).
- **Roboflow Universe:** Search for "plastic waste", "PET bottles", "HDPE bottle" datasets.
- Choose sources with clear camera angles (mostly top-down or slight angle, matching a bin camera).

### 2. Custom Dataset (Pune-Specific/Indian Context)

Since packaging, branding, and degradation are local:
- Collect 500+ custom photos of plastic items in real local conditions:
  - Inside waste bins.
  - Partially crushed or deformed.
  - Dusty/soiled items.
  - Under different indoor lighting conditions.
- Use **CVAT** or **Roboflow** to draw bounding boxes. Ensure class consistency.

### 3. Splitting Strategy

Use standard splits to prevent data leakage:
- **Train:** 70%
- **Validation:** 15% (used for tuning hyperparams)
- **Test:** 15% (never seen by training, final evaluations only)

**Crucial Rule:** If you take multiple photos of the same physical plastic bottle, all those photos *must* go to the same split (preferably Train). Splitting different photos of the same bottle between train and test will inflate your evaluation accuracy (data leakage).
