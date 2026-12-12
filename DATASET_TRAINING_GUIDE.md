# Plastic Detection Dataset Expansion & Training Guide

## Current Status (as of Oct 8, 2026)

### ✅ Current Model Performance
- **Training Epochs**: 100 epochs ✓
- **Model Location**: `plastic-yolo/runs/detect/train-9/weights/best.pt`
- **Dataset Used**: TACO (605 images)
- **Current mAP50**: ~0.80 (80% accuracy)
- **Classes**: 5 plastic categories
  - 0: Plastic bottle
  - 1: Plastic bag
  - 2: Plastic wrapper
  - 3: Plastic container
  - 4: Other plastic

### 📊 Dataset Expansion Opportunities

| Dataset | Available | Currently Used | Unused | Potential Gain |
|---------|-----------|----------------|--------|----------------|
| TACO | 833 images | 605 images | 228 images | +37.7% |
| TrashNet Plastic | 482 images | 0 images | 482 images | +79.7% |
| **TOTAL POTENTIAL** | **1,315** | **605** | **710** | **+117.4%** |

## Step-by-Step Training Process

### Step 1: Prepare Enhanced Dataset

Run the dataset preparation script:

```bash
python prepare_enhanced_dataset.py
```

**What it does:**
- Copies existing 605 TACO images
- Adds remaining ~228 TACO images with plastic annotations
- Creates classification dataset from TrashNet (482 plastic images)
- Generates YOLO-format labels
- Creates `data.yaml` configuration

**Output:**
- Enhanced dataset: `plastic-yolo/data/enhanced_plastic/`
- Classification dataset: `plastic-yolo/data/plastic_classification/`

### Step 2: Auto-Label TrashNet Images (Optional)

TrashNet images are for classification, not detection. To use them for detection:

```bash
python auto_label_trashnet.py
```

**What it does:**
- Uses current trained model to generate bounding boxes
- Creates pseudo-labels for 482 TrashNet plastic images
- Saves to `plastic-yolo/data/trashnet_labeled/`

**Important:** 
- Auto-labels may not be perfect
- **Manual review recommended** before adding to training set
- Use LabelImg or CVAT for review

### Step 3: Train Enhanced Model

Train with the expanded dataset:

```bash
# Basic training (100 epochs)
python train_enhanced_model.py

# Custom epochs
python train_enhanced_model.py --epochs 150

# Custom batch size and image size
python train_enhanced_model.py --epochs 100 --batch 32 --img-size 640
```

**Training Features:**
- ✓ Transfer learning from previous best model
- ✓ Automatic Mixed Precision (AMP) for faster training
- ✓ Early stopping (patience=50)
- ✓ Saves checkpoints every 10 epochs
- ✓ GPU acceleration if available

### Step 4: Compare Model Performance

After training completes:

```bash
python train_enhanced_model.py --compare
```

This shows improvement in:
- mAP50 (mean Average Precision at 0.5 IoU)
- mAP50-95 (mAP across different IoU thresholds)
- Precision
- Recall

### Step 5: Test Enhanced Model

Update live detection to use new model:

```bash
python plastic-yolo/live_detect.py
```

The script automatically uses the best available model:
1. First tries enhanced model (`train-enhanced/weights/best.pt`)
2. Falls back to current model (`train-9/weights/best.pt`)
3. Falls back to YOLOv8n base model

## Expected Improvements

### With TACO Expansion Only (+228 images)
- **Dataset size**: 605 → 833 images (+37.7%)
- **Expected mAP50 improvement**: 80% → 82-84%
- **Better detection of**: Rare plastic types, varied backgrounds

### With TACO + TrashNet (+710 images)
- **Dataset size**: 605 → 1,315 images (+117.4%)
- **Expected mAP50 improvement**: 80% → 85-87%
- **Better detection of**: Diverse plastic items, better generalization

## Training Configuration Details

### Model Architecture
- **Base**: YOLOv8n (nano - fast and lightweight)
- **Transfer Learning**: From previous best model
- **Input Size**: 640x640 pixels

### Training Parameters
- **Epochs**: 100 (recommended), can increase to 150 for larger dataset
- **Batch Size**: 16 (reduce to 8 if GPU memory limited)
- **Learning Rate**: 0.01 initial, 0.01 final
- **Optimizer**: Auto (AdamW or SGD)
- **Augmentation**: Mosaic, mixup, copy-paste enabled

### Hardware Requirements
- **GPU**: NVIDIA GPU with CUDA (recommended)
- **RAM**: 8GB minimum, 16GB recommended
- **Storage**: ~2GB for dataset and models

## Training Time Estimates

| Dataset Size | GPU (RTX 3060) | GPU (RTX 4090) | CPU |
|--------------|----------------|----------------|-----|
| 605 images | ~2 hours | ~45 min | ~8 hours |
| 833 images | ~2.5 hours | ~1 hour | ~10 hours |
| 1,315 images | ~4 hours | ~1.5 hours | ~16 hours |

## File Structure After Preparation

```
cep group project/
├── yolov8n.pt                          # Base YOLOv8 model
├── prepare_enhanced_dataset.py          # Dataset preparation script
├── auto_label_trashnet.py               # TrashNet auto-labeling
├── train_enhanced_model.py              # Training script
│
├── plastic-yolo/
│   ├── live_detect.py                   # Live detection script
│   ├── data/
│   │   ├── taco/                        # Current TACO dataset (605 images)
│   │   ├── enhanced_plastic/            # Enhanced dataset (after preparation)
│   │   │   ├── images/
│   │   │   │   ├── train/
│   │   │   │   └── val/
│   │   │   ├── labels/
│   │   │   │   ├── train/
│   │   │   │   └── val/
│   │   │   └── data.yaml
│   │   ├── trashnet_labeled/            # Auto-labeled TrashNet (after labeling)
│   │   └── plastic_classification/      # TrashNet for classification
│   │
│   └── runs/detect/
│       ├── train-9/                     # Current model (100 epochs)
│       │   └── weights/best.pt
│       └── train-enhanced/              # Enhanced model (after training)
│           └── weights/best.pt
```

## Troubleshooting

### Issue: "Enhanced dataset not found"
**Solution**: Run `python prepare_enhanced_dataset.py` first

### Issue: CUDA out of memory
**Solution**: Reduce batch size
```bash
python train_enhanced_model.py --batch 8
```

### Issue: Slow training on CPU
**Solution**: 
- Use Google Colab with GPU runtime
- Or reduce image size: `--img-size 416`

### Issue: Low accuracy after training
**Solutions**:
1. Increase epochs: `--epochs 150`
2. Add more data via TrashNet auto-labeling
3. Check label quality manually
4. Adjust confidence threshold in live_detect.py

## Next Steps

1. **Run dataset preparation**: `python prepare_enhanced_dataset.py`
2. **Review dataset quality**: Check a few images and labels
3. **Start training**: `python train_enhanced_model.py --epochs 100`
4. **Monitor progress**: Check `plastic-yolo/runs/detect/train-enhanced/` for logs
5. **Compare results**: `python train_enhanced_model.py --compare`
6. **Test live detection**: `python plastic-yolo/live_detect.py`

## Additional Notes

- **Training preservation**: Current model (train-9) won't be overwritten
- **Incremental improvement**: Each training session builds on previous knowledge
- **Model versioning**: All training runs are saved separately
- **Early stopping**: Training stops automatically if no improvement for 50 epochs

## Contact & Support

For issues or questions about the training process, check:
- YOLOv8 documentation: https://docs.ultralytics.com/
- TACO dataset: http://tacodataset.org/
- TrashNet dataset: https://github.com/garythung/trashnet
