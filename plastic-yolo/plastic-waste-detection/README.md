# AI-Based Plastic Waste Detection & Sorting
### Year 1: YOLO Model Research & Development

**Project Duration:** 2026–2029 (3-year capstone project)  
**Current Phase:** Year 1 — Core YOLO Model Development  
**Student:** Vedant, PCCOE Pune  
**Started:** August 2026

---

## Project Overview

This repository contains the Year 1 research component: a vision-only YOLO-based plastic waste detector. The trained model will later be integrated into an AIoT Smart Bin (Years 2–3).

**Target Classes:** 2–3 plastic types (e.g., PET, HDPE, Other)  
**Model Family:** YOLOv8/YOLO11 (Nano/Small variants for edge deployment)  
**Deployment Target:** Raspberry Pi 4 (exported as ONNX/NCNN)

---

## Repository Structure

```
plastic-waste-detection/
├── data/
│   ├── raw/                    # Original datasets (not tracked in git)
│   ├── processed/              # Cleaned, labeled, split datasets
│   ├── external/               # Public dataset references
│   └── README.md               # Dataset documentation
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_baseline_training.ipynb
│   ├── 03_error_analysis.ipynb
│   └── 04_novelty_experiments.ipynb
├── src/
│   ├── data/
│   │   ├── collect.py          # Data collection utilities
│   │   ├── preprocess.py       # Preprocessing pipeline
│   │   └── augment.py          # Augmentation strategies
│   ├── models/
│   │   ├── train.py            # Training script
│   │   ├── evaluate.py         # Evaluation metrics
│   │   └── export.py           # Model export (ONNX/NCNN)
│   ├── visualization/
│   │   └── visualize.py        # Plotting utilities
│   └── utils/
│       └── config.py           # Configuration management
├── experiments/
│   ├── baseline/               # Baseline YOLOv8n/YOLO11n runs
│   ├── novelty/                # Novelty contribution experiments
│   └── runs.csv                # Experiment tracking log
├── models/
│   ├── checkpoints/            # Training checkpoints
│   └── final/                  # Final exported models
├── paper/
│   ├── figures/                # Paper figures
│   ├── tables/                 # Result tables
│   └── manuscript.tex          # LaTeX source (or .docx)
├── requirements.txt
├── environment.yml             # Conda environment (optional)
├── .gitignore
└── README.md
```

---

## Year 1 Milestones

### Semester 1 (Months 1–6)
- [x] Project structure setup
- [ ] Literature review complete
- [ ] Dataset collection & labeling (target: 2000+ images)
- [ ] Baseline model training (YOLOv8n or YOLO11n)
- [ ] Error analysis documented
- [ ] Dataset v2 with targeted improvements

### Semester 2 (Months 7–12)
- [ ] Novelty angle selected and implemented
- [ ] Final model trained and evaluated
- [ ] Paper draft complete
- [ ] Faculty review incorporated
- [ ] Paper submitted
- [ ] Model exported to ONNX/NCNN for Year 2

---

## Getting Started

### 1. Environment Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Dataset Preparation

See `data/README.md` for dataset sources and preparation steps.

### 3. Baseline Training

```bash
# Train baseline YOLOv8n model
python src/models/train.py --config experiments/baseline/config.yaml
```

### 4. Experiment Tracking

All experiments are logged in `experiments/runs.csv` with hyperparameters, metrics, and notes.

---

## Hardware Requirements

- **Training:** Google Colab (free T4 GPU) or local GPU
- **Inference target:** Raspberry Pi 4 (4GB RAM minimum)
- **Camera:** Pi Camera Module v2 or USB webcam

---

## Key Resources

- [Ultralytics YOLOv8 Docs](https://docs.ultralytics.com/)
- [YOLO11 Release](https://github.com/ultralytics/ultralytics)
- [Roboflow Plastic Datasets](https://universe.roboflow.com/search?q=plastic+waste)
- [ONNX Export Guide](https://docs.ultralytics.com/modes/export/)

---

## License

This is an academic research project. Model weights and code will be released under MIT License upon publication.

---

## Contact

**Student:** Vedant  
**Institution:** PCCOE Pune  
**Project Start:** August 2026
