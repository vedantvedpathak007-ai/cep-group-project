# CEP Group Project – Summary

## Overview
This repository contains two independent but related AI projects:

1. **Plastic Waste Detection** – A lightweight, real‑time system that uses YOLOv8 to detect plastic waste in video streams.  
2. **Humanity Badge** – An AI‑driven prototype that verifies humanity via keystroke and mouse‑behavior analysis, providing a sub‑2‑second bot detection mechanism without passwords or biometric data.

Both projects are built for the **Smart India Hackathon 2026** (VISWC) and are designed to be privacy‑first, fast, and easily extensible.

---

## Project Structure

```
.
├── README.md
├── requirements.txt
├── environment.yml
├── data/
│   └── taco/
│       └── data.yaml          # public dataset description
├── models/
│   └── best.pt                # trained YOLO model (git‑ignored)
├── plastic-yolo/
│   ├── live_detect.py         # main real‑time detection script
│   ├── utils/
│   │   └── helpers.py
│   ├── tests/
│   │   └── test_live_detect.py
│   └── README.md
├── src/
│   └── preprocessing.py       # image preprocessing utilities
├── notebooks/
│   └── exploratory_analysis.ipynb
├── docs/
│   └── architecture.md
└── humanity-badge/
    ├── demo-website/
    │   ├── index.html         # fully functional demo website
    │   └── demo.js
    ├── extension/
    │   ├── manifest.json
    │   └── ml/
    │       └── feature_extractor.js
    ├── training/
    ├── tests/
    └── README.md
```

---

## Getting Started (Plastic Waste Detection)

1. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   # or with conda
   conda env create -f environment.yml
   ```

2. **Run live detection**

   ```bash
   python plastic-yolo/live_detect.py
   ```

3. **Model** – `models/best.pt` is large and excluded from the repo.  
   Download from the releases page or train locally using the provided training script.

---

## Key Features

| Component | Features |
|-----------|----------|
| **Plastic Waste Detection** | • Real‑time webcam detection<br>• YOLOv8 model (`best.pt`)<br>• Image preprocessing utilities (`src/preprocessing.py`)<br>• Unit tests (`plastic-yolo/tests/`) |
| **Humanity Badge** | • Demo website (`demo-website/index.html`) with live detection<br>• 12 behavioral features (8 keystroke, 4 mouse)<br>• Sub‑2‑second scoring (<2 s)<br>• Privacy‑first – runs entirely in the browser<br>• Visual progress bar & stats display<br>• Chrome extension (Phase 1) – ~20 % complete |
| **General** | • Clean, modular codebase<br>• Comprehensive README & documentation<br>• Quick links to portfolio and resume |

---

## Latest Updates (Commit History)

| Commit | Description |
|--------|-------------|
| `46fa5814` | Updates video detection logic. |
| `681d02fe` | Updated `plastic-yolo/debug_live_detect.py` for debugging live detection. |
| `f1c92cda` | General update to the live detection script. |
| `25445d85` | Miscellaneous latest updates. |
| `7b75202f` | Added Quick Links section to the main README (portfolio & resume). |

---

## Current Status

| Item | Status |
|------|--------|
| **Demo website** | ✅ 100 % functional |
| **Chrome extension** | 🚧 ~20 % (content script, popup UI, auto‑detect login forms pending) |
| **Readiness** | 60 % (demo 100 %, extension 20 %, data collection 0 %, optional ML training 0 %) |
| **Next Steps** | 1. Complete Chrome extension (≈4‑6 h).<br>2. Collect 50‑100 human typing samples for data collection.<br>3. (Optional) Train an ML model and convert to TensorFlow.js.<br>4. Build pitch deck and record demo video. |

---

## Quick Links

- **Portfolio:** https://vedant-portfolio2006.vercel.app  
- **Resume:** https://github.com/vedantvedpathak007-ai/vedantvedpathak007-ai/blob/main/Resume.pdf  

---

## Future Work & Roadmap

1. **Chrome Extension (Phase 1)** – Implement content script, popup UI, and automatic detection on login/payment forms.  
2. **Data Collection** – Build a tool to gather 50‑100 real‑world typing samples; export as training dataset.  
3. **ML Model Training** – Train a neural network on collected data, export to TensorFlow.js for more accurate bot detection.  
4. **Pitch Deck & Video** – Prepare presentation material and a short demo video for the hackathon judges.  

---

## License

MIT License – feel free to use, modify, and distribute.

---

*Built with ❤️ by Team VIT for SIH 2026.*  
*Status: Demo working ✅ – Chrome extension in progress.*