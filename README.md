# Plastic Waste Detection

A lightweight real-time plastic detection system using YOLOv8.

## Project Structure

```
.
├── README.md
├── requirements.txt
├── environment.yml
├── data/
│   └── taco/
│       └── data.yaml   # dataset description (public)
├── models/
│   └── best.pt         # trained YOLO model (gitignored)
├── plastic-yolo/
│   ├── live_detect.py          # main script (public)
│   ├── utils/
│   │   └── helpers.py
│   └── tests/
│       └── test_live_detect.py
├── src/
│   └── preprocessing.py
├── notebooks/
│   └── exploratory_analysis.ipynb
└── docs/
    └── architecture.md
```

## Getting Started

1. Install dependencies:

```bash
pip install -r requirements.txt
# or with conda
conda env create -f environment.yml
```

2. Run the live detection:

```bash
python plastic-yolo/live_detect.py
```

## Key Scripts

- `plastic-yolo/live_detect.py`: Real‑time webcam detection.
- `src/preprocessing.py`: Image preprocessing utilities.
- `plastic-yolo/tests/test_live_detect.py`: Unit tests for detection logic.

## Model

The trained model (`models/best.pt`) is large and should not be committed to the repository. It can be downloaded from the releases page or generated locally using the training script.

## Contributing

Feel free to open issues or submit pull requests. Follow the code of conduct and keep public information minimal.

## Quick Links

- 🌐 **Portfolio:** [vedant-portfolio2006.vercel.app](https://vedant-portfolio2006.vercel.app)
- 📄 **Resume:** [View / Download Resume (PDF)](https://github.com/vedantvedpathak007-ai/vedantvedpathak007-ai/blob/main/Resume.pdf)