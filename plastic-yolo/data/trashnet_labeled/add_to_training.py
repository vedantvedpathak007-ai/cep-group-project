"""
Add reviewed TrashNet labels to the enhanced training set
Run this after manually reviewing the auto-generated labels
"""

import shutil
from pathlib import Path

# Paths
trashnet_labeled = Path(r"C:\Users\LOQ\Desktop\cep group project\plastic-yolo\data\trashnet_labeled")
enhanced_train = Path(r"C:\Users\LOQ\Desktop\cep group project\plastic-yolo\data\enhanced_plastic\images\train")
enhanced_labels = Path(r"C:\Users\LOQ\Desktop\cep group project\plastic-yolo\data\enhanced_plastic\labels\train")

# Copy images and labels
for img in (trashnet_labeled / "images").glob("*.jpg"):
    shutil.copy(img, enhanced_train / img.name)

for label in (trashnet_labeled / "labels").glob("*.txt"):
    shutil.copy(label, enhanced_labels / label.name)

print("TrashNet data added to training set!")
