#!/usr/bin/env python3
"""
Count instances per class in the TACO dataset labels.
"""
import os
from collections import Counter

label_dir = os.path.join('data', 'taco', 'labels')
if not os.path.isdir(label_dir):
    print(f"Label directory not found: {label_dir}")
    exit(1)

# Look in train and val subdirectories
label_files = []
for split in ['train', 'val']:
    split_dir = os.path.join(label_dir, split)
    if os.path.isdir(split_dir):
        label_files.extend([os.path.join(split_dir, f) for f in os.listdir(split_dir) if f.endswith('.txt')])

print(f"Found {len(label_files)} label files.")

class_counter = Counter()
total_instances = 0

for label_file in label_files:
    with open(label_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            # YOLO format: class_index x_center y_center width height
            class_id = int(parts[0])
            class_counter[class_id] += 1
            total_instances += 1

print(f"Total instances: {total_instances}")
print("Instances per class:")
# Load class names from data.yaml
import yaml
with open(os.path.join('data', 'taco', 'data.yaml'), 'r') as f:
    data = yaml.safe_load(f)
names = data['names']

for class_id, count in sorted(class_counter.items()):
    name = names[class_id] if class_id < len(names) else f"class_{class_id}"
    print(f"  {name} (ID {class_id}): {count} ({count/total_instances*100:.1f}%)")

# Also show missing classes (if any)
all_class_ids = set(range(len(names)))
missing = all_class_ids - set(class_counter.keys())
if missing:
    print("\nMissing classes (zero instances):")
    for class_id in sorted(missing):
        name = names[class_id] if class_id < len(names) else f"class_{class_id}"
        print(f"  {name} (ID {class_id}): 0")
else:
    print("\nAll classes have at least one instance.")