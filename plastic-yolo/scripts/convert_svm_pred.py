import json
import os

svm_pred_path = r'.\data\taco\annotations\svm_test_predictions.json'
out_path = r'.\data\taco\annotations\svm_test_predictions_coco.json'

with open(svm_pred_path, 'r') as f:
    data = json.load(f)

# Extract the annotations list
annotations = data['annotations']

# Save as a list
with open(out_path, 'w') as f:
    json.dump(annotations, f, indent=2)

print(f'Extracted {len(annotations)} annotations to {out_path}')