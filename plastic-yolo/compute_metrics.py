from ultralytics import YOLO
import os

# Paths
weights_path = os.path.join('..', 'runs', 'detect', 'train', 'weights', 'best.pt')
data_yaml = os.path.join('..', 'data', 'taco', 'data.yaml')

# Load model
model = YOLO(weights_path)

print("="*60)
print("RUNNING VALIDATION ON VALIDATION SET")
print("="*60)

# Run validation and get results
results = model.val(data=data_yaml, split='val', plots=True, save_json=False)

print("\n" + "="*60)
print("VALIDATION RESULTS")
print("="*60)

# Print overall metrics from results_dict
if hasattr(results, 'results_dict'):
    rd = results.results_dict
    print(f"mAP@0.5: {rd.get('metrics/mAP50(B)', 0):.4f}")
    print(f"mAP@0.5:0.95: {rd.get('metrics/mAP50-95(B)', 0):.4f}")
    print(f"Precision: {rd.get('metrics/precision(B)', 0):.4f}")
    print(f"Recall: {rd.get('metrics/recall(B)', 0):.4f}")
    print(f"F1-Score: {2 * rd.get('metrics/precision(B)', 0) * rd.get('metrics/recall(B)', 0) / (rd.get('metrics/precision(B)', 0) + rd.get('metrics/recall(B)', 0)) if (rd.get('metrics/precision(B)', 0) + rd.get('metrics/recall(B)', 0)) > 0 else 0:.4f}")

# Try to get per-class metrics from the results object
# We know that the validator stores per-class metrics in a attribute called 'class_result' or similar?
# Let's check the results object for any attribute that might contain per-class data.

print("\n" + "-"*60)
print("PER-CLASS METRICS (FROM VALIDATION OUTPUT)")
print("-"*60)

# We can try to get the per-class metrics from the results.speed or results.box?
# Actually, the Ultralytics validator stores the per-class metrics in the 'class_result' attribute of the results?
# Let's look at the results object's dir for anything that looks like per-class.

# We'll print the keys of the results_dict that contain per-class information.
# The results_dict might have keys like 'metrics/precision_0(B)', 'metrics/recall_0(B)', etc. for each class.

if hasattr(results, 'results_dict'):
    rd = results.results_dict
    # Find keys that contain per-class metrics
    # We know the class names from the model
    class_names = model.names
    print(f"Class names: {list(class_names.values())}")
    # We'll look for keys that contain the class index or name
    # However, the Ultralytics validator might not store per-class metrics in the results_dict by default.
    # Let's try to get the per-class metrics from the validator's state.

    # We can access the validator via the model's validator attribute if it exists.
    if hasattr(model, 'validator'):
        validator = model.validator
        # The validator might have a 'class_result' or 'stats' attribute.
        # Let's print the validator's attributes that might contain per-class data.
        print("\nValidator attributes that might contain per-class data:")
        for attr in dir(validator):
            if 'class' in attr.lower() or 'stat' in attr.lower():
                print(f"  {attr}: {getattr(validator, attr)}")

        # Let's try to see if the validator has a 'separate' attribute or a 'class_result' from the DetMetrics class.
        # In Ultralytics, the DetMetrics class has a 'class_result' property.
        # We can try to access it via the validator's metrics.
        if hasattr(validator, 'metrics'):
            metrics = validator.metrics
            print(f"\nMetrics type: {type(metrics)}")
            if hasattr(metrics, 'class_result'):
                print(f"Class result: {metrics.class_result}")
            if hasattr(metrics, 'ap_class_index'):
                print(f"AP class index: {metrics.ap_class_index}")
            if hasattr(metrics, 'ap'):
                print(f"AP: {metrics.ap}")
            if hasattr(metrics, 'p'):
                print(f"P: {metrics.p}")
            if hasattr(metrics, 'r'):
                print(f"R: {metrics.r}")
            if hasattr(metrics, 'f1'):
                print(f"F1: {metrics.f1}")

# Let's also try to get the confusion matrix from the validator if it exists.
# We know that the validator in the TACO code had a compute_confusion_matrix function, but the Ultralytics validator might not.

print("\n" + "="*60)
print("ATTEMPTING TO COMPUTE CONFUSION MATRIX")
print("="*60)

# We will try to get the predictions and ground truth from the validator.
# The validator stores the predictions and targets for each image in the 'pred' and 'target' attributes?
# Actually, the Ultralytics validator stores the predictions in 'pred' and the targets in 'target' as lists per image.

if hasattr(model, 'validator'):
    validator = model.validator
    if hasattr(validator, 'pred') and hasattr(validator, 'target'):
        print(f"Number of predictions: {len(validator.pred)}")
        print(f"Number of targets: {len(validator.target)}")
        # We can try to compute the confusion matrix from these.
        # However, the predictions and targets are in a format that requires matching.
        # We will skip the detailed computation for now and just note that we have the data.
        print("Predictions and targets are available. Confusion matrix computation requires matching predictions to ground truth by IoU.")
    else:
        print("Validator does not have 'pred' and 'target' attributes in the expected format.")
else:
    print("Model does not have a validator attribute after validation.")

print("\n" + "="*60)
print("NOTE: For a full confusion matrix, you would need to match each prediction to a ground truth box using IoU >= threshold.")
print("This is non-trivial to implement from scratch. Consider using the Ultralytics validator's built-in confusion matrix if available.")
print("="*60)