#!/usr/bin/env python

# scripts/train_classifiers.py
"""
Train SVM and Random Forest classifiers on the extracted features.
Saves the trained models and scaler to the ./models folder.
"""

import os, json, numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib

# ---------------------- CONFIG -----------------------
FEATURES_DIR = r".\features"
MODELS_DIR   = r".\models"
os.makedirs(MODELS_DIR, exist_ok=True)

X_PATH = os.path.join(FEATURES_DIR, "X_train.npy")
Y_PATH = os.path.join(FEATURES_DIR, "y_train.npy")
# -----------------------------------------------------

def main():
    print("Loading features...")
    X = np.load(X_PATH)
    y = np.load(Y_PATH)
    print(f"Loaded {X.shape[0]} samples with {X.shape[1]} features each")
    print(f"Class distribution: {np.bincount(y)}")

    # Scale features (important for SVM)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split into train and validation (80/20) to check for overfitting
    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train, y_val = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Validation set: {X_val.shape[0]} samples")

    # --- Train SVM ---
    print("\nTraining SVM (LinearSVC)...")
    svm = LinearSVC(
        C=1.0,
        max_iter=5000,
        dual=False,  # recommended when n_samples > n_features
        random_state=42
    )
    svm.fit(X_train, y_train)
    svm_train_acc = svm.score(X_train, y_train)
    svm_val_acc = svm.score(X_val, y_val)
    print(f"SVM training accuracy: {svm_train_acc:.4f}")
    print(f"SVM validation accuracy: {svm_val_acc:.4f}")

    # --- Train Random Forest ---
    print("\nTraining Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    rf_train_acc = rf.score(X_train, y_train)
    rf_val_acc = rf.score(X_val, y_val)
    print(f"RF training accuracy: {rf_train_acc:.4f}")
    print(f"RF validation accuracy: {rf_val_acc:.4f}")

    # Save models and scaler
    print("\nSaving models and scaler...")
    joblib.dump(svm, os.path.join(MODELS_DIR, "svm_model.pkl"))
    joblib.dump(rf, os.path.join(MODELS_DIR, "rf_model.pkl"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
    print(f"Saved to {MODELS_DIR}")

    # Optional: print classification report on validation set
    print("\n=== SVM Validation Report ===")
    y_pred_svm = svm.predict(X_val)
    print(classification_report(y_val, y_pred_svm, target_names=['background', 'plastic']))
    print("\n=== RF Validation Report ===")
    y_pred_rf = rf.predict(X_val)
    print(classification_report(y_val, y_pred_rf, target_names=['background', 'plastic']))

if __name__ == "__main__":
    main()