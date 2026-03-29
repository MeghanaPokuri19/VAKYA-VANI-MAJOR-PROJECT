"""
train_model.py — Train a Random Forest classifier on ISL hand landmark features

This script loads features.csv, trains a Random Forest, evaluates it with
accuracy / classification report / confusion matrix heatmap, and saves
model.pkl + classes.npy.

Dependencies:
    pip install scikit-learn numpy pandas matplotlib seaborn
"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

# ─── Configuration ────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
FEATURES_CSV = os.path.join(BASE_DIR, "features.csv")
MODEL_PATH   = os.path.join(BASE_DIR, "model.pkl")
CLASSES_PATH = os.path.join(BASE_DIR, "classes.npy")


def run_training():
    """Main training routine."""

    # ── 1. Load data ──────────────────────────────────────────────────────────
    print("[INFO] Loading features from:", FEATURES_CSV)
    if not os.path.exists(FEATURES_CSV):
        print("[ERROR] features.csv not found. Run extract_features.py first.")
        return

    df = pd.read_csv(FEATURES_CSV)
    print(f"[INFO] Loaded {len(df)} samples across {df['label'].nunique()} classes")
    print(f"       Class distribution:\n{df['label'].value_counts().sort_index().to_string()}")
    print()

    # Separate features and labels
    X = df.drop(columns=["label"]).values
    y = df["label"].values

    # ── 2. Encode labels ─────────────────────────────────────────────────────
    # Sort classes alphabetically so encoding is deterministic
    classes = sorted(np.unique(y))
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_encoded = np.array([class_to_idx[label] for label in y])

    # Save class list for inference
    np.save(CLASSES_PATH, np.array(classes))
    print(f"[INFO] Classes saved to: {CLASSES_PATH}")

    # ── 3. Train / test split (80/20, stratified) ────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded,
    )
    print(f"[INFO] Train samples: {len(X_train)}  |  Test samples: {len(X_test)}")

    # ── 4. Train Random Forest ───────────────────────────────────────────────
    print("[INFO] Training Random Forest (n_estimators=200) ...")
    clf = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,           # use all CPU cores
        class_weight="balanced",  # handle class imbalance
    )
    clf.fit(X_train, y_train)
    print("[INFO] Training complete.")

    # ── 5. Evaluate ──────────────────────────────────────────────────────────
    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print("\n" + "=" * 60)
    print(f"  OVERALL ACCURACY: {accuracy * 100:.2f}%")
    print("=" * 60)

    # Classification report with letter names
    target_names = [str(c) for c in classes]
    print("\n[Classification Report]")
    print(classification_report(y_test, y_pred, target_names=target_names, zero_division=0))

    # ── 6. Confusion matrix heatmap ──────────────────────────────────────────
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(14, 12))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
    )
    plt.title("Confusion Matrix — ISL Alphabet Recognition", fontsize=14)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()

    heatmap_path = os.path.join(BASE_DIR, "confusion_matrix.png")
    plt.savefig(heatmap_path, dpi=150)
    print(f"\n[INFO] Confusion matrix heatmap saved to: {heatmap_path}")
    plt.show()

    # ── 7. Save model ───────────────────────────────────────────────────────
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(clf, f)
    print(f"[INFO] Trained model saved to: {MODEL_PATH}")

    print("\n[DONE] Training pipeline finished successfully.")


# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run_training()
