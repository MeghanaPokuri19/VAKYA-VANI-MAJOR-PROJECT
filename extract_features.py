"""
extract_features.py — ISL Alphabet Feature Extraction using MediaPipe
Patched for MediaPipe 0.10.30+ / Python 3.13

Dependencies:
    pip install mediapipe opencv-python numpy pandas
"""

# Suppress TensorFlow and MediaPipe warnings
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TF logging
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Suppress oneDNN warnings
import warnings
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

import sys
import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)
logging.getLogger('mediapipe').setLevel(logging.ERROR)

# Suppress absl logging (used by MediaPipe)
try:
    import absl.logging
    absl.logging.set_verbosity(absl.logging.ERROR)
except ImportError:
    pass

import csv
import cv2
import numpy as np
import mediapipe as mp

# ─── MediaPipe new API ────────────────────────────────────────────────────────
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import HandLandmarkerOptions, RunningMode

# ─── Configuration ────────────────────────────────────────────────────────────
DATASET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")
OUTPUT_CSV  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "features.csv")
IMAGE_EXTS  = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Download the hand landmarker model if not present
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

def download_model():
    """Download the MediaPipe hand landmarker model if not already present."""
    if not os.path.exists(MODEL_PATH):
        print("[INFO] Downloading hand_landmarker.task model (~8MB)...")
        import urllib.request
        url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
        urllib.request.urlretrieve(url, MODEL_PATH)
        print("[INFO] Model downloaded successfully.")
    else:
        print("[INFO] hand_landmarker.task already exists, skipping download.")


def normalise_landmarks(landmarks):
    """
    Normalise 21 hand landmarks relative to the wrist (landmark 0).
    Returns a flat list of 63 values.
    """
    coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])

    # Translate so wrist is at origin
    wrist = coords[0].copy()
    coords -= wrist

    # Scale-normalise to [-1, 1]
    max_val = np.max(np.abs(coords))
    if max_val > 0:
        coords /= max_val

    return coords.flatten().tolist()


def run_extraction():
    """Main extraction routine."""
    download_model()

    # Build CSV header
    header = ["label"]
    for i in range(21):
        header.extend([f"x{i}", f"y{i}", f"z{i}"])

    total_processed = 0
    total_skipped   = 0

    # Collect letter folders (A-Z)
    letter_folders = sorted(
        [d for d in os.listdir(DATASET_DIR)
         if os.path.isdir(os.path.join(DATASET_DIR, d)) and len(d) == 1 and d.upper().isalpha()],
        key=lambda x: x.upper()
    )

    if not letter_folders:
        print("[ERROR] No letter folders found inside:", DATASET_DIR)
        return

    print(f"[INFO] Found {len(letter_folders)} letter folders in '{DATASET_DIR}'")
    print("=" * 60)

    # Setup new MediaPipe HandLandmarker
    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = HandLandmarkerOptions(
        base_options=base_options,
        running_mode=RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3,
        min_tracking_confidence=0.3,
    )

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(header)

        with mp_vision.HandLandmarker.create_from_options(options) as detector:
            for folder_name in letter_folders:
                label = folder_name.upper()
                folder_path = os.path.join(DATASET_DIR, folder_name)

                images = [
                    f for f in os.listdir(folder_path)
                    if os.path.splitext(f)[1].lower() in IMAGE_EXTS
                ]

                if not images:
                    print(f"  [{label}] No images found — skipping folder")
                    continue

                processed = 0
                skipped   = 0

                for img_name in images:
                    img_path = os.path.join(folder_path, img_name)
                    img_bgr  = cv2.imread(img_path)

                    if img_bgr is None:
                        skipped += 1
                        continue

                    # Convert to RGB for MediaPipe
                    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

                    # New API: wrap in MediaPipe Image object
                    mp_image = mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=img_rgb
                    )

                    result = detector.detect(mp_image)

                    if result.hand_landmarks:
                        landmarks = result.hand_landmarks[0]
                        features  = normalise_landmarks(landmarks)
                        writer.writerow([label] + features)
                        processed += 1
                    else:
                        skipped += 1

                total_processed += processed
                total_skipped   += skipped
                print(f"  [{label}]  ✓ {processed} extracted  |  ✗ {skipped} skipped  "
                      f"(total images: {len(images)})")

    print("=" * 60)
    print(f"[DONE] Feature extraction complete.")
    print(f"       Total extracted : {total_processed}")
    print(f"       Total skipped   : {total_skipped}")
    print(f"       Output saved to : {OUTPUT_CSV}")


if __name__ == "__main__":
    run_extraction()
