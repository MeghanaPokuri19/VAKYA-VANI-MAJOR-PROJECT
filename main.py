"""
main.py — Vakya Vani: ISL Alphabet Recognition System

A simple menu-driven entry point that lets you run each stage of the
pipeline:
    1. Feature extraction  (extract_features.py)
    2. Model training      (train_model.py)
    3. Real-time detection  (run_realtime.py)

Dependencies:
    pip install mediapipe opencv-python numpy pandas scikit-learn matplotlib seaborn pyttsx3
"""

# Suppress TensorFlow and MediaPipe warnings BEFORE importing anything else
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import warnings
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)
logging.getLogger('mediapipe').setLevel(logging.ERROR)

# Suppress absl logging (used by MediaPipe internally)
try:
    import absl.logging
    absl.logging.set_verbosity(absl.logging.ERROR)
except ImportError:
    pass

import sys


def print_banner():
    """Print a nice startup banner."""
    print()
    print("=" * 60)
    print("   वाक्य वाणी  —  Vakya Vani")
    print("   Indian Sign Language Alphabet Recognition System")
    print("=" * 60)
    print()


def main():
    print_banner()

    while True:
        print("  Choose an option:")
        print("  ─────────────────────────────────────────")
        print("  [1]  Extract features from dataset")
        print("  [2]  Train the recognition model")
        print("  [3]  Run real-time webcam detection")
        print("  [4]  Run full pipeline (1 → 2 → 3)")
        print("  [Q]  Quit")
        print()

        choice = input("  Enter your choice: ").strip().lower()

        if choice == "1":
            print("\n── Running Feature Extraction ──────────────────────────\n")
            from extract_features import run_extraction
            run_extraction()
            print()

        elif choice == "2":
            print("\n── Running Model Training ─────────────────────────────\n")
            from train_model import run_training
            run_training()
            print()

        elif choice == "3":
            print("\n── Launching Real-Time Detection ──────────────────────\n")
            from run_realtime import run_realtime
            run_realtime()
            print()

        elif choice == "4":
            print("\n── Running Full Pipeline ──────────────────────────────\n")

            print("► Step 1/3: Feature Extraction\n")
            from extract_features import run_extraction
            run_extraction()

            print("\n► Step 2/3: Model Training\n")
            from train_model import run_training
            run_training()

            print("\n► Step 3/3: Real-Time Detection\n")
            from run_realtime import run_realtime
            run_realtime()

            print()

        elif choice in ("q", "quit", "exit"):
            print("\n  Goodbye! 🙏\n")
            sys.exit(0)

        else:
            print("\n  [!] Invalid choice. Please enter 1, 2, 3, 4, or Q.\n")


# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
