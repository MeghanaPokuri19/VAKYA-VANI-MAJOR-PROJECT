"""
run_realtime.py — Real-time ISL Alphabet Recognition via Webcam
Patched for MediaPipe 0.10.30+ / Python 3.13

Controls:
    S — Speak the current word aloud (pyttsx3)
    C — Clear the current word
    Q — Quit

Dependencies:
    pip install mediapipe opencv-python numpy pyttsx3
"""

# Suppress TensorFlow and MediaPipe warnings
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TF logging
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Suppress oneDNN warnings
import warnings
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)
logging.getLogger('mediapipe').setLevel(logging.ERROR)

# Suppress absl logging (used by MediaPipe)
try:
    import absl.logging
    absl.logging.set_verbosity(absl.logging.ERROR)
except ImportError:
    pass

import pickle
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import HandLandmarkerOptions, RunningMode

# ─── Configuration ────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH   = os.path.join(BASE_DIR, "model.pkl")
CLASSES_PATH = os.path.join(BASE_DIR, "classes.npy")
LM_MODEL     = os.path.join(BASE_DIR, "hand_landmarker.task")

BUFFER_THRESHOLD = 15
CONFIDENCE_MIN   = 0.4

# Finger tip / PIP indices for open-palm detection
FINGER_TIPS = [4, 8, 12, 16, 20]
FINGER_PIPS = [3, 6, 10, 14, 18]


def normalise_landmarks(landmarks):
    """
    Normalise 21 hand landmarks relative to wrist (landmark 0).
    Must match extract_features.py exactly.
    """
    coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])
    wrist = coords[0].copy()
    coords -= wrist
    max_val = np.max(np.abs(coords))
    if max_val > 0:
        coords /= max_val
    return coords.flatten().reshape(1, -1)  # shape (1, 63)


def is_open_palm(landmarks):
    """Heuristic: all fingers extended = open palm = space."""
    extended = 0
    for tip_idx, pip_idx in zip(FINGER_TIPS, FINGER_PIPS):
        tip = landmarks[tip_idx]
        pip = landmarks[pip_idx]
        if tip_idx == 4:
            if abs(tip.x - pip.x) > 0.04:
                extended += 1
        else:
            if tip.y < pip.y:
                extended += 1
    return extended == 5


def run_realtime():
    """Main real-time inference loop."""

    # ── Load model & classes ─────────────────────────────────────────────────
    if not os.path.exists(MODEL_PATH) or not os.path.exists(CLASSES_PATH):
        print("[ERROR] model.pkl or classes.npy not found. Run train_model.py first.")
        return

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    classes = np.load(CLASSES_PATH, allow_pickle=True)
    print(f"[INFO] Model loaded — {len(classes)} classes: {', '.join(classes)}")

    # ── TTS ──────────────────────────────────────────────────────────────────
    try:
        import pyttsx3
        tts = pyttsx3.init()
        tts.setProperty("rate", 150)
        tts_available = True
    except Exception as e:
        print(f"[WARN] pyttsx3 unavailable ({e}). Speech disabled.")
        tts_available = False

    # ── Setup new MediaPipe HandLandmarker ───────────────────────────────────
    if not os.path.exists(LM_MODEL):
        print("[ERROR] hand_landmarker.task not found. Run extract_features.py first.")
        return

    base_options = mp_python.BaseOptions(model_asset_path=LM_MODEL)
    options = HandLandmarkerOptions(
        base_options=base_options,
        running_mode=RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    # ── Webcam ───────────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        return

    prev_letter    = ""
    letter_count   = 0
    current_word   = ""
    last_was_space = False

    print("\n[INFO] Webcam started.")
    print("         S=Speak  |  C=Clear  |  Q=Quit\n")

    with mp_vision.HandLandmarker.create_from_options(options) as detector:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            # Convert to RGB and wrap in MediaPipe Image
            img_rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
            result   = detector.detect(mp_image)

            predicted_letter = ""
            confidence       = 0.0

            if result.hand_landmarks:
                landmarks = result.hand_landmarks[0]

                # Draw landmarks manually (new API doesn't use mp_drawing the same way)
                for lm in landmarks:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (cx, cy), 4, (0, 255, 128), -1)

                # Draw connections (hardcoded for new MediaPipe API)
                connections = [
                    (0,1),(1,2),(2,3),(3,4),
                    (0,5),(5,6),(6,7),(7,8),
                    (0,9),(9,10),(10,11),(11,12),
                    (0,13),(13,14),(14,15),(15,16),
                    (0,17),(17,18),(18,19),(19,20),
                    (5,9),(9,13),(13,17)
                ]
                for conn in connections:
                    lm_a = landmarks[conn[0]]
                    lm_b = landmarks[conn[1]]
                    pt_a = (int(lm_a.x * w), int(lm_a.y * h))
                    pt_b = (int(lm_b.x * w), int(lm_b.y * h))
                    cv2.line(frame, pt_a, pt_b, (0, 180, 255), 2)

                # Open palm = space
                if is_open_palm(landmarks):
                    predicted_letter = "[SPACE]"
                    confidence = 1.0
                else:
                    features = normalise_landmarks(landmarks)
                    proba    = model.predict_proba(features)[0]
                    best_idx = np.argmax(proba)
                    confidence = proba[best_idx]
                    predicted_letter = classes[best_idx] if confidence >= CONFIDENCE_MIN else "?"

                # Letter buffering
                if predicted_letter == prev_letter:
                    letter_count += 1
                else:
                    prev_letter  = predicted_letter
                    letter_count = 1

                if letter_count == BUFFER_THRESHOLD:
                    if predicted_letter == "[SPACE]":
                        if not last_was_space:
                            current_word  += " "
                            last_was_space = True
                    elif predicted_letter != "?":
                        current_word  += predicted_letter
                        last_was_space = False
            else:
                predicted_letter = ""
                prev_letter  = ""
                letter_count = 0

            # ── Draw overlay ─────────────────────────────────────────────────
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, 90), (30, 30, 30), -1)
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

            if predicted_letter:
                display = predicted_letter if predicted_letter != "[SPACE]" else "SPACE"
                cv2.putText(frame, display, (20, 65),
                            cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 255, 128), 3, cv2.LINE_AA)
                cv2.putText(frame, f"Confidence: {confidence*100:.1f}%", (20, 85),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
                bar_len = min(int((letter_count / BUFFER_THRESHOLD) * 200), 200)
                cv2.rectangle(frame, (w-220, 20), (w-220+bar_len, 40), (0, 200, 255), -1)
                cv2.rectangle(frame, (w-220, 20), (w-20, 40), (100, 100, 100), 2)
            else:
                cv2.putText(frame, "No hand detected", (20, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (100, 100, 255), 2, cv2.LINE_AA)

            # Word bar at bottom
            overlay2 = frame.copy()
            cv2.rectangle(overlay2, (0, h-60), (w, h), (30, 30, 30), -1)
            cv2.addWeighted(overlay2, 0.7, frame, 0.3, 0, frame)
            cv2.putText(frame, f"Word: {current_word if current_word else '(empty)'}",
                        (20, h-20), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, "S=Speak  C=Clear  Q=Quit",
                        (w-300, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)

            cv2.imshow("ISL Alphabet Recognition — Vakya Vani", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            elif key in (ord("s"), ord("S")):
                if tts_available and current_word.strip():
                    print(f"[SPEAK] {current_word.strip()}")
                    tts.say(current_word.strip())
                    tts.runAndWait()
            elif key in (ord("c"), ord("C")):
                current_word   = ""
                last_was_space = False
                print("[INFO] Word cleared.")

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Webcam closed. Goodbye!")


if __name__ == "__main__":
    run_realtime()
