# Vakya Vani - ISL Alphabet Recognition System

**Vakya Vani** is an Indian Sign Language (ISL) Alphabet Recognition System that uses computer vision and machine learning to recognize hand gestures representing ISL letters in real-time.

## Features

- Real-time hand gesture recognition using webcam
- Supports all 26 ISL alphabets (A-Z)
- Text-to-speech functionality to speak recognized words
- Open palm gesture for adding spaces between words
- Visual confidence indicator and letter buffering for stable predictions

## Project Structure

```
VAKYA-VANI-MAJOR-PROJECT/
├── main.py              # Menu-driven entry point
├── extract_features.py  # Extract hand landmarks from dataset images
├── train_model.py       # Train Random Forest classifier
├── run_realtime.py      # Real-time webcam detection
├── dataset/             # ISL alphabet images (A-Z folders)
│   ├── a/
│   ├── b/
│   └── ... (z/)
├── requirements.txt     # Python dependencies
├── features.csv         # Extracted features (generated)
├── model.pkl            # Trained model (generated)
├── classes.npy          # Class labels (generated)
└── hand_landmarker.task # MediaPipe model (auto-downloaded)
```

## How to Run in Visual Studio Code

### Step 1: Prerequisites

1. **Install Python 3.9 or higher** from [python.org](https://www.python.org/downloads/)
   - During installation, check "Add Python to PATH"

2. **Install Visual Studio Code** from [code.visualstudio.com](https://code.visualstudio.com/)

3. **Install the Python Extension** in VS Code:
   - Open VS Code
   - Go to Extensions (Ctrl+Shift+X)
   - Search for "Python" by Microsoft and install it

### Step 2: Clone or Download the Project

```bash
git clone https://github.com/MeghanaPokuri19/VAKYA-VANI-MAJOR-PROJECT.git
cd VAKYA-VANI-MAJOR-PROJECT
```

Or download the ZIP file and extract it.

### Step 3: Open Project in VS Code

1. Open VS Code
2. File -> Open Folder -> Select the `VAKYA-VANI-MAJOR-PROJECT` folder

### Step 4: Create a Virtual Environment (Recommended)

Open the VS Code terminal (Ctrl+` or View -> Terminal) and run:

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Project

**Option A: Using the Main Menu**
```bash
python main.py
```

This will show a menu:
- Press `1` to extract features from dataset
- Press `2` to train the model
- Press `3` to run real-time detection
- Press `4` to run the full pipeline (1 -> 2 -> 3)
- Press `Q` to quit

**Option B: Run Individual Scripts**
```bash
# Step 1: Extract features from dataset images
python extract_features.py

# Step 2: Train the model
python train_model.py

# Step 3: Run real-time detection (requires webcam)
python run_realtime.py
```

## Usage Instructions

### Real-time Detection Controls

| Key | Action |
|-----|--------|
| `S` | Speak the current word aloud |
| `C` | Clear the current word |
| `Q` | Quit the application |

### Tips for Better Recognition

1. **Lighting**: Use good, even lighting on your hands
2. **Background**: Plain background works best
3. **Hand Position**: Keep your hand within the camera frame
4. **Steady Gestures**: Hold each gesture for about 1 second for stable detection
5. **Open Palm**: Show open palm with all fingers extended to add a space

## Pipeline Explanation

1. **Feature Extraction** (`extract_features.py`):
   - Reads images from `dataset/` folders (A-Z)
   - Uses MediaPipe to detect 21 hand landmarks
   - Normalizes landmarks relative to wrist position
   - Saves features to `features.csv`

2. **Model Training** (`train_model.py`):
   - Loads `features.csv`
   - Trains a Random Forest classifier (200 trees)
   - Evaluates with accuracy, classification report, and confusion matrix
   - Saves model to `model.pkl` and classes to `classes.npy`

3. **Real-time Detection** (`run_realtime.py`):
   - Opens webcam and detects hand landmarks
   - Predicts letters using the trained model
   - Uses letter buffering for stable predictions
   - Supports text-to-speech for speaking words

## Troubleshooting

### Common Issues

1. **"No module named 'mediapipe'"**
   ```bash
   pip install mediapipe
   ```

2. **"Cannot open webcam"**
   - Check if your webcam is connected and not in use by another application
   - Try changing the camera index in `run_realtime.py`: `cv2.VideoCapture(1)` instead of `cv2.VideoCapture(0)`

3. **"features.csv not found"**
   - Run `python extract_features.py` first before training

4. **"model.pkl not found"**
   - Run `python train_model.py` first before real-time detection

5. **pyttsx3 errors on Linux**
   ```bash
   sudo apt-get install espeak
   ```

6. **Low accuracy**
   - Ensure your dataset has clear, well-lit images
   - Add more diverse images to the dataset
   - Try adjusting `CONFIDENCE_MIN` in `run_realtime.py`

## Dataset Structure

The `dataset/` folder should contain subfolders for each letter (A-Z), with images of hand gestures:

```
dataset/
├── a/
│   ├── 0.jpg
│   ├── 1.jpg
│   └── ...
├── b/
│   ├── 0.jpg
│   └── ...
└── z/
    └── ...
```

## Dependencies

- Python 3.9+
- MediaPipe >= 0.10.9
- OpenCV >= 4.8.0
- NumPy >= 1.24.0
- Pandas >= 2.0.0
- scikit-learn >= 1.3.0
- Matplotlib >= 3.7.0
- Seaborn >= 0.12.0
- pyttsx3 >= 2.90

## License

This project is for educational purposes.

## Authors

Meghana Pokuri
