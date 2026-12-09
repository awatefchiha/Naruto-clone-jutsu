# Naruto Hand Sign Clone Jutsu

Real-time hand-sign recognition in Python that triggers a "shadow clone" effect from your webcam feed.

## How it works
1. **MediaPipe Hands** extracts 21 landmarks per hand (up to 2 hands).
2. Landmarks are normalized (wrist-centered, scale-invariant) into a 126-feature vector.
3. A **Random Forest** classifier predicts the hand sign (`clone` or `none`).
4. When the clone sign is held for ~10 frames, **MediaPipe Selfie Segmentation** isolates the person, and shifted copies are composited into the frame with a smoke-puff effect.

## Files
- `collect.py`: record landmark samples for a sign (`python3 collect.py clone`)
- `train.py`: train the classifier on `data.csv`, saves `sign_clf.joblib`
- `main.py`: live webcam demo

## Setup
```bash
pip install -r requirements.txt
```
Note: `mediapipe==0.10.21` is required, newer versions removed the `mp.solutions` API used here.

## Usage
```bash
python3 collect.py clone   # space = start/stop recording, q = quit
python3 collect.py none    # random non-clone hand poses
python3 train.py
python3 main.py            # make the clone sign and hold it
```

## Extending
Add more signs by recording new labels, retraining, and adding a new `if sign == ...` branch in `main.py`.

## Stack
Python, OpenCV, MediaPipe, scikit-learn
