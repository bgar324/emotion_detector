# Live Emotion Detection

Webcam-based face detection and emotion classification with OpenCV and Keras.

The app opens the default webcam, detects faces, draws a bounding box around each
face, and labels each face with the smoothed predicted emotion. Press `q` to exit.

## Setup

Use Python 3.10.
```bash
brew install python@3.10
```

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r REQUIREMENTS.txt
```

## Run

```bash
cd src
python video_emotion_color_demo.py
```

If OpenCV reports that camera access was denied, allow your terminal app to use
the camera in macOS System Settings, then rerun the command.

## Required Models

These files must exist:

```txt
trained_models/detection_models/haarcascade_frontalface_default.xml
trained_models/emotion_models/fer2013_mini_XCEPTION.102-0.66.hdf5
```
