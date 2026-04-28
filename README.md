# Live Emotion Detection

Webcam-based face detection and emotion classification with OpenCV and Keras.

The app opens your default webcam, detects faces, draws a bounding box around
each face, and labels each face with a smoothed emotion prediction. Press `q` to
quit the camera window.

## Requirements

- [Python 3.10](https://www.python.org/downloads/release/python-3100/)
- A webcam
- The model files included in `trained_models/`

Python 3.10 is recommended because the pinned TensorFlow/Keras dependencies in
`REQUIREMENTS.txt` are known to work with it.

To check your current Python version:

```bash
python --version
```

If that command does not work, try one of these:

```bash
python3 --version
py --version
```

Download Python from the official [Python downloads page](https://www.python.org/downloads/).
Windows users can also install Python from the
[Microsoft Store](https://apps.microsoft.com/search?query=python).

## Setup

Clone or download this project, then open a terminal in the project folder.

### macOS

If you use [Homebrew](https://brew.sh/), install Python 3.10 with:

```bash
brew install python@3.10
```

Create and activate a virtual environment:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r REQUIREMENTS.txt
```

### Linux

Install Python 3.10 with your distribution's package manager. For example, on
Ubuntu/Debian:

```bash
sudo apt update
sudo apt install python3.10 python3.10-venv python3-pip
```

Create and activate a virtual environment:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r REQUIREMENTS.txt
```

### Windows

Install Python 3.10 from the [official Python downloads page](https://www.python.org/downloads/release/python-3100/).
During installation, enable **Add Python to PATH** if the installer offers it.

Create and activate a virtual environment from PowerShell:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r REQUIREMENTS.txt
```

If PowerShell blocks the activation script, run:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Then try activating the virtual environment again.

## Run

With the virtual environment activated, start the app from the project root:

```bash
python src/main.py
```

Press `q` in the camera window to stop the app.

## Camera Access

If OpenCV reports that camera access was denied, allow your terminal app to use
the camera:

- **macOS:** System Settings -> Privacy & Security -> Camera
- **Windows:** Settings -> Privacy & security -> Camera
- **Linux:** Make sure your user has access to the webcam device and that no
  other app is already using the camera.

## Required Models

These files must exist:

```txt
trained_models/detection_models/haarcascade_frontalface_default.xml
trained_models/emotion_models/fer2013_mini_XCEPTION.102-0.66.hdf5
```
