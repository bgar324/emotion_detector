'''
load the model: face & emotion detection model
recognize: detect the face
reconstruct: crop the face
reorganize: preprocess 0 to 255 -> 0.0 to 1.0 -> -1.0 to 1.0
'''

from collections import deque
from pathlib import Path
from statistics import mode

import cv2
import numpy as np
from keras.models import load_model

BASE_DIR = Path(__file__).resolve().parents[1]

FACE_MODEL_PATH = BASE_DIR / "trained_models/detection_models/haarcascade_frontalface_default.xml"
EMOTION_MODEL_PATH = BASE_DIR / "trained_models/emotion_models/fer2013_mini_XCEPTION.102-0.66.hdf5"

EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

COLORS = {
  # RGB
  "angry" : (255,70,70),
  "disgust" : (120,255,120),
  "fear" : (180,120,255),
  "happy": (255, 220, 80),
  "sad": (80, 140, 255),
  "surprise": (80, 240, 255),
  "neutral": (120, 255, 160),
}

def crop_face(gray_frame, face, offsets=(15,25)):
  x,y,w,h = face
  x_offset, y_offset = offsets
  height, width = gray_frame.shape[:2]

  x1 = max(0, x - x_offset)
  x2 = min(width, x + w + x_offset)
  y1 = max(0, y - y_offset)
  y2 = min(height, y + h + y_offset)

  return gray_frame[y1:y2, x1:x2]

def preprocess_face(face, target_size):
  face = cv2.resize(face, target_size)
  # 0.0 to 1.0
  face = face.astype("float32") / 255.0
  # -1.0 to 1.0
  face = (face - 0.5) * 2.0

  # (64,64) => one to send an image
  # gray scale

  face = np.expand_dims(face, axis = 0)
  face = np.expand_dims(face, axis = -1)

  return face

def predict_emotion(emotion_model, face, target_size):
  processed_face = preprocess_face(face, target_size)
  prediction = emotion_model.predict(processed_face, verbose=0)[0]
  return EMOTIONS[np.argmax(prediction)]

def smooth_emotion(emotion_window, emotion):
  emotion_window.append(emotion)
  try:
    return mode(emotion_window)
  except Exception:
    return emotion
  
def draw_prediction(frame, face, emotion):
  x, y, w, h = face
  color = COLORS.get(emotion, COLORS["neutral"])

  cv2.rectangle(frame, (x,y), (x + w, y + h), color, 3)
  cv2.rectangle(frame, (x, y - 35), (x + 160, y), color, -1)

  cv2.putText(
    frame,
    emotion,
    (x + 10, y - 10),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (20, 20, 20),
    2,
    cv2.LINE_AA
  )

def main():
  face_detector = cv2.CascadeClassifier(str(FACE_MODEL_PATH))
  emotion_model = load_model(str(EMOTION_MODEL_PATH), compile=False)

  # (None, 64, 64, 1)

  target_size = emotion_model.input_shape[1:3]
  emotion_window = deque(maxlen=10)
  webcam = cv2.VideoCapture(0)

  while True:
    success, frame = webcam.read()

    if not success:
      break

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(
      gray_frame,
      scaleFactor=1.3,
      minNeighbors=5
    )

    for face in faces:
      cropped_face = crop_face(gray_frame, face)
      if cropped_face.size == 0:
        continue

      try:
        emotion = predict_emotion(emotion_model, cropped_face, target_size)
      except cv2.error:
        continue

      stable_emotion = smooth_emotion(emotion_window, emotion)
      draw_prediction(frame, face, stable_emotion)

    cv2.imshow("Live Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
      break

  webcam.release()
  cv2.destroyAllWindows()

if __name__ == "__main__":
  main()