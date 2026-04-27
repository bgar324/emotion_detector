'''
load the model : face & emotion detection model
detect face
crop the face
preprocess the face -> 0 to 255 -> 0.0 to 1.0 -> -1.0 to 1.0
predict the emotion
draw the emotion on the webcam.
''' 

# - deque keeps a rolling window of recent emotion predictions
# - Path builds reliable file paths
# - mode finds the most common recent emotion for smoothing

from collections import deque
from pathlib import Path
from statistics import mode

# - cv2 handles webcam input, face detection, image resizing, and drawing
# - numpy handles array operations and model input formatting
# - load_model loads the trained Keras emotion model

import cv2
import numpy as np
from keras.models import load_model

BASE_DIR = Path(__file__).resolve().parents[1]

FACE_MODEL_PATH = BASE_DIR / "trained_models/detection_models/haarcascade_frontalface_default.xml"
EMOTION_MODEL_PATH = BASE_DIR / "trained_models/emotion_models/fer2013_mini_XCEPTION.102-0.66.hdf5"

EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

COLORS = {
    "angry": (255, 70, 70),
    "disgust": (120, 255, 120),
    "fear": (180, 120, 255),
    "happy": (255, 220, 80),
    "sad": (80, 140, 255),
    "surprise": (80, 240, 255),
    "neutral": (120, 255, 160),
}

def crop_face(gray_frame, face, offsets=(15,25)):
  # face returns four numbers x (bottom left), y (top right)
  # width of the face box and height of face box
  x, y, w, h = face
  x_offset, y_offset = offsets
  height, width = gray_frame.shape[:2] # take the first two values
  
  # gates against face being out of view
  x1 = max(0, x - x_offset)
  x2 = min(width, x + w + x_offset)
  y1 = max(0, y - y_offset)
  y2 = min(height, y + h + y_offset)

  # num py does y,x
  return gray_frame[y1:y2, x1:x2]

# defined later, but the image size the emotion model expects every face crop to be.
def preprocess_face(face, target_size):
  # resize it
  face = cv2.resize(face, target_size)
  # convert face range from to 0 to 255 to 0.0 to 1.0
  face = face.astype("float32") / 255.0
  # goes from 0.0 to 1.0 to -1.0 to 1.0
  face = (face - 0.5) * 2.0

  # at this point, our face is still like smth like: (64,64)
  # we want to add two dimensions, to signify that we're one sending one image, 
  # with one channel: gray scale

  face = np.expand_dims(face, axis = 0)
  face = np.expand_dims(face, axis = -1)
  return face

def predict_emotion(emotion_model, face, target_size):
  processed_face = preprocess_face(face, target_size)
  # verbose = 0 keeps the terminal clean
  # [0] takes the first prediction it gets
  prediction = emotion_model.predict(processed_face, verbose=0)[0]
  # argmax returns the index of the biggest number of emotion that is the most frequest in the prediction list
  return EMOTIONS[np.argmax(prediction)]

def smooth_emotion(emotion_window, emotion):
  # look at recent predicitions
  # return the most common one
  # if that fails then return the current emotion
  emotion_window.append(emotion)
  try:
    return mode(emotion_window)
  except Exception:
    return emotion

def draw_prediction(frame, face, emotion):
  x, y, w, h = face
  # neutral is fallback
  color = COLORS.get(emotion, COLORS["neutral"])

  # drawing, 3 is thickness, for face
  cv2.rectangle(frame, (x,y), (x + w, y + h), color, 3)
  # -1 means to fill the rectangle, label.
  cv2.rectangle(frame, (x, y - 35), (x + 160, y), color, -1)

  cv2.putText(
    frame,
    emotion,
    (x + 10, y - 10),
    cv2.FONT_HERSHEY_SIMPLEX,
    # font scale
    0.8,
    # text color
    (20, 20, 20),
    # thickness
    2,
    # anti-aliasing so helps smoothing
    cv2.LINE_AA
  )

def main():
  # define models
  face_detector = cv2.CascadeClassifier(str(FACE_MODEL_PATH))
  # not load the training config,
  emotion_model = load_model(str(EMOTION_MODEL_PATH), compile=False)

  # b/c our keras image model has an input shape (None, 64, 64, 1)
  # batch size, image height, image width, color channel
  # we just want to take the image height and width for our target size.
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
      # controls how much the detector shrinks or scales the image while searching
      # 1.3 more fast and less precise
      scaleFactor = 1.3,
      # controls how strict the detector is before accepting something as a face
      # 5 is a good medium, lower is more lenient, higher is more strict
      minNeighbors = 5
    )

    #iterate over each face in the faces list
    for face in faces:
      # crop said face
      cropped_face = crop_face(gray_frame, face)
      # if that face doesnt have a size continue
      if cropped_face.size == 0:
        continue

      # get the emotion of the face
      try:
        emotion = predict_emotion(emotion_model, cropped_face, target_size)
      # error? continue
      except cv2.error:
        continue

      # stabilize the emotion with the window
      stable_emotion = smooth_emotion(emotion_window, emotion)
      # then draw the prediction.
      draw_prediction(frame, face, stable_emotion)

    # window naming
    cv2.imshow("Live Emotion Detection", frame)

    # listenign for the key to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
      break
  
  webcam.release()
  cv2.destroyAllWindows()
  
if __name__ == "__main__":
  main()