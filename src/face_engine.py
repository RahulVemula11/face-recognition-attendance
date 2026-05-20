"""
face_engine.py — the computer-vision core.

Two distinct jobs, often confused in interviews:

  DETECTION  = "Is there a face, and WHERE is it?"  -> Haar cascade
  RECOGNITION = "WHOSE face is it?"                  -> LBPH

LBPH = Local Binary Patterns Histograms. For each face it builds a histogram of
local texture patterns, then identifies a new face by finding the trained face
whose histogram is closest. It returns a label (which person) and a "confidence"
value that is actually a DISTANCE — so LOWER means a BETTER match.

NOTE: LBPHFaceRecognizer lives in cv2.face, which ships in the
`opencv-contrib-python` package — NOT the base `opencv-python`. This is the #1
gotcha for this project.
"""

import os
import cv2
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
FACES_DIR = os.path.join(DATA_DIR, "faces")        # raw captured samples
MODEL_PATH = os.path.join(DATA_DIR, "lbph_model.yml")  # trained recognizer
os.makedirs(FACES_DIR, exist_ok=True)

# Haar cascade for frontal-face detection ships with OpenCV.
CASCADE_PATH = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")

# Below this LBPH distance we accept a match; above it we treat the face as "unknown".
CONFIDENCE_THRESHOLD = 70.0
SAMPLES_PER_PERSON = 30
FACE_SIZE = (200, 200)  # all faces normalized to this size before training


class FaceEngine:
    def __init__(self):
        self.detector = cv2.CascadeClassifier(CASCADE_PATH)
        if self.detector.empty():
            raise RuntimeError(f"Could not load Haar cascade at {CASCADE_PATH}")

        # cv2.face requires opencv-contrib-python.
        if not hasattr(cv2, "face"):
            raise RuntimeError(
                "cv2.face not found. Install the contrib build:\n"
                "    pip uninstall opencv-python\n"
                "    pip install opencv-contrib-python")
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self._trained = False
        if os.path.exists(MODEL_PATH):
            self.recognizer.read(MODEL_PATH)
            self._trained = True

    # ---------- DETECTION ----------

    def detect_faces(self, gray_frame):
        """Return a list of (x, y, w, h) boxes for faces found in a grayscale frame."""
        return self.detector.detectMultiScale(
            gray_frame, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))

    # ---------- CAPTURING SAMPLES (for registration) ----------

    def capture_samples(self, user_id, on_progress=None, camera_index=0):
        """
        Open the webcam and grab SAMPLES_PER_PERSON cropped face images for one user.
        Saves them as data/faces/<user_id>/<n>.png. Returns how many were captured.
        """
        person_dir = os.path.join(FACES_DIR, str(user_id))
        os.makedirs(person_dir, exist_ok=True)

        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise RuntimeError("Could not open webcam. Is another app using it?")

        count = 0
        try:
            while count < SAMPLES_PER_PERSON:
                ok, frame = cap.read()
                if not ok:
                    break
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                for (x, y, w, h) in self.detect_faces(gray):
                    face = cv2.resize(gray[y:y + h, x:x + w], FACE_SIZE)
                    count += 1
                    cv2.imwrite(os.path.join(person_dir, f"{count}.png"), face)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 0), 2)
                    cv2.putText(frame, f"Captured {count}/{SAMPLES_PER_PERSON}",
                                (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)
                    if on_progress:
                        on_progress(count, SAMPLES_PER_PERSON)
                    break  # one face per frame keeps samples clean

                cv2.imshow("Registering face - look at the camera (ESC to cancel)", frame)
                if cv2.waitKey(1) & 0xFF == 27:  # ESC
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
        return count

    # ---------- TRAINING ----------

    def train(self):
        """Train (or retrain) LBPH on every captured sample across all people."""
        images, labels = [], []
        for person_id in os.listdir(FACES_DIR):
            person_dir = os.path.join(FACES_DIR, person_id)
            if not os.path.isdir(person_dir):
                continue
            for fname in os.listdir(person_dir):
                if not fname.lower().endswith(".png"):
                    continue
                img = cv2.imread(os.path.join(person_dir, fname), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                images.append(img)
                labels.append(int(person_id))

        if not images:
            return 0  # nothing to train on yet

        self.recognizer.train(images, np.array(labels))
        self.recognizer.write(MODEL_PATH)
        self._trained = True
        return len(images)

    # ---------- RECOGNITION ----------

    def recognize(self, gray_face):
        """
        Given a cropped grayscale face, return (user_id, distance).
        Lower distance = better match. Returns (None, distance) if below threshold
        confidence (i.e. distance too high = unknown).
        """
        if not self._trained:
            return None, None
        face = cv2.resize(gray_face, FACE_SIZE)
        label, distance = self.recognizer.predict(face)
        if distance <= CONFIDENCE_THRESHOLD:
            return label, distance
        return None, distance
