# Face Recognition Attendance System

A desktop application that marks attendance automatically by recognising faces
from a live webcam feed. Built with **Python + OpenCV (LBPH)**, with a Tkinter
GUI and a pluggable storage layer (**MySQL** for the attendance log, **MongoDB**
for user profiles, with an automatic local fallback so it runs out of the box).

> **Note:** This is a desktop computer-vision app — it needs a **webcam**, so it
> can't run as a hosted "live demo" link. Clone it and run it locally (steps
> below). Screenshots are in [`docs/`](./docs).

---

## What it does

- **Register a person** — captures ~30 face samples from the webcam and trains
  the recognizer on them.
- **Take attendance** — opens the webcam, detects and recognises faces in real
  time, and marks recognised people present (once per person per day).
- **View the log** — a table of who was marked present, with date and time.

## How it works

Two distinct computer-vision steps:

| Step | Question it answers | Technique |
|------|--------------------|-----------|
| **Detection** | *Is there a face, and where?* | Haar cascade (`haarcascade_frontalface_default.xml`) |
| **Recognition** | *Whose face is it?* | **LBPH** (Local Binary Patterns Histograms) |

LBPH builds a histogram of local texture patterns for each face, then identifies
a new face by finding the closest trained histogram. Its "confidence" value is a
**distance** — *lower means a better match* — so a face is only accepted when the
distance is below a set threshold; otherwise it is labelled *Unknown*.

"One mark per person per day" is enforced by a `UNIQUE(user_id, marked_on)`
database constraint, not fragile app logic.

## Tech stack

Python · OpenCV (`opencv-contrib-python`) · NumPy · Tkinter · MySQL · MongoDB
(SQLite + JSON fallback)

---

## Running it locally

**Requirements:** Python 3.9+, a webcam.

```bash
git clone https://github.com/RahulVemula11/face-recognition-attendance.git
cd face-recognition-attendance
pip install -r requirements.txt
python src/app.py
```

> **Important:** face recognition uses `cv2.face`, which only ships in
> **`opencv-contrib-python`** — not the base `opencv-python`. If you have the
> base package installed, uninstall it first:
> ```bash
> pip uninstall opencv-python
> pip install opencv-contrib-python
> ```

### Using the real databases (optional)

By default the app stores everything in a local SQLite file + JSON, so it runs
with no setup. To use the production databases instead, start MySQL and MongoDB
and set these environment variables before launching:

```bash
export MYSQL_HOST=localhost MYSQL_USER=root MYSQL_PASSWORD=yourpass
export MONGO_URI=mongodb://localhost:27017/
```

The app detects them automatically and switches over (you'll see this in the
console on startup).

---

## Project structure

```
face-recognition-attendance/
├── src/
│   ├── app.py           # Tkinter GUI (register / attendance / log)
│   ├── face_engine.py   # Haar detection + LBPH recognition
│   └── storage.py       # MySQL + MongoDB with SQLite/JSON fallback
├── data/                # captured faces + trained model (gitignored)
├── docs/                # screenshots
└── requirements.txt
```

## Possible improvements

- Swap LBPH for a deep-learning embedding model (e.g. FaceNet) for higher accuracy
- Liveness detection to prevent photo spoofing
- Export attendance to CSV / email reports
- Multi-camera support

---

Built by Rahul Bhushan Vemula.
