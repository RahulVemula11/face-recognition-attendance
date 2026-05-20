# Architecture & Design Notes

The questions you'll be asked about this project, and the answers.

## The pipeline

```
Webcam frame
   │  convert to grayscale
   ▼
Haar cascade  ──  finds WHERE faces are  →  (x, y, w, h) boxes
   │  crop + resize each face to 200×200
   ▼
LBPH recognizer  ──  identifies WHOSE face  →  (label, distance)
   │  distance below threshold?
   ▼
Storage  ──  mark attendance (once per person per day)
```

## Key questions

**Q: What's the difference between detection and recognition?**
Detection finds *where* a face is in the image (Haar cascade). Recognition figures
out *who* it is (LBPH). They're separate steps — you detect first, then recognise
the cropped face.

**Q: How does LBPH work?**
For each face it computes Local Binary Patterns — for every pixel, it compares
the surrounding pixels and encodes the result as a binary number, which captures
local texture. It builds a histogram of these patterns. To recognise a new face,
it compares that face's histogram against the trained ones and returns the closest
match plus a **distance**. Lower distance = more similar = more confident.

**Q: Why is "confidence" lower-is-better?**
Because LBPH's value is really a *distance* between histograms, not a probability.
Distance 0 would be identical. So we accept a match only when the distance is
*below* a threshold (we use 70); above that, we call it Unknown.

**Q: Why grayscale and fixed 200×200 size?**
LBPH works on texture, not colour, so grayscale is enough and faster. Resizing all
faces to the same dimensions means the histograms are comparable.

**Q: How do you stop one person being marked 100 times as they sit on camera?**
Two layers: in a session we track who's already been marked, and at the database
level a `UNIQUE(user_id, marked_on)` constraint guarantees one row per person per
day even across restarts.

**Q: Why MySQL AND MongoDB?**
The attendance log is structured, relational, append-only tabular data — a natural
fit for MySQL. User profiles (and potentially face metadata/media) are more
document-shaped and flexible — a fit for MongoDB. The code abstracts both behind a
single storage interface, and falls back to SQLite + JSON when they aren't running.

**Q: What's the biggest limitation?**
LBPH is a classical method — fast and light, but less accurate than modern deep-
learning face embeddings, and it can be fooled by a photo (no liveness detection).
The README lists these as future improvements, which shows you understand where it
sits.

## The one install gotcha

`cv2.face.LBPHFaceRecognizer_create()` only exists in **opencv-contrib-python**.
The plain `opencv-python` package does not include the `face` module. Installing
both at once causes conflicts. The engine checks for `cv2.face` on startup and
prints a clear fix if it's missing.
