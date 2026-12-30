"""feedback_store.py — recordings people confirmed, corrected or recorded in the app.

training_data/feedback/<id>.npy   Holistic keypoints, float16 [frames, 553, 3]
training_data/feedback/<id>.mp.npy  MediaPipe pose+hands keypoints, float16 [frames, 75, 3]
                                  (only while models/mp.pt is installed; for fine-tuning it later)
training_data/feedback.csv        id, word, kind, predicted, confidence, time
training_data/feedback_trained    number of rows the current fine-tuned model has seen

kind: "confirmed" (the prediction was right), "corrected" (the user picked the right
word) or "recorded" (a Dev Panel recording of a chosen word). Only keypoints are kept,
not video: they are all train_from_feedback.py needs and are ~100x smaller.
"""
import csv
import os
import threading
import time
import uuid

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(HERE, "training_data")
KP_DIR = os.path.join(DIR, "feedback")
CSV = os.path.join(DIR, "feedback.csv")
TRAINED = os.path.join(DIR, "feedback_trained")
FIELDS = ["id", "word", "kind", "predicted", "confidence", "time"]

_lock = threading.Lock()


def add(kp, word, kind, predicted="", confidence=0.0, mp_kp=None):
    """Store one recording's keypoints under `word`. Returns its id."""
    os.makedirs(KP_DIR, exist_ok=True)
    rid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    if mp_kp is not None:
        np.save(os.path.join(KP_DIR, rid + ".mp.npy"), mp_kp.astype(np.float16))
    np.save(os.path.join(KP_DIR, rid + ".npy"), kp.astype(np.float16))
    with _lock:
        new = not os.path.exists(CSV)
        with open(CSV, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(FIELDS)
            w.writerow([rid, word, kind, predicted or "", f"{confidence:.3f}",
                        time.strftime("%Y-%m-%d %H:%M:%S")])
    return rid


def rows():
    """All stored recordings whose keypoint file still exists."""
    if not os.path.exists(CSV):
        return []
    with _lock, open(CSV, newline="") as fh:
        return [r for r in csv.DictReader(fh) if os.path.exists(path(r))]


def path(row):
    return os.path.join(KP_DIR, row["id"] + ".npy")


def mp_path(row):
    """MediaPipe keypoints of a recording (may not exist)."""
    return os.path.join(KP_DIR, row["id"] + ".mp.npy")


def counts():
    out = {}
    for r in rows():
        out[r["word"]] = out.get(r["word"], 0) + 1
    return dict(sorted(out.items()))


def delete_word(word):
    """Delete every recording of `word`. Returns how many recordings remain."""
    keep = []
    for r in rows():
        if r["word"] == word:
            os.remove(path(r))
            if os.path.exists(mp_path(r)):
                os.remove(mp_path(r))
        else:
            keep.append(r)
    with _lock, open(CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(keep)
    set_trained(min(trained(), len(keep)))
    return len(keep)


def trained():
    try:
        with open(TRAINED) as fh:
            return int(fh.read().strip() or 0)
    except (OSError, ValueError):
        return 0


def set_trained(n):
    os.makedirs(DIR, exist_ok=True)
    with open(TRAINED, "w") as fh:
        fh.write(str(n))


def pending():
    """Recordings added since the last fine-tuning."""
    return max(0, len(rows()) - trained())
