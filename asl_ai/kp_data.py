"""Keypoint features and augmentation for the sign classifier."""
import csv
import os

import warnings

import numpy as np

warnings.filterwarnings("ignore", "Mean of empty slice")

from extract_keypoints import video_key
from vocab import CLASSES

# KP_LAYOUT=holistic (default): [frames, 553, 3] arrays from extract_keypoints.py (with face).
# KP_LAYOUT=gpu: [frames, 75, 3] arrays from extract_gpu.py (pose 33, left hand, right hand; no face).
LAYOUT = os.environ.get("KP_LAYOUT", "holistic")
assert LAYOUT in ("holistic", "gpu"), LAYOUT
# Offsets into the arrays (holistic layout, used by make_mediapipe.py too).
POSE, FACE, LHAND, RHAND = 0, 33, 511, 532
if LAYOUT == "gpu":
    FACE, LHAND, RHAND = None, 33, 54
POSE_IDX = [0, 2, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
# Mirror partner of each POSE_IDX entry (MediaPipe left/right pose pairs).
_POSE_PAIRS = {2: 5, 7: 8, 9: 10, 11: 12, 13: 14, 15: 16, 17: 18, 19: 20, 21: 22}
_POSE_PAIRS.update({b: a for a, b in list(_POSE_PAIRS.items())})
POSE_MIRROR = [POSE_IDX.index(_POSE_PAIRS.get(i, i)) for i in POSE_IDX]
LIPS = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 146, 91, 181, 84, 17, 314, 405,
        321, 375, 78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 95, 88, 178, 87, 14, 317,
        402, 318, 324, 308]
FACE_EXTRA = [33, 133, 362, 263, 70, 300, 105, 334, 1, 152]  # eyes, brows, nose, chin
FACE_IDX = LIPS + FACE_EXTRA if LAYOUT == "holistic" else []
N_POSE, N_FACE, N_HAND = len(POSE_IDX), len(FACE_IDX), 21
MAX_LEN = 64


def load_split(index_csv, kp_dir, splits):
    """Return (list of [T, P, 3] float32 arrays, labels, rows) for the given splits."""
    cls = {c: i for i, c in enumerate(CLASSES)}
    seqs, labels, rows = [], [], []
    with open(index_csv, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["split"] not in splits:
                continue
            f = os.path.join(kp_dir, video_key(r["path"]) + ".npy")
            if not os.path.exists(f):
                continue
            a = np.load(f).astype(np.float32)
            seqs.append(select(a))
            labels.append(cls[r["word"]])
            rows.append(r)
    return seqs, np.array(labels), rows


def select(a):
    """Keep the landmarks we use: pose subset, face subset, left hand, right hand."""
    parts = [a[:, POSE + np.array(POSE_IDX)]]
    if FACE_IDX:
        parts.append(a[:, FACE + np.array(FACE_IDX)])
    parts += [a[:, LHAND:LHAND + N_HAND], a[:, RHAND:RHAND + N_HAND]]
    return np.concatenate(parts, axis=1)


S_POSE = slice(0, N_POSE)
S_FACE = slice(N_POSE, N_POSE + N_FACE)
S_LH = slice(N_POSE + N_FACE, N_POSE + N_FACE + N_HAND)
S_RH = slice(N_POSE + N_FACE + N_HAND, N_POSE + N_FACE + 2 * N_HAND)


def mirror(x):
    """Flip left/right: negate x around 0.5, swap hands and pose pairs."""
    x = x.copy()
    x[..., 0] = 1.0 - x[..., 0]
    lh, rh = x[:, S_LH].copy(), x[:, S_RH].copy()
    x[:, S_LH], x[:, S_RH] = rh, lh
    x[:, S_POSE] = x[:, S_POSE][:, POSE_MIRROR]
    return x


def canonical(x):
    """Mirror so the more-visible hand is always the (image-)right hand slot."""
    lh = np.isfinite(x[:, S_LH, 0]).any(1).sum()
    rh = np.isfinite(x[:, S_RH, 0]).any(1).sum()
    return mirror(x) if lh > rh else x


def trim(x, margin=3):
    """Drop leading/trailing frames without any hand."""
    has = np.isfinite(x[:, S_LH.start:S_RH.stop, 0]).any(1)
    if not has.any():
        return x
    i, j = np.argmax(has), len(has) - np.argmax(has[::-1])
    return x[max(0, i - margin):min(len(x), j + margin)]


def landmark_noise(x, rng):
    """Noise like a shaky webcam/detector on one [T, P, 3] sequence (image coordinates):
    per-point jitter of a random strength, and a hand occasionally missed in some frames."""
    x = x.copy()
    if rng.random() < 0.8:
        x[..., :2] += rng.normal(0, rng.uniform(0.001, 0.006), x[..., :2].shape)
    for s in (S_LH, S_RH):
        if len(x) > 8 and rng.random() < 0.3:
            x[rng.random(len(x)) < 0.15, s] = np.nan
    return x


def augment(x, rng):
    """Random spatial and temporal changes on one [T, P, 3] sequence."""
    T = len(x)
    # Speed change and random temporal crop.
    speed = rng.uniform(0.75, 1.35)
    n = max(4, int(round(T / speed)))
    t = np.linspace(0, T - 1, n)
    t += rng.uniform(-0.4, 0.4, n)
    x = x[np.clip(np.round(t), 0, T - 1).astype(int)]
    if len(x) > 8 and rng.random() < 0.5:
        keep = rng.uniform(0.8, 1.0)
        L = max(8, int(len(x) * keep))
        s = rng.integers(0, len(x) - L + 1)
        x = x[s:s + L]
    # Affine in the image plane about the shoulder centre.
    c = np.nanmean(x[:, S_POSE][:, [7, 8], :2].reshape(-1, 2), 0)
    if not np.isfinite(c).all():
        c = np.array([0.5, 0.5])
    ang = np.deg2rad(rng.uniform(-15, 15))
    sc = rng.uniform(0.85, 1.15)
    sh = rng.uniform(-0.15, 0.15)
    m = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]) @ \
        np.array([[1, sh], [0, 1]]) * sc
    xy = (x[..., :2] - c) @ m.T + c + rng.uniform(-0.05, 0.05, 2)
    x = np.concatenate([xy, x[..., 2:]], -1)
    # Small per-hand jitter in size/position (hand shape is what matters).
    for s in (S_LH, S_RH):
        if rng.random() < 0.5:
            h = x[:, s, :2]
            hc = np.nanmean(h, 1, keepdims=True)
            x[:, s, :2] = (h - hc) * rng.uniform(0.9, 1.1) + hc
    # Drop parts or frames.
    if rng.random() < 0.15:
        x[:, S_FACE] = np.nan
    if rng.random() < 0.05:
        x[:, S_LH] = np.nan
    if len(x) > 8 and rng.random() < 0.3:
        drop = rng.random(len(x)) < 0.1
        x[drop] = np.nan
    return x


def features(x):
    """[T, P, 3] -> [L, F] feature matrix (L <= MAX_LEN) plus frame mask."""
    if len(x) > MAX_LEN:
        x = x[np.linspace(0, len(x) - 1, MAX_LEN).round().astype(int)]
    sh = x[:, S_POSE][:, [7, 8], :2]  # shoulders
    centre = np.nanmean(sh.reshape(-1, 2), 0)
    width = np.nanmean(np.linalg.norm(sh[:, 0] - sh[:, 1], axis=-1))
    if not np.isfinite(centre).all():
        centre = np.nanmean(x[..., :2].reshape(-1, 2), 0)
    if not np.isfinite(width) or width < 1e-3:
        width = 0.25
    g = (x[..., :2] - centre) / width  # global, body-relative
    feats = [g.reshape(len(x), -1)]
    for s in (S_LH, S_RH):  # hand shape: relative to wrist, unit size
        h = x[:, s]
        w = h[:, :1]
        size = np.linalg.norm(h[:, 9, :2] - h[:, 0, :2], axis=-1)[:, None, None]
        feats.append(((h - w) / np.maximum(size, 1e-3)).reshape(len(x), -1))
    f = np.concatenate(feats, -1)
    vel = np.diff(f[:, :g[0].size], axis=0, prepend=f[:1, :g[0].size])
    present = np.stack([np.isfinite(x[:, s, 0]).any(1) for s in (S_LH, S_RH, S_FACE)], -1)
    f = np.concatenate([f, vel, present.astype(np.float32)], -1)
    f = np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(f, -10, 10).astype(np.float32)


N_FEATURES = (N_POSE + N_FACE + 2 * N_HAND) * 2 + 2 * N_HAND * 3 + (N_POSE + N_FACE + 2 * N_HAND) * 2 + 3
