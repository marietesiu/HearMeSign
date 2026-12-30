"""Extract MediaPipe body and hand keypoints on the GPU (no face).

The Holistic task can't run on the GPU here (its face blendshape model fails), so this
runs PoseLandmarker (full) and HandLandmarker instead. The face is left out on purpose:
it matters little for these signs and would swamp a model with 478 extra points.
Output: float16 [frames, 75, 3] (x, y, z), pose 33, left hand 21, right hand 21 (the
Kaggle WLASL layout), NaN where not found. Hands are assigned by the nearest pose wrist
(left = person's left, pose landmark 15), the same convention as Holistic, and each
hand is also searched in a close-up around its pose wrist (as Holistic does), which
finds small or blurred hands the whole-frame pass misses.
Needs the NVIDIA EGL driver: __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
Usage: python -sE extract_gpu.py INDEX_CSV OUT_DIR MODEL_DIR [WORKERS]
"""
import csv
import os
import sys
import time
from multiprocessing import Pool

from extract_keypoints import N_HAND, N_POSE, _points, video_key

_models = None
_landmarkers = None
_clock = 0  # VIDEO-mode timestamps must keep increasing across the videos a worker handles


def _init(model_dir):
    global _models
    _models = model_dir


def _create():
    from mediapipe.tasks.python import BaseOptions, vision

    def base(name):
        return BaseOptions(model_asset_path=os.path.join(_models, name),
                           delegate=BaseOptions.Delegate.GPU)
    video = vision.RunningMode.VIDEO
    low = dict(min_hand_detection_confidence=0.2, min_hand_presence_confidence=0.2,
               min_tracking_confidence=0.2)
    return (
        vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=base("pose_landmarker_full.task"), running_mode=video)),
        vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=base("hand_landmarker.task"), running_mode=video, num_hands=2, **low)),
        vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=base("hand_landmarker.task"), running_mode=vision.RunningMode.IMAGE,
            num_hands=1)),
    )


def _crop_hand(rgb, pose, side_idx, crop_lm, mp, np):
    """Run the hand model on a square around one pose wrist, like Holistic's hand ROI.

    side_idx 0 = person's left (pose wrist 15, pinky 17, index 19), 1 = right.
    Returns [21, 3] in full-image coordinates, or None.
    """
    w, pk, ix = (15, 17, 19) if side_idx == 0 else (16, 18, 20)
    if np.isnan(pose[[w, pk, ix], 0]).any():
        return None
    H, W = rgb.shape[:2]
    px = pose[[w, pk, ix], :2] * (W, H)
    tip = (px[1] + px[2]) / 2
    center = px[0] + (tip - px[0]) * 0.7
    side = max(4.0 * np.linalg.norm(tip - px[0]), 0.12 * min(W, H))
    x0, y0 = int(center[0] - side / 2), int(center[1] - side / 2)
    s = int(side)
    if x0 + s <= 0 or y0 + s <= 0 or x0 >= W or y0 >= H:
        return None
    crop = np.zeros((s, s, 3), np.uint8)
    ax0, ay0, ax1, ay1 = max(x0, 0), max(y0, 0), min(x0 + s, W), min(y0 + s, H)
    crop[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0] = rgb[ay0:ay1, ax0:ax1]
    r = crop_lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
    if not r.hand_landmarks:
        return None
    h = _points(r.hand_landmarks[0], N_HAND, np)
    h[:, 0] = (h[:, 0] * s + x0) / W
    h[:, 1] = (h[:, 1] * s + y0) / H
    h[:, 2] *= s / W
    return h


def _hands(result, pose, np):
    """Return (left, right) [21, 3] arrays, assigning each hand to the closer pose wrist."""
    out = [np.full((N_HAND, 3), np.nan, np.float32) for _ in range(2)]
    if not result.hand_landmarks:
        return out
    pts = [_points(h, N_HAND, np) for h in result.hand_landmarks]
    if np.isnan(pose[15, 0]):
        # No pose: use the model's handedness, which assumes a mirrored image,
        # so its "Right" is the person's left hand.
        for p, hd in zip(pts, result.handedness):
            out[0 if hd[0].category_name == "Right" else 1] = p
        return out
    wrists = pose[[15, 16], :2]
    d = np.array([[np.linalg.norm(p[0, :2] - w) for w in wrists] for p in pts])
    if len(pts) == 1:
        out[int(np.argmin(d[0]))] = pts[0]
    else:
        same = d[0, 0] + d[1, 1] <= d[0, 1] + d[1, 0]
        out[0], out[1] = (pts[0], pts[1]) if same else (pts[1], pts[0])
    return out


def extract(job):
    path, out_path = job
    import cv2
    import mediapipe as mp
    import numpy as np

    global _landmarkers, _clock
    if _landmarkers is None:  # GPU setup is slow, so each worker keeps its models
        _landmarkers = _create()
    pose_lm, hand_lm, crop_lm = _landmarkers
    _clock += 10_000  # gap between videos
    frames, ts = [], _clock
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = _clock + int(i * 1000 / fps)
        p, h = pose_lm.detect_for_video(image, ts), hand_lm.detect_for_video(image, ts)
        pose = _points(p.pose_landmarks[0] if p.pose_landmarks else None, N_POSE, np)
        hands = _hands(h, pose, np)
        for k in (0, 1):  # look closer near the wrist for a hand the whole-frame pass missed
            if np.isnan(hands[k][0, 0]):
                c = _crop_hand(rgb, pose, k, crop_lm, mp, np)
                if c is not None:
                    hands[k] = c
        frames.append(np.concatenate([pose, *hands]))
        i += 1
    cap.release()
    _clock = ts
    if not frames:
        return path, 0, "no frames decoded"
    tmp = out_path + ".tmp.npy"
    np.save(tmp, np.stack(frames).astype(np.float16))
    os.replace(tmp, out_path)
    return path, len(frames), ""


def main():
    index, out_dir, model_dir = sys.argv[1:4]
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    os.makedirs(out_dir, exist_ok=True)
    with open(index, newline="") as fh:
        paths = sorted({r["path"] for r in csv.DictReader(fh)})
    jobs = [(p, os.path.join(out_dir, video_key(p) + ".npy")) for p in paths]
    todo = [j for j in jobs if not os.path.exists(j[1])]
    print(f"{len(jobs)} videos, {len(jobs) - len(todo)} already done, {len(todo)} to go", flush=True)
    t0, done, frames = time.time(), 0, 0
    with Pool(workers, initializer=_init, initargs=(model_dir,), maxtasksperchild=500) as pool:
        for path, n, err in pool.imap_unordered(extract, todo, chunksize=2):
            done += 1
            frames += n
            if err:
                print(f"FAILED {path}: {err}", flush=True)
            if done % 200 == 0 or done == len(todo):
                dt = time.time() - t0
                print(f"{done}/{len(todo)} videos, {frames / dt:.0f} frames/s, "
                      f"{(len(todo) - done) * dt / done / 60:.0f} min left", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
