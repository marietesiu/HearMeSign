"""Extract MediaPipe Holistic keypoints for every video in index.csv.

Writes one float16 array per video, shape [frames, 553, 3] (x, y, z), NaN where a
part was not found. Landmark order: pose 33, face 478, left hand 21, right hand 21.
Resumable: videos whose output already exists are skipped.
Usage: python -sE extract_keypoints.py INDEX_CSV OUT_DIR MODEL_TASK [WORKERS]
"""
import csv
import hashlib
import os
import sys
import time
from multiprocessing import Pool

N_POSE, N_FACE, N_HAND = 33, 478, 21
N_POINTS = N_POSE + N_FACE + 2 * N_HAND


def video_key(path):
    return hashlib.sha1(path.encode()).hexdigest()[:16]


def _points(landmarks, n, np):
    if not landmarks:
        return np.full((n, 3), np.nan, np.float32)
    return np.array([(p.x, p.y, p.z) for p in landmarks[:n]], np.float32)


def extract(job):
    path, out_path, model = job
    import cv2
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks.python import BaseOptions, vision

    opts = vision.HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model),
        running_mode=vision.RunningMode.VIDEO)
    frames = []
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    with vision.HolisticLandmarker.create_from_options(opts) as lm:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            r = lm.detect_for_video(image, int(i * 1000 / fps))
            frames.append(np.concatenate([
                _points(r.pose_landmarks, N_POSE, np),
                _points(r.face_landmarks, N_FACE, np),
                _points(r.left_hand_landmarks, N_HAND, np),
                _points(r.right_hand_landmarks, N_HAND, np),
            ]))
            i += 1
    cap.release()
    if not frames:
        return path, 0, "no frames decoded"
    arr = np.stack(frames).astype(np.float16)
    tmp = out_path + ".tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, out_path)
    return path, len(frames), ""


def main():
    index, out_dir, model = sys.argv[1:4]
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    os.makedirs(out_dir, exist_ok=True)
    with open(index, newline="") as fh:
        paths = sorted({r["path"] for r in csv.DictReader(fh)})
    jobs = [(p, os.path.join(out_dir, video_key(p) + ".npy"), model) for p in paths]
    todo = [j for j in jobs if not os.path.exists(j[1])]
    print(f"{len(jobs)} videos, {len(jobs) - len(todo)} already done, {len(todo)} to go", flush=True)
    t0, done, frames = time.time(), 0, 0
    with Pool(workers, maxtasksperchild=50) as pool:
        for path, n, err in pool.imap_unordered(extract, todo, chunksize=4):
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
