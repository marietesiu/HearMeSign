"""Make I3D input clips: crop to the signer, trim to the sign, mirror left-handers.

Uses the keypoints from extract_keypoints.py. Writes 256x256 mp4s, one per video.
Resumable: existing outputs are skipped.
Usage: python -sE prep_i3d.py INDEX_CSV KP_DIR OUT_DIR [WORKERS]
"""
import csv
import os
import subprocess
import sys
from multiprocessing import Pool

import numpy as np

from extract_keypoints import video_key
from kp_data import S_FACE, S_LH, S_POSE, S_RH, select

SIZE = 256


def plan(kp):
    """Crop box (x, y, side) in relative coords, frame range, and mirror flag."""
    x = select(kp.astype(np.float32))
    hands = np.isfinite(x[:, S_LH.start:S_RH.stop, 0]).any(1)
    lh = np.isfinite(x[:, S_LH, 0]).any(1).sum()
    rh = np.isfinite(x[:, S_RH, 0]).any(1).sum()
    if hands.any():
        i, j = np.argmax(hands), len(hands) - np.argmax(hands[::-1])
        i, j = max(0, i - 3), min(len(x), j + 3)
    else:
        i, j = 0, len(x)
    pts = x[i:j][:, list(range(S_POSE.start, S_POSE.stop)) + list(range(S_FACE.start, S_RH.stop)), :2]
    pts = pts.reshape(-1, 2)
    pts = pts[np.isfinite(pts).all(1)]
    pts = pts[(pts > -0.2).all(1) & (pts < 1.2).all(1)]
    if len(pts) < 10:
        return None, (i, j), lh > rh
    lo, hi = np.percentile(pts, 1, 0), np.percentile(pts, 99, 0)
    return (lo, hi), (i, j), lh > rh


def make(job):
    path, kp_path, out_path = job
    if not os.path.exists(kp_path):
        return path, "no keypoints"
    kp = np.load(kp_path)
    box, (i, j), flip = plan(kp)
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height", "-of", "csv=p=0", path], capture_output=True, text=True)
    try:
        W, H = (int(v) for v in probe.stdout.strip().split(",")[:2])
    except ValueError:
        return path, "ffprobe failed"
    if box is None:
        side = min(W, H)
        cx, cy = W / 2, H / 2
    else:
        (x0, y0), (x1, y1) = box
        cx, cy = (x0 + x1) / 2 * W, (y0 + y1) / 2 * H
        side = max((x1 - x0) * W, (y1 - y0) * H) * 1.15
    side = int(min(max(side, 64), min(W, H)))
    # Slide the box back inside the frame; only pad on an axis the box is wider than.
    left = int(np.clip(cx - side / 2, 0, W - side) if side <= W else (W - side) / 2)
    top = int(np.clip(cy - side / 2, 0, H - side) if side <= H else (H - side) / 2)
    # Pad so the square crop can extend past the frame edge.
    vf = (f"trim=start_frame={i}:end_frame={j},setpts=PTS-STARTPTS,"
          f"pad={W + 2 * side}:{H + 2 * side}:{side}:{side},"
          f"crop={side}:{side}:{left + side}:{top + side},scale={SIZE}:{SIZE}")
    if flip:
        vf += ",hflip"
    tmp = out_path + ".tmp.mp4"
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-vf", vf, "-an",
                        "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", tmp],
                       capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(tmp) or os.path.getsize(tmp) == 0:
        return path, (r.stderr.strip().splitlines() or ["ffmpeg failed"])[-1][:200]
    os.replace(tmp, out_path)
    return path, ""


def main():
    index, kp_dir, out_dir = sys.argv[1:4]
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    os.makedirs(out_dir, exist_ok=True)
    with open(index, newline="") as fh:
        paths = sorted({r["path"] for r in csv.DictReader(fh)})
    jobs = [(p, os.path.join(kp_dir, video_key(p) + ".npy"), os.path.join(out_dir, video_key(p) + ".mp4"))
            for p in paths]
    todo = [j for j in jobs if not os.path.exists(j[2])]
    print(f"{len(jobs)} videos, {len(todo)} to go", flush=True)
    done = 0
    with Pool(workers) as pool:
        for path, err in pool.imap_unordered(make, todo, chunksize=8):
            done += 1
            if err:
                print(f"FAILED {path}: {err}", flush=True)
            if done % 500 == 0 or done == len(todo):
                print(f"{done}/{len(todo)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
