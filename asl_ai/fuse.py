"""Combine the I3D video model and the MediaPipe keypoint model with a confidence rule.

Default: 60% I3D + 40% MediaPipe (probability average).
Override: when I3D is unsure (its top probability < T) and MediaPipe's top probability is
at least RATIO (1.3) times I3D's, MediaPipe's answer is used on its own.
  e.g. I3D "Water" 30%, MediaPipe "Glass" 50%: 0.50 >= 1.3 * 0.30 -> "Glass".
T is picked on the val split (best accuracy; on ties the largest T, so the rule stays on
wherever it doesn't cost accuracy) and then reported on the
test splits.
Backup: MediaPipe only runs when I3D is less than GATE sure (I3D alone otherwise); GATE is
the lowest value that keeps val accuracy equal to always running both. Writes OUT_DIR/fuse.json and OUT_DIR/report_SPLIT.json.
Usage: python -sE fuse.py I3D_RUN MP_RUN OUT_DIR [--ratio 1.3] [--w-i3d 0.6]
"""
import argparse
import json
import os

import numpy as np

from train_kp import report
from vocab import CLASS_NAME


def load(run, split):
    return np.load(f"{run}/probs_{split}.npy"), np.load(f"{run}/labels_{split}.npy")


def fuse(p_i3d, p_mp, t, ratio=1.3, w_i3d=0.6):
    """Return fused probabilities [N, C] and a mask of where MediaPipe took over."""
    c_i, c_m = p_i3d.max(1), p_mp.max(1)
    take_mp = (c_i < t) & (c_m >= ratio * c_i)
    out = w_i3d * p_i3d + (1 - w_i3d) * p_mp
    out[take_mp] = p_mp[take_mp]
    return out, take_mp


def backup(p_i3d, p_mp, gate, t, ratio=1.3, w_i3d=0.6):
    """MediaPipe as a backup: I3D alone when it is at least `gate` sure; otherwise the rule
    above. Returns probabilities and a mask of the videos where MediaPipe had to run."""
    run = p_i3d.max(1) < gate
    out = p_i3d.copy()
    if run.any():
        out[run] = fuse(p_i3d[run], p_mp[run], t, ratio, w_i3d)[0]
    return out, run


def describe(name, probs, labels):
    acc, per = report(probs, labels)
    below = sorted((v, k) for k, v in per.items() if v < 0.7)
    s = f"{name}: overall {acc:.1%}, worst word {min(per.values()):.0%}, words below 70%: {len(below)}"
    if below:
        s += "\n     " + ", ".join(f"{CLASS_NAME[k]} {v:.0%}" for v, k in below)
    return acc, per, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("i3d"), ap.add_argument("mp"), ap.add_argument("out")
    ap.add_argument("--ratio", type=float, default=1.3)
    ap.add_argument("--w-i3d", type=float, default=0.6)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    data = {}
    for split in ("val", "test", "test_ms"):
        if not os.path.exists(f"{a.mp}/probs_{split}.npy"):
            continue
        (pi, yi), (pm, ym) = load(a.i3d, split), load(a.mp, split)
        if not np.array_equal(yi, ym):
            raise SystemExit(f"{split}: the two runs scored different videos")
        data[split] = (pi, pm, yi)

    pi, pm, y = data["val"]
    grid = np.round(np.arange(0, 1.0001, 0.05), 2)
    scores = [(fuse(pi, pm, t, a.ratio, a.w_i3d)[0].argmax(1) == y).mean() for t in grid]
    best = max(scores)
    t = float(max(g for g, s in zip(grid, scores) if s == best))
    print(f"val: I3D-unsure threshold T = {t:.2f} (ratio {a.ratio}, weights {a.w_i3d:.0%} I3D / "
          f"{1 - a.w_i3d:.0%} MediaPipe)")
    print("   val accuracy by T: " + " ".join(f"{g:.2f}:{s:.3f}" for g, s in zip(grid, scores)))
    # Backup gate: the lowest I3D confidence below which MediaPipe must run so that val
    # accuracy stays the same as always running both (fewer MediaPipe runs = less CPU).
    full = (fuse(pi, pm, t, a.ratio, a.w_i3d)[0].argmax(1) == y).mean()
    gates = np.round(np.arange(0, 1.0501, 0.05), 2)
    g_acc = [(backup(pi, pm, g, t, a.ratio, a.w_i3d)[0].argmax(1) == y).mean() for g in gates]
    gate = float(min(g for g, s in zip(gates, g_acc) if s >= full))
    print(f"val: MediaPipe backup runs when I3D is less than {gate:.2f} sure "
          f"(MediaPipe runs on {(pi.max(1) < gate).mean():.0%} of val videos)")
    print("   val accuracy by gate: " + " ".join(f"{g:.2f}:{s:.3f}" for g, s in zip(gates, g_acc)))
    cfg = {"w_i3d": a.w_i3d, "w_mp": 1 - a.w_i3d, "ratio": a.ratio, "i3d_unsure_below": t,
           "mp_backup_below": gate, "i3d_run": a.i3d, "mp_run": a.mp}
    with open(os.path.join(a.out, "fuse.json"), "w") as fh:
        json.dump(cfg, fh, indent=1)

    for split, (pi, pm, y) in data.items():
        probs, took = fuse(pi, pm, t, a.ratio, a.w_i3d)
        print(f"== {split} ({len(y)} videos)")
        print("   " + describe("I3D alone", pi, y)[2])
        print("   " + describe("MediaPipe alone", pm, y)[2])
        print("   " + describe("60/40 average only", fuse(pi, pm, -1, a.ratio, a.w_i3d)[0], y)[2])
        acc, per, s = describe("fused (rule)", probs, y)
        print("   " + s)
        bprobs, ran = backup(pi, pm, gate, t, a.ratio, a.w_i3d)
        bacc, _, bs = describe(f"MediaPipe as backup only (ran on {ran.mean():.0%})", bprobs, y)
        print("   " + bs)
        right_mp = (pm.argmax(1) == y)[took].mean() if took.any() else float("nan")
        right_avg = (fuse(pi, pm, -1, a.ratio, a.w_i3d)[0].argmax(1) == y)[took].mean() if took.any() else float("nan")
        print(f"   MediaPipe took over on {took.sum()} videos ({took.mean():.1%}): right {right_mp:.0%} "
              f"of those vs {right_avg:.0%} for the plain average")
        probs = bprobs  # what the app does
        acc, per = describe("", probs, y)[:2]
        np.save(os.path.join(a.out, f"probs_{split}.npy"), probs)
        np.save(os.path.join(a.out, f"labels_{split}.npy"), y)
        with open(os.path.join(a.out, f"report_{split}.json"), "w") as fh:
            json.dump({"overall": acc, "per_word": per, "mp_takeover": int(took.sum()),
                       "mp_ran": int(ran.sum())}, fh, indent=1)


if __name__ == "__main__":
    main()
