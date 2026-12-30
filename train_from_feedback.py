#!/usr/bin/env python3
"""train_from_feedback.py — fine-tune the keypoint models on the app's recordings.

The app stores every confirmed, corrected or recorded sign (feedback_store.py). This
fine-tunes a keypoint model on them, mixed with a replay sample of the original training
data (config.ASL_DATA_DIR) so it learns the users' signing without forgetting everyone
else's. The result is scored on the original validation split and only saved if it is at
most --tolerance worse there than the current model. The I3D model is left alone: it is
too big to tune on a few clips, and the ensemble still gains from the better keypoint half.

Two keypoint models can be tuned:
  kp  Holistic keypoints (models/kp.pt -> kp_finetuned.pt), replay from ASL_DATA_DIR/kp
  mp  MediaPipe pose + hands, no face (models/mp.pt -> mp_finetuned.pt; only when
      install_mp_model.py has installed it), replay from ASL_DATA_DIR/kp_gpu. Uses the
      recordings stored while it was installed (training_data/feedback/<id>.mp.npy).
The keypoint layout is fixed when kp_data is imported, so each model is tuned in its own
process; the default (--model auto) runs kp, then mp if installed.

Usage:
  python train_from_feedback.py              fine-tune (kp, then mp if installed)
  python train_from_feedback.py --model mp   fine-tune one model only
  python train_from_feedback.py --status     show what is stored
  python train_from_feedback.py --reset      delete the fine-tuned models (back to the originals)
Prints "PROGRESS <pct> <message>" lines; the web server shows them in the Dev Panel.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

import numpy as np

MIN_RECORDINGS = 5
HERE = os.path.dirname(os.path.abspath(__file__))


def progress(pct, msg):
    print(f"PROGRESS {int(pct)} {msg}", flush=True)


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["auto", "kp", "mp"], default="auto")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--replay", type=int, default=25, help="original training videos per word mixed in")
    ap.add_argument("--share", type=float, default=0.3, help="fraction of each batch drawn from the recordings")
    ap.add_argument("--tolerance", type=float, default=0.01, help="allowed drop in validation accuracy")
    ap.add_argument("--data", default=None, help="original data folder (default: config.ASL_DATA_DIR)")
    ap.add_argument("--no-replay", action="store_true", help="train on the recordings only (no forgetting check)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)  # run by --model auto
    return ap.parse_args()


ARGS = parse()
if ARGS.model == "mp":
    os.environ["KP_LAYOUT"] = "gpu"  # before anything imports kp_data

import asl_model  # noqa: E402  (puts asl_ai/ on sys.path)
import config  # noqa: E402
import feedback_store  # noqa: E402


def mp_installed():
    return os.path.exists(asl_model.MP_PATH) and os.path.exists(asl_model.MP_CONFIG)


# Per model: (original keypoint folder, base weights, fine-tuned weights, feedback file of a row)
SPEC = {
    "kp": ("kp", asl_model.KP_BASE, asl_model.KP_TUNED, feedback_store.path),
    "mp": ("kp_gpu", asl_model.MP_PATH, asl_model.MP_TUNED, feedback_store.mp_path),
}


def load_index(data_dir, kp_sub, split, per_class, rng, select):
    """Up to per_class random videos per word from the original split (None = all)."""
    from extract_keypoints import video_key
    from vocab import CLASSES
    cls = {c: i for i, c in enumerate(CLASSES)}
    by_class = {}
    with open(os.path.join(data_dir, "index.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            f = os.path.join(data_dir, kp_sub, video_key(r["path"]) + ".npy")
            if r["split"] == split and os.path.exists(f):
                by_class.setdefault(cls[r["word"]], []).append(f)
    seqs, labels = [], []
    for c, files in sorted(by_class.items()):
        if per_class is not None and len(files) > per_class:
            files = [files[i] for i in rng.choice(len(files), per_class, replace=False)]
        for f in files:
            seqs.append(select(np.load(f).astype(np.float32)))
            labels.append(c)
    return seqs, np.array(labels, dtype=np.int64)


def load_feedback(file_of, select):
    lab = {w: i for i, w in enumerate(asl_model.LABELS)}
    rows = [r for r in feedback_store.rows() if r["word"] in lab and os.path.exists(file_of(r))]
    seqs = [select(np.load(file_of(r)).astype(np.float32)) for r in rows]
    return seqs, np.array([lab[r["word"]] for r in rows], dtype=np.int64)


def accuracy(model, seqs, labels, device, torch, Seqs):
    if not len(labels):
        return float("nan")
    model.eval()
    dl = torch.utils.data.DataLoader(Seqs(seqs, labels, train=False), 128)
    right = 0
    with torch.no_grad():
        for x, m, y in dl:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                out = model(x.to(device), m.to(device))
            right += int((out.float().argmax(-1).cpu() == y).sum())
    return right / len(labels)


def status():
    rows = feedback_store.rows()
    n_mp = sum(os.path.exists(feedback_store.mp_path(r)) for r in rows)
    print(f"{len(rows)} recordings ({n_mp} with MediaPipe keypoints), "
          f"{feedback_store.pending()} not used for training yet")
    for w, n in feedback_store.counts().items():
        print(f"  {w:<14} {n}")
    print("keypoint model:", "kp_finetuned.pt" if os.path.exists(asl_model.KP_TUNED) else "kp.pt (original)")
    if mp_installed():
        print("MediaPipe model:", "mp_finetuned.pt" if os.path.exists(asl_model.MP_TUNED) else "mp.pt (original)")
    else:
        print("MediaPipe model: not installed")


def run_all(n_rows):
    """--model auto: tune kp, then mp, each in a child process; progress 0-50 / 50-100."""
    models = ["kp"] + (["mp"] if mp_installed() else [])
    passthrough = [a for a in sys.argv[1:] if not a.startswith("--model")]
    saved, last = [], ""
    for k, name in enumerate(models):
        lo, span = 100 * k / len(models), 100 / len(models)
        label = "Keypoint model" if name == "kp" else "MediaPipe model"
        proc = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--model", name, "--child",
                                 *passthrough], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, cwd=HERE)
        for line in proc.stdout:
            line = line.rstrip()
            if line.startswith("PROGRESS "):
                _, pct, msg = line.split(" ", 2)
                last = f"{label}: {msg}"
                progress(lo + span * int(pct) / 100 if int(pct) < 100 else lo + span, last)
            else:
                print(line, flush=True)
        if proc.wait() == 0:
            saved.append(name)
    if not saved:
        progress(100, "Nothing saved: " + last)
        return 1
    feedback_store.set_trained(n_rows)
    names = " and ".join("keypoint" if n == "kp" else "MediaPipe" for n in saved)
    progress(100, f"Saved the fine-tuned {names} model{'s' if len(saved) > 1 else ''}. " + last)
    return 0


def tune(name, args, n_rows):
    import torch
    from kp_data import LAYOUT, N_FEATURES, select
    from train_kp import Seqs, SignNet
    from vocab import CLASSES

    assert LAYOUT == ("gpu" if name == "mp" else "holistic"), LAYOUT
    kp_sub, base, tuned, file_of = SPEC[name]
    dim = 192
    if name == "mp":
        if not mp_installed():
            progress(100, "not installed (run install_mp_model.py).")
            return 1
        with open(asl_model.MP_CONFIG) as fh:
            dim = json.load(fh).get("dim", 192)

    fb_x, fb_y = load_feedback(file_of, select)
    if len(fb_y) < MIN_RECORDINGS:
        progress(100, f"Need at least {MIN_RECORDINGS} recordings, have {len(fb_y)}"
                      + (" with MediaPipe keypoints." if name == "mp" else "."))
        return 1
    data = os.path.expanduser(args.data or config.ASL_DATA_DIR)
    if not os.path.exists(os.path.join(data, "index.csv")) and not args.no_replay:
        progress(100, f"Original training data not found in {data} (set ASL_DATA_DIR in "
                      f"config.py, or run with --no-replay).")
        return 1

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(int(time.time()))
    progress(2, f"{len(fb_y)} recordings of {len(set(fb_y.tolist()))} words; loading replay data…")
    if args.no_replay:
        rep_x, rep_y, val_x, val_y = [], np.zeros(0, np.int64), [], np.zeros(0, np.int64)
    else:
        rep_x, rep_y = load_index(data, kp_sub, "train", args.replay, rng, select)
        val_x, val_y = load_index(data, kp_sub, "val", None, rng, select)

    start = tuned if os.path.exists(tuned) else base
    model = SignNet(N_FEATURES, len(CLASSES), d=dim).to(device)
    model.load_state_dict(torch.load(start, map_location=device))
    base_val = accuracy(model, val_x, val_y, device, torch, Seqs)
    base_fb = accuracy(model, fb_x, fb_y, device, torch, Seqs)
    progress(8, f"Current model ({os.path.basename(start)}): validation {base_val:.1%}, "
                f"your recordings {base_fb:.1%}")

    xs, ys = fb_x + rep_x, np.concatenate([fb_y, rep_y])
    if len(rep_y):
        w = np.concatenate([np.full(len(fb_y), args.share / len(fb_y)),
                            np.full(len(rep_y), (1 - args.share) / len(rep_y))])
    else:
        w = np.ones(len(fb_y))
    per_epoch = max(len(rep_y), 20 * len(fb_y), 256)
    sampler = torch.utils.data.WeightedRandomSampler(w, per_epoch, replacement=True)
    dl = torch.utils.data.DataLoader(Seqs(xs, ys, train=True, noise=True), 64, sampler=sampler, drop_last=True,
                                     num_workers=args.workers, persistent_workers=args.workers > 0)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * len(dl))

    best, best_key = None, None
    for ep in range(args.epochs):
        model.train()
        tot, n = 0.0, 0
        for x, m, y in dl:
            x, m, y = x.to(device), m.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = torch.nn.functional.cross_entropy(model(x, m), y, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(), sched.step()
            tot, n = tot + loss.item() * len(y), n + len(y)
        val = accuracy(model, val_x, val_y, device, torch, Seqs)
        fb = accuracy(model, fb_x, fb_y, device, torch, Seqs)
        ok = args.no_replay or val >= base_val - args.tolerance
        key = (fb, 0.0 if args.no_replay else val)
        if ok and (best_key is None or key > best_key):
            best_key = key
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        progress(10 + 85 * (ep + 1) / args.epochs,
                 f"Epoch {ep + 1}/{args.epochs}: loss {tot / max(n, 1):.3f}, validation {val:.1%}, "
                 f"your recordings {fb:.1%}" + ("" if ok else " (forgets too much, not kept)"))

    if best is None:
        progress(100, f"Not saved: every epoch lost more than {args.tolerance:.0%} validation accuracy. "
                      f"The current model stays.")
        return 1
    tmp = tuned + ".tmp"
    torch.save(best, tmp)
    os.replace(tmp, tuned)
    if not args.child:
        feedback_store.set_trained(n_rows)
    fb, val = best_key
    progress(100, f"Saved {os.path.basename(tuned)}: your recordings {base_fb:.0%} → {fb:.0%}"
                  + ("" if args.no_replay else f", validation {base_val:.1%} → {val:.1%}"))
    return 0


def main():
    args = ARGS
    if args.status:
        return status()
    if args.reset:
        for f in (asl_model.KP_TUNED, asl_model.MP_TUNED):
            if os.path.exists(f):
                os.remove(f)
        feedback_store.set_trained(0)
        print("removed kp_finetuned.pt / mp_finetuned.pt; the original models are used again")
        return 0
    n_rows = len(feedback_store.rows())
    if args.model == "auto":
        return run_all(n_rows)
    return tune(args.model, args, n_rows)


if __name__ == "__main__":
    sys.exit(main())
