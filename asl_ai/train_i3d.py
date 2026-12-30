"""Fine-tune Kinetics-pretrained I3D on the prepared 256x256 clips.

Usage: python -sE train_i3d.py INDEX_CSV CLIP_DIR OUT_DIR [--epochs N] [--train-splits train,val]
                                [--masks MASK_DIR]
--masks (from make_masks.py): during training, randomly replace the background with noise,
colours or gradients and recolour the clothes, so the model learns to ignore both. Done on
the GPU at training time (see bg_clothes_augment); val/test videos are never changed.
Checkpoints every epoch to OUT_DIR/last.pt and resumes from it when restarted.
"""
import argparse
import csv
import json
import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from extract_keypoints import video_key
from pytorch_i3d import InceptionI3d
from train_kp import report
from vocab import CLASS_NAME, CLASSES

N_FRAMES, CROP = 64, 224


def load_rows(index, clip_dir, splits):
    cls = {c: i for i, c in enumerate(CLASSES)}
    paths, labels = [], []
    with open(index, newline="") as fh:
        for r in csv.DictReader(fh):
            p = os.path.join(clip_dir, video_key(r["path"]) + ".mp4")
            if r["split"] in splits and os.path.exists(p):
                paths.append(p)
                labels.append(cls[r["word"]])
    return paths, np.array(labels)


def read_frames(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f[:, :, ::-1])
    cap.release()
    return np.stack(frames) if frames else np.zeros((1, 256, 256, 3), np.uint8)


MASK_OUT = CROP // 2  # masks go to the GPU at 112x112 and are upsampled there


def read_mask(mask_dir, clip_path):
    """[T, 64, 64] uint8 classes from make_masks.py, or None if there is no mask."""
    f = os.path.join(mask_dir, os.path.basename(clip_path)[:-4] + ".npz")
    if not os.path.exists(f):
        return None
    try:
        return np.load(f)["m"]
    except Exception:
        return None


class Clips(torch.utils.data.Dataset):
    def __init__(self, paths, labels, train, mask_dir=None):
        self.paths, self.labels, self.train = paths, labels, train
        self.mask_dir = mask_dir if train else None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        v = read_frames(self.paths[i])
        T, H, W = v.shape[:3]
        if self.train:
            rng = np.random.default_rng()
            span = T * rng.uniform(0.85, 1.0)
            start = rng.uniform(0, T - span)
            t = np.linspace(start, start + span - 1, N_FRAMES) + rng.uniform(-0.5, 0.5, N_FRAMES)
            s = int(min(H, W) * rng.uniform(0.8, 1.0))
            y, x = rng.integers(0, H - s + 1), rng.integers(0, W - s + 1)
        else:
            t = np.linspace(0, T - 1, N_FRAMES)
            s = int(min(H, W) * 0.9)
            y, x = (H - s) // 2, (W - s) // 2
        ti = np.clip(np.round(t), 0, T - 1).astype(int)
        mask = None
        if self.mask_dir:
            # Same frames and crop as the video (masks are 128x128 for the 256x256 clips).
            m = read_mask(self.mask_dir, self.paths[i])
            if m is None:
                mask = np.full((N_FRAMES, MASK_OUT, MASK_OUT), 255, np.uint8)  # 255 = no mask
            else:
                k = m.shape[1] / H
                mi = np.clip(np.round(ti * (len(m) - 1) / max(T - 1, 1)), 0, len(m) - 1).astype(int)
                y0, x0, s0 = int(y * k), int(x * k), max(1, int(round(s * k)))
                mc = m[mi, y0:y0 + s0, x0:x0 + s0]
                mask = np.stack([cv2.resize(f, (MASK_OUT, MASK_OUT), interpolation=cv2.INTER_NEAREST)
                                 for f in mc])
        v = v[ti, y:y + s, x:x + s]
        v = torch.from_numpy(np.ascontiguousarray(v)).permute(3, 0, 1, 2).float()  # C T H W
        v = F.interpolate(v, size=(CROP, CROP), mode="bilinear", align_corners=False)
        if self.train:
            v = v * rng.uniform(0.8, 1.2) + rng.uniform(-20, 20)  # contrast/brightness
        v = (v.clamp(0, 255) / 127.5) - 1.0
        if self.mask_dir:
            return v, int(self.labels[i]), torch.from_numpy(mask)
        return v, int(self.labels[i])


# YIQ: Y = brightness, I/Q = colour; rotating (I, Q) changes the hue.
_YIQ = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]])


def _soft(mask, size, grow=0):
    """[T, h, w] bool -> [1, T, size, size] float with soft edges, grown by `grow` low-res px."""
    m = mask.float()[None]
    if grow:
        m = F.max_pool2d(m, 2 * grow + 1, 1, grow)
    m = F.avg_pool2d(m, 3, 1, 1)  # feather
    return F.interpolate(m, size=(size, size), mode="bilinear", align_corners=False).clamp(0, 1)


def _background(C, T, H, W, g, device):
    """A random background in [-1, 1]: solid, gradient or smooth noise, sometimes flickering."""
    kind = torch.randint(0, 4, (1,), generator=g).item()
    r = lambda *shape: torch.rand(*shape, generator=g).to(device)  # noqa: E731
    if kind == 0:  # solid colour
        bg = (r(C, 1, 1, 1) * 2 - 1).expand(C, T, H, W)
    elif kind == 1:  # linear gradient between two colours, random direction
        a, b = r(C, 1, 1, 1) * 2 - 1, r(C, 1, 1, 1) * 2 - 1
        ang = r(1).item() * 6.2832
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device=device),
                                torch.linspace(-1, 1, W, device=device), indexing="ij")
        w = ((xx * np.cos(ang) + yy * np.sin(ang)) / 2.83 + 0.5).clamp(0, 1)
        bg = (a + (b - a) * w).expand(C, T, H, W)
    else:  # smooth coloured noise (kind 3: changes over time)
        n = int(torch.randint(2, 17, (1,), generator=g).item())
        tt = max(2, T // 8) if kind == 3 else 1
        low = r(1, C, tt, n, n) * 2 - 1
        bg = F.interpolate(low, size=(T, H, W), mode="trilinear", align_corners=False)[0]
        if kind == 2:
            bg = bg.expand(C, T, H, W)
    grain = (torch.randn(1, T, H, W, generator=g) * 0.08 * r(1).item()).to(device)
    return (bg + grain).clamp(-1, 1)


def bg_clothes_augment(x, masks, p_bg=0.6, p_clothes=0.5, g=None):
    """Randomly replace backgrounds and recolour clothes in a batch, on x's device.

    x: [B, 3, T, H, W] in [-1, 1]. masks: [B, T, h, w] uint8 classes from make_masks.py
    (0 background, 1 hair, 2 body skin, 3 face skin, 4 clothes, 5 others; 255 = none).
    Hands, face and hair stay as they are: skin is grown a little (fast, blurred hands are
    often under-segmented) and protected from the clothes recolouring."""
    g = g or torch.Generator().manual_seed(int(torch.randint(0, 2**31, (1,)).item()))
    B, C, T, H, W = x.shape
    yiq = _YIQ.to(x.device)
    out = x.clone()
    for b in range(B):
        m = masks[b].to(x.device)
        if (m == 255).all():
            continue
        u = torch.rand(2, generator=g)
        skin = _soft((m == 2) | (m == 3), H, grow=2)  # [1, T, H, W]
        if u[0] < p_clothes and (m == 4).any():
            c = _soft(m == 4, H) * (1 - skin)
            v = out[b].permute(1, 2, 3, 0) @ yiq.T  # [T, H, W, 3] in YIQ
            ang = float(torch.rand(1, generator=g)) * 6.2832
            sat = 0.4 + 1.4 * float(torch.rand(1, generator=g))
            rot = torch.tensor([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]],
                               dtype=v.dtype, device=x.device) * sat
            v2 = v.clone()
            v2[..., 1:] = v[..., 1:] @ rot.T
            v2[..., 0] = v[..., 0] * (0.7 + 0.6 * float(torch.rand(1, generator=g)))
            rgb = (v2 @ torch.linalg.inv(yiq).T).permute(3, 0, 1, 2).clamp(-1, 1)
            out[b] = out[b] * (1 - c) + rgb * c
        if u[1] < p_bg:
            person = torch.maximum(_soft(m != 0, H), skin)
            out[b] = out[b] * person + _background(C, T, H, W, g, x.device) * (1 - person)
    return out


def make_model():
    m = InceptionI3d(400, in_channels=3)
    m.load_state_dict(torch.load(os.path.join(os.path.dirname(__file__), "models/rgb_imagenet.pt")))
    m.replace_logits(len(CLASSES))
    return m


@torch.no_grad()
def predict(model, ds, device, bs=8):
    model.eval()
    out = []
    for x, _ in torch.utils.data.DataLoader(ds, bs, num_workers=6):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(x.to(device)).float().mean(2).softmax(-1).cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("index"), ap.add_argument("clip_dir"), ap.add_argument("out")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--train-splits", default="train")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--masks", default=None, help="mask dir from make_masks.py: background/clothes augmentation")
    ap.add_argument("--p-bg", type=float, default=0.6)
    ap.add_argument("--p-clothes", type=float, default=0.5)
    ap.add_argument("--no-val", action="store_true", help="skip per-epoch validation; only evaluate at the end")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = "cuda"

    tr_p, tr_y = load_rows(args.index, args.clip_dir, set(args.train_splits.split(",")))
    va_p, va_y = load_rows(args.index, args.clip_dir, {"val"})
    print(f"train {len(tr_y)}, val {len(va_y)}", flush=True)
    counts = np.bincount(tr_y, minlength=len(CLASSES))
    sampler = torch.utils.data.WeightedRandomSampler(1.0 / counts[tr_y], len(tr_y), replacement=True)
    if args.masks:
        have = sum(os.path.exists(os.path.join(args.masks, os.path.basename(p)[:-4] + ".npz")) for p in tr_p)
        print(f"background/clothes augmentation: masks for {have}/{len(tr_p)} training clips "
              f"(p_bg {args.p_bg}, p_clothes {args.p_clothes})", flush=True)
    dl = torch.utils.data.DataLoader(Clips(tr_p, tr_y, True, args.masks), args.bs, sampler=sampler, num_workers=8,
                                     drop_last=True, persistent_workers=True, pin_memory=True)
    val_ds = Clips(va_p, va_y, False)

    model = make_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (len(dl) // args.accum)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.1)
    start, best = 0, -1.0
    last = os.path.join(args.out, "last.pt")
    if os.path.exists(last):
        ck = torch.load(last, map_location=device)
        model.load_state_dict(ck["model"]), opt.load_state_dict(ck["opt"]), sched.load_state_dict(ck["sched"])
        start, best = ck["epoch"] + 1, ck["best"]
        print(f"resumed at epoch {start}, best {best:.3f}", flush=True)

    for ep in range(start, args.epochs):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        opt.zero_grad(set_to_none=True)
        for it, batch in enumerate(dl):
            x, y = batch[0].to(device, non_blocking=True), batch[1].to(device)
            if args.masks:
                x = bg_clothes_augment(x, batch[2], args.p_bg, args.p_clothes)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(x).float().mean(2), y, label_smoothing=0.1)
            (loss / args.accum).backward()
            if (it + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(), sched.step()
                opt.zero_grad(set_to_none=True)
            tot, n = tot + loss.item() * len(y), n + len(y)
        if not args.no_val:
            acc, per = report(predict(model, val_ds, device), va_y)
            if acc > best:
                best = acc
                torch.save(model.state_dict(), os.path.join(args.out, "best.pt"))
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": ep, "best": best}, last)
        if args.no_val:
            print(f"epoch {ep + 1}/{args.epochs} loss {tot / n:.3f} ({time.time() - t0:.0f}s)", flush=True)
        else:
            print(f"epoch {ep + 1}/{args.epochs} loss {tot / n:.3f} val acc {acc:.3f} "
                  f"worst word {min(per.values()):.2f} best {best:.3f} ({time.time() - t0:.0f}s)", flush=True)

    torch.save(model.state_dict(), os.path.join(args.out, "final.pt"))
    for split in ("val", "test", "test_ms"):
        p, y = load_rows(args.index, args.clip_dir, {split})
        if not len(y):
            continue
        probs = predict(model, Clips(p, y, False), device)
        np.save(os.path.join(args.out, f"probs_{split}.npy"), probs)
        np.save(os.path.join(args.out, f"labels_{split}.npy"), y)
        acc, per = report(probs, y)
        below = sorted((v, k) for k, v in per.items() if v < 0.7)
        print(f"FINAL {split}: overall {acc:.3f}, words below 70%: {len(below)}", flush=True)
        print("   " + ", ".join(f"{CLASS_NAME[k]} {v:.0%}" for v, k in below), flush=True)
        with open(os.path.join(args.out, f"report_{split}.json"), "w") as fh:
            json.dump({"overall": acc, "per_word": per}, fh, indent=1)


if __name__ == "__main__":
    main()
