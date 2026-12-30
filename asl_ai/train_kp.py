"""Train the keypoint sign classifier and report per-word accuracy.

Usage: python -sE train_kp.py INDEX_CSV KP_DIR OUT_DIR [--epochs N] [--train-splits train,val]
Set KP_LAYOUT=gpu for the no-face keypoints from extract_gpu.py (see kp_data.py).
Checkpoints every epoch to OUT_DIR/last.pt and resumes from it when restarted.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from kp_data import LAYOUT, MAX_LEN, N_FEATURES, augment, canonical, features, landmark_noise, load_split, trim
from vocab import CLASS_NAME, CLASSES


class Seqs(torch.utils.data.Dataset):
    def __init__(self, seqs, labels, train, noise=False):
        """noise=True (HearMeSign feedback training) adds kp_data.landmark_noise on top of the
        usual augmentation, so a few recordings from one webcam don't teach its quirks."""
        self.seqs = [trim(canonical(s)) for s in seqs]
        self.labels, self.train, self.noise = labels, train, noise

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, i):
        x = self.seqs[i]
        if self.train:
            rng = np.random.default_rng()
            x = augment(x, rng)
            if self.noise:
                x = landmark_noise(x, rng)
        f = features(x)
        out = np.zeros((MAX_LEN, f.shape[1]), np.float32)
        out[:len(f)] = f
        mask = np.zeros(MAX_LEN, bool)
        mask[:len(f)] = True
        return torch.from_numpy(out), torch.from_numpy(mask), int(self.labels[i])


class ConvBlock(nn.Module):
    def __init__(self, d, k=15, drop=0.2):
        super().__init__()
        self.norm = nn.BatchNorm1d(d)
        self.expand = nn.Linear(d, 2 * d)
        self.dw = nn.Conv1d(2 * d, 2 * d, k, padding=k // 2, groups=2 * d)
        self.bn = nn.BatchNorm1d(2 * d)
        self.proj = nn.Linear(2 * d, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x, mask):
        h = self.norm(x.transpose(1, 2)).transpose(1, 2)
        h = F.silu(self.expand(h)) * mask[..., None]
        h = self.bn(self.dw(h.transpose(1, 2))).transpose(1, 2)
        return x + self.drop(self.proj(F.silu(h)))


class AttnBlock(nn.Module):
    def __init__(self, d, heads=4, drop=0.2):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Dropout(drop), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x, mask):
        h = self.n1(x)
        h, _ = self.attn(h, h, h, key_padding_mask=~mask, need_weights=False)
        x = x + self.drop(h)
        return x + self.drop(self.ff(self.n2(x)))


class SignNet(nn.Module):
    def __init__(self, n_in, n_cls, d=192, depth=3, drop=0.2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(n_in, d), nn.LayerNorm(d), nn.SiLU())
        self.pos = nn.Parameter(torch.zeros(1, MAX_LEN, d))
        blocks = []
        for _ in range(depth):
            blocks += [ConvBlock(d, drop=drop), ConvBlock(d, drop=drop), AttnBlock(d, drop=drop)]
        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Dropout(0.4), nn.Linear(2 * d, n_cls))

    def forward(self, x, mask):
        x = self.inp(x) + self.pos[:, :x.shape[1]]
        for b in self.blocks:
            x = b(x, mask) * mask[..., None]
        m = mask[..., None].float()
        mean = x.sum(1) / m.sum(1).clamp(min=1)
        mx = x.masked_fill(~mask[..., None], -1e4).max(1).values
        return self.head(torch.cat([mean, mx], -1))


@torch.no_grad()
def predict(model, ds, device, bs=256):
    model.eval()
    dl = torch.utils.data.DataLoader(ds, bs, num_workers=4)
    out = []
    for x, m, _ in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(x.to(device), m.to(device)).float().softmax(-1).cpu())
    return torch.cat(out).numpy()


def report(probs, labels):
    pred = probs.argmax(1)
    per = {CLASSES[c]: float((pred[labels == c] == c).mean()) for c in range(len(CLASSES)) if (labels == c).any()}
    return float((pred == labels).mean()), per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("index"), ap.add_argument("kp_dir"), ap.add_argument("out")
    ap.add_argument("--epochs", type=int, default=160)
    ap.add_argument("--train-splits", default="train")
    ap.add_argument("--select-split", default="val")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dim", type=int, default=192)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as fh:
        json.dump({"layout": LAYOUT, "n_features": N_FEATURES, "dim": args.dim,
                   "max_len": MAX_LEN, "classes": CLASSES, "kp_dir": args.kp_dir}, fh, indent=1)
    torch.manual_seed(args.seed)
    device = "cuda"

    tr = load_split(args.index, args.kp_dir, set(args.train_splits.split(",")))
    sel = load_split(args.index, args.kp_dir, {args.select_split})
    print(f"train {len(tr[1])}, select ({args.select_split}) {len(sel[1])}", flush=True)
    train_ds = Seqs(tr[0], tr[1], train=True)
    sel_ds = Seqs(sel[0], sel[1], train=False)
    # Balance classes: each word is drawn equally often.
    counts = np.bincount(tr[1], minlength=len(CLASSES))
    weights = 1.0 / counts[tr[1]]
    sampler = torch.utils.data.WeightedRandomSampler(weights, len(tr[1]), replacement=True)
    dl = torch.utils.data.DataLoader(train_ds, args.bs, sampler=sampler, num_workers=8,
                                     drop_last=True, persistent_workers=True)

    model = SignNet(N_FEATURES, len(CLASSES), d=args.dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps = args.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.1)
    start, best = 0, -1.0
    last = os.path.join(args.out, "last.pt")
    if os.path.exists(last):
        ck = torch.load(last, map_location=device)
        model.load_state_dict(ck["model"]), opt.load_state_dict(ck["opt"]), sched.load_state_dict(ck["sched"])
        start, best = ck["epoch"] + 1, ck["best"]
        print(f"resumed at epoch {start}, best {best:.3f}", flush=True)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters", flush=True)

    for ep in range(start, args.epochs):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, m, y in dl:
            x, m, y = x.to(device), m.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(x, m), y, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(), sched.step()
            tot, n = tot + loss.item() * len(y), n + len(y)
        acc, per = report(predict(model, sel_ds, device), sel[1])
        worst = min(per.values())
        if acc > best:
            best = acc
            torch.save(model.state_dict(), os.path.join(args.out, "best.pt"))
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": ep, "best": best}, last)
        print(f"epoch {ep + 1}/{args.epochs} loss {tot / n:.3f} {args.select_split} acc {acc:.3f} "
              f"worst word {worst:.2f} best {best:.3f} ({time.time() - t0:.0f}s)", flush=True)

    torch.save(model.state_dict(), os.path.join(args.out, "final.pt"))
    for split in ("val", "test", "test_ms"):
        data = load_split(args.index, args.kp_dir, {split})
        if not len(data[1]):
            continue
        ds = Seqs(data[0], data[1], train=False)
        probs = predict(model, ds, device)
        np.save(os.path.join(args.out, f"probs_{split}.npy"), probs)
        np.save(os.path.join(args.out, f"labels_{split}.npy"), data[1])
        acc, per = report(probs, data[1])
        below = sorted((v, k) for k, v in per.items() if v < 0.7)
        print(f"FINAL {split}: overall {acc:.3f}, words below 70%: {len(below)}", flush=True)
        print("   " + ", ".join(f"{CLASS_NAME[k]} {v:.0%}" for v, k in below), flush=True)
        with open(os.path.join(args.out, f"report_{split}.json"), "w") as fh:
            json.dump({"overall": acc, "per_word": per}, fh, indent=1)


if __name__ == "__main__":
    main()
