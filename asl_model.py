"""asl_model.py — the ASL word recogniser used by the web app (99 words).

Ensemble of the two models trained in ~/Claude/ASL on ASL Citizen + WLASL + MS-ASL,
tested on signers the models never saw:
  keypoints : MediaPipe Holistic landmarks -> conv/attention net   91.5%
  I3D       : signer-cropped RGB video -> Kinetics-pretrained I3D  91.0%
  average   :                                                      94.1%

With models/mp.pt + models/mp.json (the no-face MediaPipe pose+hands model, runs/mp1, put
there by install_mp_model.py) the answer is I3D + MediaPipe combined by the rule in
asl_ai/fuse.py instead: 60% I3D + 40% MediaPipe, except that when I3D is unsure and
MediaPipe is at least 1.3x as confident, MediaPipe's answer is used. The Holistic keypoint
model still runs (it gives the I3D crop and is what feedback fine-tunes) and is shown
alongside.

A recording is decoded once. Holistic gives the keypoints; the keypoints also give
the crop box, the sign's start/end and the signing hand for the I3D input, exactly as
prep_i3d.py did for training. models/kp_finetuned.pt (written by
train_from_feedback.py) is used instead of models/kp.pt when it exists.
"""
import importlib.util
import json
import os
import sys
import tempfile
import threading

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "asl_ai"))

from extract_keypoints import N_FACE, N_HAND, N_POSE, _points  # noqa: E402
from kp_data import LHAND, MAX_LEN, N_FEATURES, RHAND, canonical, features, select, trim  # noqa: E402
from prep_i3d import SIZE, plan  # noqa: E402
from train_i3d import CROP, MASK_OUT, N_FRAMES, bg_clothes_augment  # noqa: E402
from vocab import CLASSES  # noqa: E402
from fuse import fuse  # noqa: E402

MODEL_DIR = os.path.join(HERE, "models")
KP_BASE = os.path.join(MODEL_DIR, "kp.pt")
KP_TUNED = os.path.join(MODEL_DIR, "kp_finetuned.pt")
I3D_PATH = os.path.join(MODEL_DIR, "i3d.pt")
HOLISTIC = os.path.join(MODEL_DIR, "holistic_landmarker.task")
MP_PATH = os.path.join(MODEL_DIR, "mp.pt")
MP_CONFIG = os.path.join(MODEL_DIR, "mp.json")
MP_TUNED = os.path.join(MODEL_DIR, "mp_finetuned.pt")  # train_from_feedback.py --model mp

LABELS = [c.lower() for c in CLASSES]  # "eat" also covers "food": it is the same sign
MAX_FRAMES = 300       # ~10 s at 30 fps; longer recordings are cut there
MAX_WIDTH = 640        # bigger frames are scaled down before anything else
MIN_HAND_FRAMES = 3    # fewer frames with a hand than this = nothing was signed
# Input noising for I3D (test-time): the clip is scored as-is plus NOISE_TTA - 1 copies whose
# background is replaced by random noise/colours and clothes recoloured (the same augmentation
# I3D was trained with, train_i3d.bg_clothes_augment); the probabilities are averaged, so
# the user's own room and clothes count for less. 1 = off. Override with HMS_NOISE_TTA.
NOISE_TTA = int(os.environ.get("HMS_NOISE_TTA", "1"))
SEG_EVERY = 2  # segment every 2nd I3D frame (CPU) and reuse the mask for the next one


class NoHands(Exception):
    pass


def decode(video_bytes):
    """Video bytes (webm/mp4 from the browser) -> list of BGR frames."""
    import cv2
    fd, tmp = tempfile.mkstemp(suffix=".webm")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(video_bytes)
        cap = cv2.VideoCapture(tmp)
        frames = []
        while len(frames) < MAX_FRAMES:
            ok, f = cap.read()
            if not ok:
                break
            if f.shape[1] > MAX_WIDTH:
                h = round(f.shape[0] * MAX_WIDTH / f.shape[1])
                f = cv2.resize(f, (MAX_WIDTH, h), interpolation=cv2.INTER_AREA)
            frames.append(f)
        cap.release()
        return frames
    finally:
        os.remove(tmp)


def keypoints(frames):
    """BGR frames -> Holistic keypoints, float16 [frames, 553, 3] (as extract_keypoints.py)."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    opts = vision.HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=HOLISTIC),
        running_mode=vision.RunningMode.VIDEO)
    out = []
    with vision.HolisticLandmarker.create_from_options(opts) as lm:
        for i, f in enumerate(frames):
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            r = lm.detect_for_video(image, i * 33)  # browser webm fps is unreliable; assume 30
            out.append(np.concatenate([
                _points(r.pose_landmarks, N_POSE, np),
                _points(r.face_landmarks, N_FACE, np),
                _points(r.left_hand_landmarks, N_HAND, np),
                _points(r.right_hand_landmarks, N_HAND, np),
            ]))
    return np.stack(out).astype(np.float16)


def _kp_data_gpu():
    """A second copy of kp_data with KP_LAYOUT=gpu (its layout is fixed at import time)."""
    old = os.environ.get("KP_LAYOUT")
    os.environ["KP_LAYOUT"] = "gpu"
    try:
        spec = importlib.util.spec_from_file_location(
            "kp_data_gpu", os.path.join(HERE, "asl_ai", "kp_data.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if old is None:
            del os.environ["KP_LAYOUT"]
        else:
            os.environ["KP_LAYOUT"] = old
    assert mod.LAYOUT == "gpu"
    return mod


def mp_keypoints(frames):
    """BGR frames -> pose + hands keypoints, float16 [frames, 75, 3] (as extract_gpu.py).

    Same steps as the training extraction (pose landmarker, two-hand landmarker, then a
    close-up around each pose wrist for a hand the whole-frame pass missed), on the CPU."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    from extract_gpu import _crop_hand, _hands

    def base(name):
        return BaseOptions(model_asset_path=os.path.join(MODEL_DIR, name))
    video = vision.RunningMode.VIDEO
    low = dict(min_hand_detection_confidence=0.2, min_hand_presence_confidence=0.2,
               min_tracking_confidence=0.2)
    out = []
    with vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=base("pose_landmarker_full.task"), running_mode=video)) as pose_lm, \
         vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=base("hand_landmarker.task"), running_mode=video, num_hands=2, **low)) as hand_lm, \
         vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=base("hand_landmarker.task"), running_mode=vision.RunningMode.IMAGE,
            num_hands=1)) as crop_lm:
        for i, f in enumerate(frames):
            rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            p, h = pose_lm.detect_for_video(image, i * 33), hand_lm.detect_for_video(image, i * 33)
            pose = _points(p.pose_landmarks[0] if p.pose_landmarks else None, N_POSE, np)
            hands = _hands(h, pose, np)
            for k in (0, 1):
                if np.isnan(hands[k][0, 0]):
                    c = _crop_hand(rgb, pose, k, crop_lm, mp, np)
                    if c is not None:
                        hands[k] = c
            out.append(np.concatenate([pose, *hands]))
    return np.stack(out).astype(np.float16)


def hand_frames(kp):
    return int(np.isfinite(kp[:, LHAND:RHAND + N_HAND, 0].astype(np.float32)).any(1).sum())


def kp_input(kp, data=None):
    """Keypoints -> (features [1, MAX_LEN, F], mask [1, MAX_LEN]) as train_kp.Seqs does.

    data: the kp_data module for the keypoint layout (default: Holistic)."""
    if data is None:
        f = features(trim(canonical(select(kp.astype(np.float32)))))
    else:
        f = data.features(data.trim(data.canonical(data.select(kp.astype(np.float32)))))
    x = np.zeros((1, MAX_LEN, f.shape[1]), np.float32)
    x[0, :len(f)] = f
    m = np.zeros((1, MAX_LEN), bool)
    m[0, :len(f)] = True
    return x, m


SEG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "selfie_multiclass_256x256.tflite")
_seg = None
_seg_lock = threading.Lock()


def person_masks(clip):
    """uint8 RGB [T, s, s, 3] -> uint8 class masks [T, MASK_OUT, MASK_OUT] (0 background,
    1 hair, 2 body skin, 3 face skin, 4 clothes, 5 other) from MediaPipe's multiclass selfie
    segmenter on the CPU, every SEG_EVERY-th frame."""
    global _seg
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    with _seg_lock:
        if _seg is None:
            _seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
                base_options=BaseOptions(model_asset_path=SEG_PATH),
                running_mode=vision.RunningMode.IMAGE, output_category_mask=True,
                output_confidence_masks=False))
        out, last = [], None
        for t, f in enumerate(clip):
            if t % SEG_EVERY == 0 or last is None:
                img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(f))
                m = _seg.segment(img).category_mask.numpy_view().squeeze()
                last = cv2.resize(m, (MASK_OUT, MASK_OUT), interpolation=cv2.INTER_NEAREST)
            out.append(last)
    return np.stack(out)


def i3d_input(frames, kp):
    """Crop, trim and mirror like prep_i3d.py, then the eval crop of train_i3d.Clips.

    Returns uint8 RGB [N_FRAMES, s, s, 3]."""
    import cv2
    box, (i, j), flip = plan(kp)
    H, W = frames[0].shape[:2]
    if box is None:
        side, cx, cy = min(W, H), W / 2, H / 2
    else:
        (x0, y0), (x1, y1) = box
        cx, cy = (x0 + x1) / 2 * W, (y0 + y1) / 2 * H
        side = max((x1 - x0) * W, (y1 - y0) * H) * 1.15
    side = int(min(max(side, 64), min(W, H)))  # never bigger than the frame, so no padding
    left = int(np.clip(cx - side / 2, 0, W - side))
    top = int(np.clip(cy - side / 2, 0, H - side))
    clip = []
    for f in frames[i:j]:
        c = cv2.resize(f[top:top + side, left:left + side], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        if flip:
            c = c[:, ::-1]
        clip.append(c[:, :, ::-1])  # BGR -> RGB
    v = np.stack(clip)
    s = int(SIZE * 0.9)
    o = (SIZE - s) // 2
    t = np.clip(np.round(np.linspace(0, len(v) - 1, N_FRAMES)), 0, len(v) - 1).astype(int)
    return v[t, o:o + s, o:o + s]


def top(probs, k=3):
    idx = np.argsort(probs)[::-1][:k]
    return [(LABELS[i], float(probs[i])) for i in idx]


class Recogniser:
    def __init__(self, device=None):
        import torch
        from pytorch_i3d import InceptionI3d
        from train_kp import SignNet

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.lock = threading.Lock()
        self.kp = None
        self.reload_kp()
        self.i3d = InceptionI3d(400, in_channels=3)
        self.i3d.replace_logits(len(CLASSES))
        self.i3d.load_state_dict(torch.load(I3D_PATH, map_location="cpu"))
        self.i3d.to(self.device).eval()
        self.mp = self.mp_cfg = self.mp_data = self.mp_path = None
        self.reload_mp()
        print(f"[asl_model] loaded {os.path.basename(self.kp_path)} + i3d.pt"
              f"{f' + {os.path.basename(self.mp_path)} (I3D/MediaPipe rule)' if self.mp else ''}"
              f" on {self.device}")

    def reload_mp(self):
        """(Re)load the MediaPipe model if installed, preferring the fine-tuned one."""
        from train_kp import SignNet
        if not (os.path.exists(MP_PATH) and os.path.exists(MP_CONFIG)):
            return
        with open(MP_CONFIG) as fh:
            cfg = json.load(fh)
        if cfg["classes"] != CLASSES:
            raise ValueError("models/mp.json: the MediaPipe model has different classes")
        data = self.mp_data or _kp_data_gpu()
        if cfg["n_features"] != data.N_FEATURES:
            raise ValueError("models/mp.json: feature size does not match asl_ai/kp_data.py")
        path = MP_TUNED if os.path.exists(MP_TUNED) else MP_PATH
        net = SignNet(cfg["n_features"], len(CLASSES), d=cfg.get("dim", 192))
        net.load_state_dict(self.torch.load(path, map_location="cpu"))
        net.to(self.device).eval()
        with self.lock:
            self.mp, self.mp_cfg, self.mp_data, self.mp_path = net, cfg, data, path

    def reload_kp(self):
        """(Re)load the keypoint model, preferring the fine-tuned one."""
        from train_kp import SignNet
        path = KP_TUNED if os.path.exists(KP_TUNED) else KP_BASE
        net = SignNet(N_FEATURES, len(CLASSES))
        net.load_state_dict(self.torch.load(path, map_location="cpu"))
        net.to(self.device).eval()
        with self.lock:
            self.kp, self.kp_path = net, path

    def _amp(self):
        return self.torch.autocast("cuda", dtype=self.torch.bfloat16, enabled=self.device == "cuda")

    def kp_probs(self, kp):
        torch = self.torch
        x, m = kp_input(kp)
        with torch.no_grad(), self._amp():
            out = self.kp(torch.from_numpy(x).to(self.device), torch.from_numpy(m).to(self.device))
        return out.float().softmax(-1)[0].cpu().numpy()

    def mp_probs(self, mkp):
        torch = self.torch
        x, m = kp_input(mkp, self.mp_data)
        with torch.no_grad(), self._amp():
            out = self.mp(torch.from_numpy(x).to(self.device), torch.from_numpy(m).to(self.device))
        return out.float().softmax(-1)[0].cpu().numpy()

    def i3d_probs(self, frames, kp, tta=None, variants=False):
        """I3D probabilities [99]. tta (default NOISE_TTA) > 1 also scores tta-1 copies with
        noised background/clothes and averages; variants=True returns all [tta, 99]."""
        torch = self.torch
        tta = NOISE_TTA if tta is None else tta
        clip = i3d_input(frames, kp)
        v = torch.from_numpy(np.ascontiguousarray(clip)).permute(3, 0, 1, 2).float()
        v = torch.nn.functional.interpolate(v, size=(CROP, CROP), mode="bilinear", align_corners=False)
        v = (v.clamp(0, 255) / 127.5 - 1.0)[None].to(self.device)
        if tta > 1:
            m = torch.from_numpy(person_masks(clip))[None].repeat(tta - 1, 1, 1, 1)
            noised = bg_clothes_augment(v.repeat(tta - 1, 1, 1, 1, 1), m, p_bg=1.0, p_clothes=0.5)
            v = torch.cat([v, noised])
        with torch.no_grad(), self._amp():
            out = self.i3d(v)
        p = out.float().mean(2).softmax(-1).cpu().numpy()
        return p if variants else p.mean(0)

    def predict(self, frames):
        """BGR frames -> (Holistic keypoints, combined probs [99], per-model probs,
        MediaPipe keypoints or None).

        Without mp.pt: average of {"keypoints", "i3d"}. With it, MediaPipe is a backup:
        I3D runs first and its answer is used alone when it is at least mp_backup_below sure;
        only otherwise are MediaPipe keypoints extracted and the I3D/MediaPipe rule
        (asl_ai/fuse.py) applied. "keypoints" is still reported.
        Raises NoHands when (almost) no frame shows a hand."""
        kp = keypoints(frames)  # CPU; outside the lock so requests overlap here
        if hand_frames(kp) < MIN_HAND_FRAMES:
            raise NoHands()
        with self.lock:
            pk = self.kp_probs(kp)
            pi = self.i3d_probs(frames, kp)
        if self.mp is None:
            return kp, (pk + pi) / 2, {"keypoints": pk, "i3d": pi}, None
        c = self.mp_cfg
        if pi.max() >= c.get("mp_backup_below", 1.01):  # old mp.json: always run both
            return kp, pi, {"keypoints": pk, "i3d": pi}, None
        mkp = mp_keypoints(frames)  # CPU, only when I3D is unsure
        with self.lock:
            pm = self.mp_probs(mkp)
        probs, _ = fuse(pi[None], pm[None], c["i3d_unsure_below"], c["ratio"], c["w_i3d"])
        return kp, probs[0], {"keypoints": pk, "i3d": pi, "mediapipe": pm}, mkp


_rec = None
_err = None
_load_lock = threading.Lock()


def get():
    """The shared Recogniser, loaded on first use; None if loading failed (see load_error)."""
    global _rec, _err
    with _load_lock:
        if _rec is None and _err is None:
            try:
                _rec = Recogniser()
            except Exception as e:
                _err = f"{type(e).__name__}: {e}"
                print(f"[asl_model] load failed: {_err}")
        return _rec


def load_error():
    return _err
