# SignFuture (HearMeSign) — ASL

Phone-friendly web app: Sign → Text/Audio, Audio/Text → Sign, Learn mode and AI Feedback.

## Setup

```bash
git clone https://github.com/marietesiu/HearMeSign.git
cd HearMeSign
# HTTPS certificate (phones only allow camera/microphone over HTTPS):
openssl req -x509 -newkey rsa:4096 -keyout key.pem -out cert.pem -days 365 -nodes -subj /CN=localhost
./run.sh            # creates .venv on first run, then serves https://localhost:8132
```

The port is in `config.py`. The trained models are included in `models/`, so sign
recognition works straight after cloning. **The sign clips are not included** (see
[Clips](#clips)): add your own to `asl_clips/` for Text/Audio → Sign and Learn mode.

## Recognition

`asl_model.py` runs the trained ASL models: 99 everyday words
(Hello, Thank you, Water, School, …). The I3D video model answers first; only when it is
less than 75% sure does the MediaPipe keypoint model run as a backup and the two are
combined (see [Training data](#training-data) for accuracy).

| File | What |
|---|---|
| `models/kp.pt` | keypoint model (MediaPipe Holistic landmarks) |
| `models/i3d.pt` | I3D video model |
| `models/holistic_landmarker.task` | MediaPipe Holistic |
| `models/kp_finetuned.pt` | written by fine-tuning; used instead of `kp.pt` when present |
| `models/mp.pt`, `mp.json` | optional MediaPipe pose+hands model (no face) and the I3D/MediaPipe rule — `python install_mp_model.py` |
| `models/pose_landmarker_full.task`, `hand_landmarker.task` | MediaPipe models the MediaPipe model's keypoints come from |
| `asl_ai/` | model code copied from `~/Claude/ASL` (keep in sync if retrained there) |

With `models/mp.pt` installed, the answer is I3D and the MediaPipe model combined
(`asl_ai/fuse.py`): 60% I3D + 40% MediaPipe, but when I3D is unsure and MediaPipe is at
least 1.3× as confident, MediaPipe's answer is used. Delete `models/mp.pt` to go back.

## Training data

The models were trained on 4,848 videos of the 99 words from three datasets:
[ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/) (training
signers, 1,726 videos), [MS-ASL](https://www.microsoft.com/en-us/research/project/ms-asl/)
(training split, 1,291 videos) and the Hugging Face
[American-Sign-Language-Dataset](https://huggingface.co/datasets/akasheroor/American-Sign-Language-Dataset)
(1,831 videos). Epochs and thresholds were chosen on ASL Citizen's validation signers (447
videos), and the models were tested on signers they never saw:

| Test set | Videos | Accuracy |
|---|---|---|
| ASL Citizen test signers | 1,452 | 95.0% |
| Held-out raw videos (5 per word, ASL Citizen test signers) | 493 | 93.7% |
| MS-ASL test (different dataset: real-world YouTube videos) | 566 | 86.2% |

ASL Citizen and MS-ASL are licensed for non-commercial research only, so the trained
models in `models/` are for research and educational use only.

## Learning from users

AI Feedback (✓ correct / pick the right word) and Dev Panel → Train recordings are stored
as keypoints in `training_data/feedback/` (`feedback_store.py`). Learn-mode attempts are
*not* stored. `train_from_feedback.py` (Dev Panel → Fine-tune, or automatically after
`AUTO_RETRAIN_AFTER` recordings) fine-tunes the keypoint model — and the MediaPipe model
when installed, on the recordings stored since — on them, mixed with original
training data from `ASL_DATA_DIR`, and only keeps the result if accuracy on the original
validation signers doesn't drop. `python train_from_feedback.py --reset` goes back to the originals
(`--model kp|mp` tunes one model only, `--status` shows what is stored).

## Clips

**The sign video clips have been removed from this repository.** Most came from the ASL
Citizen dataset, whose license forbids redistributing its videos; the rest were recordings
of our team. `asl_clips/` is kept with only a `README.md` that lists every file name the
app looks for. After cloning, drop your own MP4 clips there, one per sign, named after the
word (`hello.mp4`, `thank_you.mp4`, …), and restart the server. Your clips are ignored by
git (`.gitignore`), so they stay on your machine. Recognition does not need them.

Spanish (LSE) support, the old I3D/MLP/CTC training scripts and their data were moved to
`~/HearMeSign_legacy_2026-10-31/`.
