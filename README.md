# SignFuture (HearMeSign) — ASL

Phone-friendly web app: Sign → Text/Audio, Audio/Text → Sign, Learn mode and AI Feedback.

Start: `./run.sh` (creates `.venv` on first run), then open `https://localhost:8132`
(port in `config.py`; phones need HTTPS — `cert.pem`/`key.pem`).

## Recognition

`asl_model.py` runs the ASL model trained in `~/Claude/ASL`: 99 everyday words
(Hello, Thank you, Water, School, …). The I3D video model answers first; only when it is
less than 75% sure does the MediaPipe keypoint model run as a backup and the two are
combined. 93.7% correct on a held-out set of 495 videos from signers it never saw.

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

`asl_clips/` (Text/Audio → Sign) is **not in this repository**: part of it came from the
ASL Citizen dataset, whose license does not allow redistributing its videos. Put one clip
per word there yourself, named after the word (e.g. `thank_you.mp4`, `hello.mp4`).

Spanish (LSE) support, the old I3D/MLP/CTC training scripts and their data were moved to
`~/HearMeSign_legacy_2026-10-31/`.
