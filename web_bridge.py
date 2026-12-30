"""web_bridge.py — SignFuture Flask backend (ASL).

Recognition: asl_model.py, the 99-word ASL ensemble trained in ~/Claude/ASL
(keypoints + I3D, 94% on signers it never saw). Text/speech → sign plays clips from
asl_clips/. Recordings people confirm or correct are kept (feedback_store.py) and
train_from_feedback.py fine-tunes the keypoint models (Holistic + MediaPipe) on them, as a separate process.

Endpoints:
  GET  /                      → index.html
  GET  /clips/<filename>      → MP4 clip files
  GET  /health                → JSON status
  GET  /ping                  → connectivity check
  GET  /test-clip             → first available clip (connectivity test)
  POST /probe                 → <video bytes> → can the server decode it?
  POST /text-to-sign          → {"text":"..."}  → {"clips":[...]}
  POST /audio-to-sign         → {"text":"..."}  → {"clips":[...]}  (browser does speech-to-text)
  POST /sign-to-text          → <video bytes>   → {"text", "confidence", "top", "session_id"}
  POST /sign-to-audio         → <video bytes>   → MP3 of the word (word in X-Sign-Text header)
  POST /feedback              → {session_id, correct, label?} → stores the recording
  POST /collect-video         → <video bytes> + X-Sign-Label header → stores a recording
  GET  /samples               → {"word": count, ...} stored recordings
  POST /delete-label          → {"label":"..."} → deletes that word's recordings
  POST /train                 → starts train_from_feedback.py in the background
  GET  /train-status          → {"state","pct","msg"}
  GET  /learn-signs           → [{label, clipUrl, ai_scoreable}]
  GET  /words                 → the words the model recognises

Access via WireGuard tunnel: phone connects to https://10.0.0.1:<PORT>
"""

import io
import os
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import OrderedDict

from flask import Flask, jsonify, request, send_file, send_from_directory
from flask_cors import CORS

import config
import feedback_store
from asl_dictionary import ASL_DICT
from config import ASL_CLIPS_FOLDER, AUTO_RETRAIN_AFTER, CONF_THRESHOLD, PORT
from matcher import match_phrases
from text_processing import clean_text

# ── Optional deps ──────────────────────────────────────────────────────────
try:
    from gtts import gTTS
    _TTS_OK = True
except ImportError:
    gTTS = None
    _TTS_OK = False
    print("[bridge] gTTS not installed — pip install gtts")

try:
    import asl_model
    _VISION_OK = True
except ImportError as _e:
    asl_model = None
    _VISION_OK = False
    print(f"[bridge] Recognition deps missing ({_e}) — pip install -r requirements.txt")

# ── Flask ──────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app, expose_headers=["X-Sign-Text", "X-Sign-Confidence"])
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB max upload
HERE = os.path.dirname(os.path.abspath(__file__))
CLIPS_DIR = os.path.join(HERE, ASL_CLIPS_FOLDER)
LABELS = asl_model.LABELS if asl_model else []


@app.errorhandler(404)
def not_found(e):
    # Return minimal JSON for unknown routes (suppresses verbose Flask HTML 404 pages)
    return jsonify({"error": "not found"}), 404


# ── Prediction sessions ────────────────────────────────────────────────────
# The last 50 recognitions, so /feedback can store the recording it refers to.
# Only the keypoints are kept (~0.3 MB each), not the video or decoded frames.
_sessions: OrderedDict = OrderedDict()
_sessions_lock = threading.Lock()
MAX_SESSIONS = 50

# ── Fine-tuning job ────────────────────────────────────────────────────────
_train_state = {"state": "idle", "pct": 0, "msg": "", "started": None}
_train_lock = threading.Lock()
# Pending count when the last fine-tune was not saved: auto-retrain waits for
# AUTO_RETRAIN_AFTER more recordings instead of retrying on every new one.
_auto_floor = 0


# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _resolve_clips(text: str) -> list[str]:
    return match_phrases(clean_text(text), ASL_DICT)


def _tts(text: str) -> bytes:
    # gTTS >= 2.5.0 broke write_to_fp(BytesIO) — it now expects a real file path.
    fd, tmp_path = tempfile.mkstemp(suffix=".mp3")
    os.close(fd)
    try:
        gTTS(text=text, lang="en").save(tmp_path)
        with open(tmp_path, "rb") as f:
            return f.read()
    except Exception as e:
        print(f"[bridge] TTS error: {e}")
        raise RuntimeError(f"Text-to-speech failed: {e}") from e
    finally:
        os.remove(tmp_path)


def _clip_files() -> list[str]:
    return sorted(f for f in os.listdir(CLIPS_DIR) if f.endswith(".mp4")) if os.path.isdir(CLIPS_DIR) else []


def _model():
    """(recogniser, None) or (None, (json_response, status))."""
    if not _VISION_OK:
        return None, (jsonify({"error": "Recognition not available (torch/mediapipe/cv2 missing). "
                                        "Run: pip install -r requirements.txt"}), 503)
    rec = asl_model.get()
    if rec is None:
        return None, (jsonify({"error": f"The ASL model could not be loaded: {asl_model.load_error()}",
                               "not_trained": True}), 503)
    return rec, None


def _new_session(kp, guess, conf, mp_kp=None) -> str:
    sid = uuid.uuid4().hex[:8]
    with _sessions_lock:
        _sessions[sid] = {"kp": kp, "mp_kp": mp_kp, "prediction": guess, "confidence": conf}
        while len(_sessions) > MAX_SESSIONS:
            _sessions.popitem(last=False)
    return sid


def _recognise(video: bytes):
    """Video bytes → (result dict, HTTP status). Shared by /sign-to-text and /sign-to-audio."""
    rec, err = _model()
    if err:
        return None, err
    if not video:
        return {"error": "No video received"}, 400
    t0 = time.time()
    frames = asl_model.decode(video)
    if not frames:
        return {"error": "Could not decode the video. Try recording again."}, 422
    try:
        kp, probs, parts, mp_kp = rec.predict(frames)
    except asl_model.NoHands:
        return {"error": "No hands detected. Make sure your hands are clearly in view."}, 422
    except Exception as e:
        print(f"[bridge] recognition error: {type(e).__name__}: {e}")
        return {"error": f"Recognition failed: {e}"}, 500
    top = asl_model.top(probs, 5)
    guess, conf = top[0]
    sid = _new_session(kp, guess, conf, mp_kp)
    res = {
        "type":       "sign",
        "text":       guess,
        "guess":      guess,
        "confidence": round(conf, 3),
        "top":        [[w, round(p, 3)] for w, p in top],
        "models":     {name: asl_model.top(p, 1)[0][0] for name, p in parts.items()},
        "session_id": sid,
        "frames":     len(frames),
        "seconds":    round(time.time() - t0, 2),
    }
    print(f"[recognise] {len(frames)} frames → {guess} ({conf:.0%}) "
          f"kp={res['models']['keypoints']} i3d={res['models']['i3d']} "
          f"mp={res['models'].get('mediapipe', '-')} in {res['seconds']}s")
    if conf < CONF_THRESHOLD:
        res["text"] = None
        res["error"] = (f'Not sure ({conf:.0%}). Best guess: "{guess}". '
                        "Hold the sign clearly and try again.")
        return res, 422
    return res, 200


def _store(kp, word, kind, predicted="", confidence=0.0, mp_kp=None) -> dict:
    feedback_store.add(kp, word, kind, predicted, confidence, mp_kp)
    pending = feedback_store.pending()
    started = False
    if AUTO_RETRAIN_AFTER and pending - _auto_floor >= AUTO_RETRAIN_AFTER:
        started = _start_training(reason=f"{pending} new recordings")
    return {"stored": True, "label": word, "total": feedback_store.counts().get(word, 0),
            "pending": pending, "retrain_started": started}


def _start_training(reason="") -> bool:
    """Run train_from_feedback.py in the background (one at a time). True if started."""
    with _train_lock:
        if _train_state["state"] == "running":
            return False
        _train_state.update(state="running", pct=0, msg=f"Starting… {reason}".strip(), started=time.time())

    def run():
        global _auto_floor
        msg = ""
        pending_at_start = feedback_store.pending()
        try:
            proc = subprocess.Popen(
                ["nice", "-n", "10", sys.executable, os.path.join(HERE, "train_from_feedback.py")],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=HERE)
            for line in proc.stdout:
                line = line.rstrip()
                print(f"[train] {line}")
                if line.startswith("PROGRESS "):
                    _, pct, msg = line.split(" ", 2)
                    with _train_lock:
                        _train_state.update(pct=int(pct), msg=msg)
            proc.wait()
            ok = proc.returncode == 0
            _auto_floor = 0 if ok else pending_at_start
            if ok and asl_model and asl_model.get():
                asl_model.get().reload_kp()
                asl_model.get().reload_mp()
            with _train_lock:
                _train_state.update(state="done" if ok else "error", pct=100,
                                    msg=("✅ " if ok else "⚠️ ") + (msg or f"exit code {proc.returncode}"))
        except Exception as e:
            with _train_lock:
                _train_state.update(state="error", msg=f"❌ {e}")

    threading.Thread(target=run, daemon=True).start()
    return True


# ═══════════════════════════════════════════════════════════════════════════════
# STATIC
# ═══════════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    if os.path.exists(os.path.join(HERE, "index.html")):
        return send_from_directory(HERE, "index.html")
    return "<h2>SignFuture backend running. <a href='/health'>/health</a></h2>", 200


@app.route("/<any('manifest.json', 'sw.js', 'icon.png'):name>")
def static_file(name):
    return send_from_directory(HERE, name)


@app.route("/clips/<path:filename>")
def serve_clip(filename):
    resp = send_from_directory(CLIPS_DIR, filename)  # 404s cleanly when missing
    # Clips never change between requests: let the browser replay them from cache.
    resp.headers["Cache-Control"] = "public, max-age=86400, immutable"
    return resp


@app.route("/test-clip")
def test_clip():
    clips = _clip_files()
    if not clips:
        return jsonify({"error": f"No clip files found in {CLIPS_DIR}"}), 404
    return send_from_directory(CLIPS_DIR, clips[0])


# ═══════════════════════════════════════════════════════════════════════════════
# STATUS
# ═══════════════════════════════════════════════════════════════════════════════

@app.route("/health")
def health():
    rec = asl_model.get() if _VISION_OK else None
    with _train_lock:
        training = dict(_train_state)
    return jsonify({
        "status":       "ok",
        "active_lang":  "asl",
        "model_ready":  rec is not None,
        "model_error":  (asl_model.load_error() if _VISION_OK else "recognition deps missing"),
        "model":        {"keypoints": os.path.basename(rec.kp_path), "i3d": "i3d.pt",
                         "mediapipe": os.path.basename(rec.mp_path) if rec.mp is not None else None,
                         "device": rec.device} if rec else None,
        "model_labels": LABELS if rec else [],
        "tts":          _TTS_OK,
        "vision":       _VISION_OK,
        "clips_count":  len(_clip_files()),
        "samples":      feedback_store.counts(),
        "pending":      feedback_store.pending(),
        "auto_retrain_after": AUTO_RETRAIN_AFTER,
        "training":     training,
        "conf_threshold": CONF_THRESHOLD,
        "public_url":   config.PUBLIC_URL,
    })


@app.route("/words")
def words():
    return jsonify({"words": LABELS})


@app.route("/ping")
def ping():
    """Raw connectivity check — returns timestamp and server info."""
    return jsonify({"pong": True, "ts": time.time(), "lang": "asl", "pid": os.getpid()})


@app.route("/probe", methods=["POST"])
def probe():
    """Decode the posted video without recognising it; reports frame count and size."""
    video = request.get_data()
    if not video:
        return jsonify({"error": "No bytes received", "received_bytes": 0}), 400
    if not _VISION_OK:
        return jsonify({"error": "cv2 not available", "received_bytes": len(video)}), 503
    frames = asl_model.decode(video)
    h, w = frames[0].shape[:2] if frames else (0, 0)
    ok = bool(frames)
    return jsonify({
        "received_bytes": len(video), "decodable": ok, "frame_count": len(frames),
        "width": w, "height": h,
        "error": None if ok else "cv2 could not decode the video (codec missing?)",
    }), 200 if ok else 422


# ═══════════════════════════════════════════════════════════════════════════════
# TRANSLATION
# ═══════════════════════════════════════════════════════════════════════════════

def _clips_response(text: str):
    clips = _resolve_clips(text)
    if not clips:
        return jsonify({
            "error": f'No sign clips found for "{text}". Try: hello, thank you, water, help.'
        }), 404
    urls = [f"/clips/{os.path.basename(c)}" for c in clips]
    print(f"[clips] '{text}' → {urls}")
    return jsonify({"clips": urls, "transcript": text, "lang": "asl"})


@app.route("/text-to-sign", methods=["POST"])
def text_to_sign():
    data = request.get_json(force=True, silent=True) or {}
    text = (data.get("text") or data.get("content") or "").strip()
    if not text:
        return jsonify({"error": "No text provided"}), 400
    return _clips_response(text)


@app.route("/audio-to-sign", methods=["POST"])
def audio_to_sign():
    # The browser runs SpeechRecognition and sends the transcript
    data = request.get_json(force=True, silent=True) or {}
    text = (data.get("text") or data.get("transcript") or "").strip()
    if not text:
        return jsonify({"error": "No transcript received. Chrome speech recognition required."}), 400
    return _clips_response(text)


@app.route("/sign-to-text", methods=["POST"])
def sign_to_text():
    res, status = _recognise(request.get_data())
    if res is None:
        return status  # (response, code) from _model()
    return jsonify(res), status


@app.route("/sign-to-audio", methods=["POST"])
def sign_to_audio():
    if not _TTS_OK:
        return jsonify({"error": "TTS unavailable — pip install gtts"}), 503
    res, status = _recognise(request.get_data())
    if res is None:
        return status
    if status != 200:
        return jsonify(res), status
    try:
        mp3 = _tts(res["text"])
    except Exception as e:
        return jsonify({"error": f"TTS failed: {e}"}), 500
    resp = send_file(io.BytesIO(mp3), mimetype="audio/mpeg", download_name="speech.mp3")
    resp.headers["X-Sign-Text"] = res["text"]
    resp.headers["X-Sign-Confidence"] = str(res["confidence"])
    return resp


# ═══════════════════════════════════════════════════════════════════════════════
# FEEDBACK + DATA COLLECTION
# ═══════════════════════════════════════════════════════════════════════════════

@app.route("/feedback", methods=["POST"])
def feedback():
    """Confirm (correct=true) or correct (correct=false + label) a recognition."""
    data = request.get_json(silent=True) or {}
    sid = (data.get("session_id") or "").strip()
    with _sessions_lock:
        session = _sessions.get(sid)
    if session is None:
        return jsonify({"error": f"Session '{sid}' not found or expired"}), 404
    correct = bool(data.get("correct", True))
    label = session["prediction"] if correct else (data.get("label") or "").strip().lower()
    if label not in LABELS:
        return jsonify({"error": f'"{label}" is not one of the {len(LABELS)} words the model knows'}), 400
    with _sessions_lock:
        if _sessions.pop(sid, None) is None:  # each recording is stored at most once
            return jsonify({"error": f"Session '{sid}' was already saved"}), 409
    out = _store(session["kp"], label, "confirmed" if correct else "corrected",
                 session["prediction"], session["confidence"], session.get("mp_kp"))
    print(f"[feedback] {sid}: {'confirmed' if correct else 'corrected to'} '{label}' "
          f"(predicted {session['prediction']}), {out['pending']} pending")
    return jsonify(out)


@app.route("/collect-video", methods=["POST"])
def collect_video():
    """Store a recording of a chosen word (Dev Panel → Train). Header: X-Sign-Label."""
    label = (request.headers.get("X-Sign-Label") or "").strip().lower()
    if label not in LABELS:
        return jsonify({"error": f'Pick one of the {len(LABELS)} words the model knows (got "{label}")'}), 400
    rec, err = _model()
    if err:
        return err
    frames = asl_model.decode(request.get_data())
    if not frames:
        return jsonify({"error": "Could not decode video. Try again."}), 422
    kp = asl_model.keypoints(frames)
    if asl_model.hand_frames(kp) < asl_model.MIN_HAND_FRAMES:
        return jsonify({"error": "No hands detected — nothing stored."}), 422
    mp_kp = asl_model.mp_keypoints(frames) if rec.mp is not None else None
    out = _store(kp, label, "recorded", mp_kp=mp_kp)
    out.update(counts=feedback_store.counts(), frames_extracted=len(frames))
    print(f"[collect] '{label}': {len(frames)} frames, total {out['total']}")
    return jsonify(out)


@app.route("/learn-signs")
def learn_signs():
    """Every dictionary word with a clip; ai_scoreable = the model can check it."""
    have = set(_clip_files())
    signs, seen = [], set()
    for label, clip in ASL_DICT.items():
        if clip in have and clip not in seen:
            seen.add(clip)
            signs.append({"label": label, "clipUrl": f"/clips/{clip}", "ai_scoreable": label in LABELS})
    signs.sort(key=lambda s: (not s["ai_scoreable"], s["label"]))
    return jsonify({"signs": signs, "lang": "asl"})


@app.route("/samples")
def get_samples():
    return jsonify(feedback_store.counts())


@app.route("/delete-label", methods=["POST"])
def del_label():
    data = request.get_json(force=True, silent=True) or {}
    label = (data.get("label") or "").strip().lower()
    if not label:
        return jsonify({"error": "No label"}), 400
    remaining = feedback_store.delete_word(label)
    return jsonify({"deleted": label, "remaining_total": remaining})


# ═══════════════════════════════════════════════════════════════════════════════
# FINE-TUNING
# ═══════════════════════════════════════════════════════════════════════════════

@app.route("/train", methods=["POST"])
def train():
    if not _start_training(reason="(requested)"):
        return jsonify({"error": "Training already in progress"}), 409
    return jsonify({"started": True})


@app.route("/train-status")
def train_status():
    with _train_lock:
        return jsonify(dict(_train_state))


@app.errorhandler(413)
def too_large(_e):
    return jsonify({
        "error": "Upload too large. Max 50 MB. "
                 "Shorten your recording or check your WireGuard / network config.",
        "max_bytes": 50 * 1024 * 1024,
    }), 413


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    tunnel_url = next((a for a in sys.argv[1:] if a.startswith("http")), "")
    if tunnel_url:
        config.CLOUDFARE_TUNNEL = config.PUBLIC_URL = tunnel_url
        print(f"[bridge] Tunnel URL set to: {tunnel_url}")

    rec = asl_model.get() if _VISION_OK else None  # load now, not on the first request

    _cert = os.path.join(HERE, "cert.pem")
    _key = os.path.join(HERE, "key.pem")
    https = os.path.exists(_cert) and os.path.exists(_key)
    proto = "https" if https else "http"

    print("=" * 60)
    print("  SignFuture Web Bridge — ASL")
    if rec:
        print(f"  Model       : ✓ {len(LABELS)} words, {os.path.basename(rec.kp_path)} + i3d.pt"
              f"{' + ' + os.path.basename(rec.mp_path) if rec.mp is not None else ''} on {rec.device}")
    else:
        print(f"  Model       : ✗ {asl_model.load_error() if _VISION_OK else 'recognition deps missing'}")
    print(f"  Recordings  : {sum(feedback_store.counts().values())} stored, "
          f"{feedback_store.pending()} not trained on yet")
    print(f"  TTS         : {'✓ gTTS' if _TTS_OK else '✗ pip install gtts'}")
    print(f"  Clips       : {len(_clip_files())} files in {ASL_CLIPS_FOLDER}/")
    print(f"  Local       : {proto}://localhost:{PORT}")
    if not https:
        print("  WARNING     : cert.pem / key.pem not found — serving HTTP; camera and mic")
        print("                will NOT work on phones. Generate them with:")
        print("                openssl req -x509 -newkey rsa:4096 -keyout key.pem -out cert.pem "
              "-days 365 -nodes -subj '/CN=hear-me-sign.local'")
    print("=" * 60)

    # Suppress noisy SSLError / BrokenPipe tracebacks from Werkzeug: a phone dropping a
    # clip's range request mid-stream is harmless but would spam the log.
    import logging

    class _QuietWSGIHandler(logging.Handler):
        def emit(self, record):
            msg = record.getMessage() + (record.exc_text or "")
            if any(k in msg for k in ("SSLError", "BrokenPipe", "unknown error", "ConnectionResetError")):
                return
            print(record.getMessage(), file=sys.stderr)

    _wlog = logging.getLogger("werkzeug")
    _wlog.handlers = [_QuietWSGIHandler()]
    _wlog.propagate = False

    app.run(host="0.0.0.0", port=PORT, debug=False, threaded=True, use_reloader=False,
            ssl_context=(_cert, _key) if https else None)
