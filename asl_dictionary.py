"""asl_dictionary.py — which sign clip to play for an English word or phrase.

Keys   = normalised English (lowercase; text_processing.py maps variants onto these).
Values = mp4 filename inside asl_clips/.

Two groups:
  MEDICAL_DICT — the ENT / clinical signs the team recorded.
  VOCAB_DICT   — the 99 words the recognition model knows. Clips the team didn't record
                 are the clearest held-out example of that word from the training
                 datasets (ASL Citizen), cropped to the signer.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "asl_ai"))
from vocab import CLASSES  # noqa: E402

MEDICAL_DICT = {
    # ── ENT body parts ────────────────────────────────────────────────────────
    "ear":          "ear.mp4",
    "nose":         "nose.mp4",
    "throat":       "throat.mp4",
    "mouth":        "mouth.mp4",
    "tongue":       "tongue.mp4",
    "teeth":        "teeth.mp4",
    "head":         "head.mp4",
    "neck":         "neck.mp4",

    # ── ENT symptoms ──────────────────────────────────────────────────────────
    "pain":         "pain.mp4",
    "cough":        "cough.mp4",
    "fever":        "fever.mp4",
    "dizzy":        "dizzy.mp4",
    "tinnitus":     "tinnitus.mp4",
    "blood":        "blood.mp4",
    "inflammation": "inflamation.mp4",
    "infection":    "infection.mp4",
    "swelling":     "swelling.mp4",

    # ── Clinical actions ──────────────────────────────────────────────────────
    "breathe":      "breathe.mp4",
    "swallow":      "swallow.mp4",
    "look":         "look.mp4",
    "turn":         "roatate.mp4",
    "rotate":       "roatate.mp4",

    # ── Basic daily verbs ─────────────────────────────────────────────────────
    "eat":          "eat.mp4",
    "drink":        "drink.mp4",
    "sleep":        "sleep.mp4",
    "walk":         "walk.mp4",
    "sit":          "sit.mp4",
}

VOCAB_DICT = {c.lower(): c.lower().replace(" ", "_") + ".mp4" for c in CLASSES}
VOCAB_DICT["food"] = "eat.mp4"  # EAT and FOOD are the same sign

ASL_DICT = {**VOCAB_DICT, **MEDICAL_DICT}
