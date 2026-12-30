"""text_processing.py — normalise English text into dictionary words.

clean_text("Thanks, I'm hungry!") → ["thank", "you", "im", "hungry"]; matcher.match_phrases()
then looks the words up, longest phrase first ("thank you" is one sign).
"""

import string
import unicodedata
from typing import List

# ── English normalisations ────────────────────────────────────────────────────
ENGLISH_NORMALIZATIONS = {
    # ── Greetings ─────────────────────────────────────────────────────────────
    "thanks": "thank you", "thank": "thank you", "thankyou": "thank you",
    "ty": "thank you", "thx": "thank you", "hey": "hello", "hi": "hello",
    "howdy": "hello", "hiya": "hello", "whats": "what is",
    "what's": "what is",

    # ── Body parts — spoken variants → dictionary key ─────────────────────────
    "ears":         "ear",
    "eardrum":      "ear",
    "hearing":      "ear",
    "nostrils":     "nose",
    "nasal":        "nose",
    "sinus":        "nose",
    "sinuses":      "nose",
    "tonsils":      "throat",
    "tonsil":       "throat",
    "larynx":       "throat",
    "pharynx":      "throat",
    "lips":         "mouth",
    "lip":          "mouth",
    "jaw":          "mouth",
    "gums":         "teeth",
    "tooth":        "teeth",
    "molar":        "teeth",
    "molars":       "teeth",
    "cervical":     "neck",
    "forehead":     "head",
    "skull":        "head",
    "temple":       "head",
    "temples":      "head",

    # ── Symptoms — spoken variants → dictionary key ───────────────────────────
    "hurt":         "pain",
    "hurts":        "pain",
    "hurting":      "pain",
    "ache":         "pain",
    "aches":        "pain",
    "aching":       "pain",
    "sore":         "pain",
    "painful":      "pain",
    "discomfort":   "pain",
    "coughing":     "cough",
    "coughs":       "cough",
    "coughed":      "cough",
    "temperature":  "fever",
    "feverish":     "fever",
    "dizziness":    "dizzy",
    "dizzy spell":  "dizzy",
    "lightheaded":  "dizzy",
    "light-headed": "dizzy",
    "vertigo":      "dizzy",
    "ringing":      "tinnitus",
    "buzzing":      "tinnitus",
    "ringing in ears": "tinnitus",
    "bleeding":     "blood",
    "bleed":        "blood",
    "bleeds":       "blood",
    "bloody":       "blood",
    "infected":     "infection",
    "inflamed":     "swelling",
    "inflammation": "swelling",
    "swollen":      "swelling",
    "swelled":      "swelling",
    "swells":       "swelling",
    "mucous":       "mucus",
    "phlegm":       "mucus",
    "congestion":   "mucus",
    "congested":    "mucus",
    "runny":        "mucus",
    "snot":         "mucus",
    "hoarse":       "voice",
    "hoarseness":   "voice",
    "lost my voice": "voice",
    "can't speak":  "voice",
    "voiceless":    "voice",

    # ── Clinical actions — spoken variants ────────────────────────────────────
    "breathing":    "breathe",
    "breath":       "breathe",
    "inhale":       "breathe",
    "exhale":       "breathe",
    "swallowing":   "swallow",
    "swallowed":    "swallow",
    "hard to swallow": "swallow",
    "looking":      "look",
    "turning":      "turn",

    # ── Daily verbs — spoken variants ─────────────────────────────────────────
    "eating":       "eat",
    "ate":          "eat",
    "eats":         "eat",
    "food":         "eat",
    "drinking":     "drink",
    "drank":        "drink",
    "drinks":       "drink",
    "sleeping":     "sleep",
    "slept":        "sleep",
    "sleeps":       "sleep",
    "walking":      "walk",
    "walked":       "walk",
    "walks":        "walk",
    "sitting":      "sit",
    "sat":          "sit",
    "sits":         "sit",
    "seated":       "sit",
    # ── Recognised-vocabulary variants ────────────────────────────────────────
    "bye":          "goodbye",
    "good bye":     "goodbye",
    "excuse":       "excuse me",
    "pardon":       "excuse me",
    "kids":         "children",
    "child":        "children",
    "mom":          "mother",
    "mum":          "mother",
    "dad":          "father",
    "pretty":       "beautiful",
    "shop":         "store",
    "pen":          "pencil",
    "afraid":       "scared",
    "ill":          "sick",
    "large":        "big",
    "little":       "small",
    "working":      "work",
    "playing":      "play",
    "running":      "run",
    "reading":      "read",
    "writing":      "write",
    "seeing":       "see",
    "knowing":      "know",
    "wants":        "want",
    "wanted":       "want",
    "likes":        "like",
    "liked":        "like",
    "coming":       "come",
    "goes":         "go",
    "went":         "go",
}


def _strip_accents(text: str) -> str:
    """Remove diacritics: 'café' → 'cafe'."""
    return "".join(
        c for c in unicodedata.normalize("NFD", text)
        if unicodedata.category(c) != "Mn"
    )


def _remove_consecutive_duplicates(words: List[str]) -> List[str]:
    return [w for i, w in enumerate(words) if i == 0 or w != words[i - 1]]


def clean_text(text: str) -> List[str]:
    """
    Lowercase, strip accents and punctuation, map spoken variants onto dictionary
    words (multi-word variants first), and drop consecutive repeats.
    """
    norms = ENGLISH_NORMALIZATIONS
    text = _strip_accents(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation.replace("'", "")))

    # Multi-word variants first (e.g. "hard to swallow" → "swallow")
    for src, dst in sorted(norms.items(), key=lambda x: -len(x[0])):
        if " " in src and f" {src} " in f" {text} ":
            text = f" {text} ".replace(f" {src} ", f" {dst} ").strip()

    words = []
    for word in text.split():
        word = word.replace("'", "")
        words.extend(norms[word].split() if word in norms else [word])
    return _remove_consecutive_duplicates(words)
