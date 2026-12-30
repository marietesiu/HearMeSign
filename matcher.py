"""matcher.py — greedy longest-match lookup of sign clips for a list of English words."""

import os
from typing import Dict, List

from config import ASL_CLIPS_FOLDER

CLIP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ASL_CLIPS_FOLDER)

# Words skipped when they have no sign of their own (checked only after the
# dictionary, so a word that has a clip, like "please" or "have", is still signed).
IGNORABLE = {
    # Articles and determiners
    "a", "an", "the", "this", "that", "these", "those", "my", "your",
    "his", "her", "its", "our", "their",
    # Pronouns
    "i", "me", "we", "you", "he", "she", "it", "they", "them",
    # Common verbs that add no sign meaning
    "am", "im", "is", "are", "was", "were", "be", "been", "being",
    "has", "had", "do", "does", "did",
    "feel", "feels", "feeling", "felt",
    "get", "gets", "getting", "got",
    "think", "seems", "seem",
    # Modal verbs
    "can", "cant", "could", "would", "should", "will", "might", "may",
    # Prepositions
    "in", "on", "at", "to", "from", "with", "about", "of", "for",
    "by", "into", "onto", "over", "under", "through", "around",
    # Fillers and qualifiers
    "um", "uh", "just", "really", "very", "so", "quite",
    "now", "here", "there", "up", "down",
    "doing", "going", "also", "too", "bit", "little", "some",
    "kind", "sort", "type", "lot", "lots", "much", "many",
    # Connector words
    "and", "but", "or", "if", "because", "since", "while", "then", "again",
    # Medical filler phrases people naturally say
    "experiencing", "having", "suffering", "complaining",
    "notice", "noticed", "suddenly", "lately", "recently",
    "always", "sometimes", "often", "constantly", "keep",
    "keeps", "badly", "severe", "mild", "worse", "better",
    "slight", "chronic", "acute",
}


def match_phrases(words: List[str], active_dict: Dict[str, str]) -> List[str]:
    """Greedy longest-match lookup. Returns the clip paths (existing files only), in order."""
    if not words or not active_dict:
        return []

    max_len = max(len(k.split()) for k in active_dict)
    videos = []
    i = 0
    while i < len(words):
        for size in range(min(max_len, len(words) - i), 0, -1):
            phrase = " ".join(words[i: i + size])
            path = os.path.join(CLIP_DIR, active_dict.get(phrase, ""))
            if phrase in active_dict and os.path.isfile(path):
                videos.append(path)
                print(f"[matcher] '{phrase}' → {active_dict[phrase]}")
                i += size
                break
        else:
            word = words[i]
            if word in IGNORABLE:
                print(f"[matcher] Ignored filler: '{word}'")
            else:
                # Fingerspell when letter clips (a.mp4 … z.mp4) are present
                letters = [os.path.join(CLIP_DIR, f"{c}.mp4") for c in word]
                if letters and all(os.path.isfile(p) for p in letters):
                    videos.extend(letters)
                else:
                    print(f"[matcher] Skipped (no clip): '{word}'")
            i += 1
    return videos
