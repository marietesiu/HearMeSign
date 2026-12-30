"""The 100 target words (99 classes: Eat and Food are one ASL sign) and gloss matching."""
import re

WORDS = """
Mother Father Brother Sister Boy Girl Man Woman Friend Family Baby Children
Hello Goodbye Please Thank_you Sorry Yes No Excuse_me Help Welcome Good
Who What When Where Why How Which
Eat Drink Water Food Apple Banana Milk Coffee Tea Bread Cheese Hungry Thirsty
Go Come Want Like Have See Look Hear Know Understand Learn Work Play Sleep Sit Stand Walk Run
School Teacher Student Book Write Read Class Home Car Store Paper Pencil
Time Day Night Morning Afternoon Today Tomorrow Yesterday Week Month Year
Happy Sad Angry Scared Tired Sick Fine Bad Hot Cold Big Small Beautiful Ugly Clean Dirty
""".split()
WORDS = [w.replace("_", " ") for w in WORDS]

# Dataset names that differ from the target word.
ALIASES = {
    "bye": "Goodbye", "goodbye": "Goodbye",
    "excuse": "Excuse me", "excuseme": "Excuse me",
    "lookat": "Look", "look": "Look",
    "shop": "Store", "store": "Store",
    "pretty": "Beautiful", "beautiful": "Beautiful",
    "food": "Eat", "eat": "Eat",
}
# Class names: one per word, with Food folded into Eat.
CLASSES = [w for w in WORDS if w != "Food"]
CLASS_NAME = {c: ("Eat/Food" if c == "Eat" else c) for c in CLASSES}


def key(gloss):
    """Lowercase letters only, trailing variant digits dropped (WOMAN2 -> woman)."""
    g = re.sub(r"\d+$", "", gloss.strip())
    return re.sub(r"[^a-z]", "", g.lower())


_BY_KEY = {key(w): w for w in CLASSES}
_BY_KEY.update(ALIASES)


def word_for(gloss):
    """Target class for a dataset gloss, or None. Fingerspelled glosses (W.H.A.T) are excluded."""
    if re.fullmatch(r"([A-Za-z]\.)+[A-Za-z]\.?", gloss.strip()):
        return None
    return _BY_KEY.get(key(gloss))
