"""PERCEIVE: turn raw user text into a structured percept.

The same `clean_text` function is used during model training, so the model
always sees text prepared exactly the same way at training and run time.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

MAX_INPUT_CHARS = 500

# Words that describe the material directly. They are NOT used to classify
# (the ML model does that); the reasoning engine uses them as a consistency
# check against the model's prediction and the UI shows them as evidence.
MATERIAL_CUES: dict[str, set[str]] = {
    "plastic": {"plastic", "plastics", "pet", "hdpe", "ldpe", "polythene", "polyethylene",
                "polystyrene", "styrofoam", "pvc", "acrylic", "nylon", "vinyl"},
    "paper": {"paper", "cardboard", "carton", "newspaper", "newsprint", "card", "kraft",
              "paperboard", "pulp", "tissue", "magazine"},
    "organic": {"food", "peel", "peels", "peelings", "compost", "fruit", "vegetable",
                "vegetables", "leftover", "leftovers", "garden", "leaves", "grass", "scraps"},
    "glass": {"glass", "jar", "jars", "glassware"},
    "electronic": {"electronic", "electronics", "electric", "electrical", "circuit", "charger",
                   "battery", "batteries", "device", "gadget", "appliance", "usb", "wire", "wires"},
}

# Words describing the item's condition, which can change how it is disposed of.
CONDITION_CUES: set[str] = {
    "broken", "cracked", "shattered", "chipped", "greasy", "oily", "dirty", "soiled",
    "stained", "wet", "soggy", "mouldy", "moldy", "rotten", "empty", "used", "old",
    "dead", "swollen", "leaking", "burnt", "rusty", "contaminated", "clean", "rinsed",
}

_NON_TEXT = re.compile(r"[^a-z0-9\-\s']")
_SPACES = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lower-case, strip punctuation and collapse whitespace."""
    text = (text or "").lower()
    text = text.replace("'", "")
    text = _NON_TEXT.sub(" ", text)
    text = _SPACES.sub(" ", text)
    return text.strip()


def model_text(cleaned: str) -> str:
    """Text passed to the ML model: the cleaned text without condition words.

    Condition words ("old", "broken", "used", "dirty", ...) describe the state of
    an item, not its material. Keeping them in the model input taught it
    spurious shortcuts (e.g. "old" -> electronic), so they are removed here and
    handled by the safety and reasoning layers instead.
    """
    kept = [t for t in tokenize(cleaned) if t not in CONDITION_CUES]
    return " ".join(kept) if kept else cleaned


def tokenize(cleaned: str) -> list[str]:
    return [t.strip("-") for t in cleaned.split() if t.strip("-")]


@dataclass
class Percept:
    raw_text: str
    cleaned_text: str
    tokens: list[str]
    content_tokens: list[str]
    material_cues: dict[str, list[str]] = field(default_factory=dict)
    condition_cues: list[str] = field(default_factory=list)
    is_valid: bool = True
    issues: list[str] = field(default_factory=list)
    truncated: bool = False

    @property
    def explicit_materials(self) -> list[str]:
        return sorted(self.material_cues)


def perceive(raw_text: str) -> Percept:
    """Validate and analyse a waste description."""
    raw_text = raw_text or ""
    truncated = len(raw_text) > MAX_INPUT_CHARS
    text = raw_text[:MAX_INPUT_CHARS]
    cleaned = clean_text(text)
    tokens = tokenize(cleaned)
    content = [t for t in tokens if t not in ENGLISH_STOP_WORDS and not t.isdigit()]

    issues: list[str] = []
    if not raw_text.strip():
        issues.append("The description is empty.")
    elif not any(c.isalpha() for c in cleaned):
        issues.append("The description contains no recognisable words.")
    elif not content:
        issues.append("The description only contains very common words; please name the item.")

    cues: dict[str, list[str]] = {}
    for category, words in MATERIAL_CUES.items():
        hits = sorted({t for t in tokens if t in words})
        if hits:
            cues[category] = hits

    conditions = sorted({t for t in tokens if t in CONDITION_CUES})

    return Percept(
        raw_text=raw_text,
        cleaned_text=cleaned,
        tokens=tokens,
        content_tokens=content,
        material_cues=cues,
        condition_cues=conditions,
        is_valid=not issues,
        issues=issues,
        truncated=truncated,
    )
