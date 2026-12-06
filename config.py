"""Central configuration for ECOVIA AI.

All paths, thresholds and brand values live here so that behaviour can be
tuned without touching the agent or UI code.
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "waste_dataset.csv"
MODEL_DIR = BASE_DIR / "ml" / "model"
MODEL_PATH = MODEL_DIR / "waste_classifier.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
DISPOSAL_RULES_PATH = BASE_DIR / "knowledge" / "disposal_rules.json"
SAFETY_RULES_PATH = BASE_DIR / "knowledge" / "safety_rules.json"
SCHEMA_PATH = BASE_DIR / "database" / "schema.sql"
LOGO_PATH = BASE_DIR / "assets" / "logo" / "ecovia_logo.svg"
LOGO_MARK_PATH = BASE_DIR / "assets" / "logo" / "ecovia_mark.svg"

# The database location can be overridden (used by the test-suite).
def _default_db_path() -> Path:
    """data/ecovia.db, or a temp-dir fallback if the app folder is read-only."""
    preferred = BASE_DIR / "data"
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        probe = preferred / ".write_test"
        probe.touch()
        probe.unlink()
        return preferred / "ecovia.db"
    except OSError:
        import tempfile
        return Path(tempfile.gettempdir()) / "ecovia_ai" / "ecovia.db"


DB_PATH = Path(os.environ.get("ECOVIA_DB_PATH") or _default_db_path())

# --------------------------------------------------------------------------
# Categories
# --------------------------------------------------------------------------
# Adding a category = add labelled rows to the dataset + an entry in
# knowledge/disposal_rules.json + a colour/label below, then retrain.
CATEGORIES: dict[str, dict[str, str]] = {
    # Chart hues were checked with a colour-vision-deficiency validator in this
    # order (adjacent pairs pass). Charts always add text labels as well.
    "plastic": {"label": "Plastic", "color": "#2F80C9"},
    "paper": {"label": "Paper", "color": "#D08A2E"},
    "organic": {"label": "Organic", "color": "#238B57"},
    "electronic": {"label": "E-waste", "color": "#8A63D2"},
    "glass": {"label": "Glass", "color": "#1AA0A8"},
}

# --------------------------------------------------------------------------
# Machine-learning settings
# --------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.25  # fraction of *item groups* held out for testing
CV_FOLDS = 5

# --------------------------------------------------------------------------
# Reasoning thresholds (see agent/reasoning.py for how they are combined)
# --------------------------------------------------------------------------
HIGH_CONFIDENCE = 0.60      # top probability needed for a confident decision
LOW_CONFIDENCE = 0.40       # below this the agent asks for clarification
MIN_MARGIN = 0.15           # gap between best and second-best category
MIN_KNOWN_TERMS = 1         # content words the model has seen before

# --------------------------------------------------------------------------
# Brand
# --------------------------------------------------------------------------
APP_NAME = "ECOVIA AI"
APP_TAGLINE = "An intelligent agent for waste classification, segregation and disposal"
COLORS = {
    "forest": "#123D2A",
    "emerald": "#238B57",
    "lime": "#83C96B",
    "sage": "#EAF3E8",
    "offwhite": "#F8FAF7",
    "ink": "#1B2A22",
    "muted": "#5E6E64",
    "border": "#DCE6D9",
    "warning": "#B7791F",
    "danger": "#B4432F",
}
