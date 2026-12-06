"""Perception, dataset integrity, training pipeline and classifier behaviour."""
from __future__ import annotations

import pandas as pd
import pytest

import config
from agent.classifier import WasteClassifier
from agent.perception import clean_text, model_text, perceive
from ml.train_model import grouped_split, load_dataset


@pytest.fixture(scope="module")
def clf():
    return WasteClassifier()


# ---------------------------------------------------------------- perception
def test_clean_text_normalises():
    assert clean_text("  Empty PLASTIC   bottle!!! (500ml) ") == "empty plastic bottle 500ml"
    assert clean_text("Baby's food jar") == "babys food jar"


def test_model_text_removes_condition_words():
    assert model_text("old broken glass jar") == "glass jar"
    assert model_text("old") == "old"  # never returns an empty string


def test_perceive_extracts_cues():
    p = perceive("Broken glass jar with greasy plastic lid")
    assert p.is_valid
    assert "glass" in p.material_cues and "plastic" in p.material_cues
    assert {"broken", "greasy"} <= set(p.condition_cues)


@pytest.mark.parametrize("text", ["", "   ", "!!! ???", "12345", "the and of"])
def test_perceive_rejects_unusable_input(text):
    assert not perceive(text).is_valid


def test_perceive_truncates_long_input():
    p = perceive("plastic bottle " * 100)
    assert p.truncated and len(p.raw_text) == 1500 and len(p.cleaned_text) <= 500


# ---------------------------------------------------------------- dataset
def test_dataset_integrity():
    df = pd.read_csv(config.DATASET_PATH)
    assert set(df["category"]) == set(config.CATEGORIES)
    assert df["text"].str.strip().str.lower().duplicated().sum() == 0
    # an item group must never span two categories
    assert df.groupby("item_group")["category"].nunique().max() == 1
    counts = df["category"].value_counts()
    assert counts.min() >= 60
    assert counts.max() / counts.min() < 1.5  # roughly balanced


def test_grouped_split_has_no_leakage():
    df = load_dataset()
    train, test = grouped_split(df)
    assert set(train["item_group"]).isdisjoint(test["item_group"])
    assert set(test["category"]) == set(config.CATEGORIES)
    assert 0.15 < len(test) / len(df) < 0.35


def test_metrics_file_is_consistent():
    import json
    m = json.loads(config.METRICS_PATH.read_text())
    assert m["dataset"]["group_overlap"] == 0
    for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro"):
        assert 0.0 <= m["test"][key] <= 1.0
    cm = m["test"]["confusion_matrix"]["matrix"]
    assert sum(map(sum, cm)) == m["dataset"]["test_samples"]


# ---------------------------------------------------------------- classifier
@pytest.mark.parametrize("text,expected", [
    ("plastic water bottle", "plastic"),
    ("newspaper", "paper"),
    ("banana peel", "organic"),
    ("glass jar", "glass"),
    ("old mobile phone", "electronic"),
    ("cardboard box", "paper"),
])
def test_core_examples(clf, text, expected):
    r = clf.predict(clean_text(text))
    assert r.category == expected
    assert r.confidence >= config.HIGH_CONFIDENCE


def test_probabilities_are_valid(clf):
    r = clf.predict("plastic bottle")
    assert abs(sum(p for _, p in r.ranking) - 1.0) < 1e-6
    assert [c for c, _ in r.ranking] != [] and len(r.ranking) == len(config.CATEGORIES)
    assert r.ranking == sorted(r.ranking, key=lambda x: -x[1])
    assert r.margin >= 0


def test_unknown_words_detected(clf):
    r = clf.predict("xyzzy flurbo")
    assert r.known_terms == []
    assert set(r.unknown_terms) == {"xyzzy", "flurbo"}


def test_explanation_terms_support_prediction(clf):
    r = clf.predict("glass jar")
    assert r.evidence and all(w > 0 for _, w in r.evidence)
    assert "glass" in [t for t, _ in r.evidence] or "jar" in [t for t, _ in r.evidence]


def test_top_terms_per_class(clf):
    top = clf.top_terms_per_class(5)
    assert set(top) == set(config.CATEGORIES)
    assert all(len(v) == 5 for v in top.values())
