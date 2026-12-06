"""CLASSIFY: wraps the trained TF-IDF + Logistic Regression pipeline."""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

import config
from agent.perception import model_text

_lock = threading.Lock()


@dataclass
class ClassificationResult:
    ranking: list[tuple[str, float]]          # (category, probability), best first
    known_terms: list[str]                    # input words present in the model vocabulary
    unknown_terms: list[str]                  # content words the model has never seen
    evidence: list[tuple[str, float]] = field(default_factory=list)  # (term, contribution)
    model_input: str = ""

    @property
    def category(self) -> str:
        return self.ranking[0][0]

    @property
    def confidence(self) -> float:
        return self.ranking[0][1]

    @property
    def runner_up(self) -> tuple[str, float]:
        return self.ranking[1] if len(self.ranking) > 1 else ("", 0.0)

    @property
    def margin(self) -> float:
        return self.confidence - self.runner_up[1]

    @property
    def probabilities(self) -> dict[str, float]:
        return dict(self.ranking)


class WasteClassifier:
    """Loads the serialized pipeline (training it first if it does not exist)."""

    def __init__(self, model_path: Path = config.MODEL_PATH, auto_train: bool = True):
        self.model_path = Path(model_path)
        with _lock:
            if not self.model_path.exists():
                if not auto_train:
                    raise FileNotFoundError(f"No trained model at {self.model_path}")
                from ml.train_model import train, train_final_model

                if config.METRICS_PATH.exists():
                    train_final_model(self.model_path)  # fast: reuse the evaluated C
                else:
                    train(save=True, verbose=False, model_path=self.model_path,
                          metrics_path=self.model_path.parent / "metrics.json")
            self.pipeline = joblib.load(self.model_path)

        union = self.pipeline.named_steps["features"]
        self.word_vectorizer = dict(union.transformer_list)["word"]
        self.clf = self.pipeline.named_steps["clf"]
        self.classes: list[str] = list(self.clf.classes_)
        self.vocabulary: dict[str, int] = self.word_vectorizer.vocabulary_
        # offset of the word block inside the FeatureUnion output
        self._word_dim = len(self.vocabulary)

    # ------------------------------------------------------------------
    def known_terms(self, text: str) -> tuple[list[str], list[str]]:
        analyzer = self.word_vectorizer.build_analyzer()
        unigrams = [t for t in analyzer(text) if " " not in t]
        known = sorted({t for t in unigrams if t in self.vocabulary})
        unknown = sorted({t for t in unigrams
                          if t not in self.vocabulary and t not in ENGLISH_STOP_WORDS})
        return known, unknown

    def explain(self, text: str, category: str, top_k: int = 5) -> list[tuple[str, float]]:
        """Word-level contributions (tf-idf weight x coefficient) towards `category`."""
        X = self.pipeline.named_steps["features"].transform([text])
        row = X.tocsr()[0]
        class_idx = self.classes.index(category)
        coefs = self.clf.coef_[class_idx]
        inv_vocab = {i: t for t, i in self.vocabulary.items()}
        contributions = []
        for idx, val in zip(row.indices, row.data):
            if idx < self._word_dim:
                contributions.append((inv_vocab[idx], float(val * coefs[idx])))
        contributions.sort(key=lambda x: x[1], reverse=True)
        return [(t, round(c, 4)) for t, c in contributions[:top_k] if c > 0]

    def predict(self, cleaned_text: str) -> ClassificationResult:
        text = model_text(cleaned_text)
        proba = self.pipeline.predict_proba([text])[0]
        order = np.argsort(proba)[::-1]
        ranking = [(self.classes[i], float(proba[i])) for i in order]
        known, unknown = self.known_terms(text)
        evidence = self.explain(text, ranking[0][0])
        return ClassificationResult(ranking=ranking, known_terms=known, unknown_terms=unknown,
                                    evidence=evidence, model_input=text)

    def top_terms_per_class(self, k: int = 8) -> dict[str, list[tuple[str, float]]]:
        """Most indicative word features per class (for the About page)."""
        inv_vocab = {i: t for t, i in self.vocabulary.items()}
        out = {}
        for ci, cls in enumerate(self.classes):
            coefs = self.clf.coef_[ci][: self._word_dim]
            idx = np.argsort(coefs)[::-1][:k]
            out[cls] = [(inv_vocab[i], round(float(coefs[i]), 3)) for i in idx]
        return out
