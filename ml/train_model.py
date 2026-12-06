"""Train the ECOVIA AI waste classifier.

Pipeline: cleaned text -> TF-IDF (word 1-2 grams + character 3-5 grams)
          -> multinomial Logistic Regression.

Evaluation protocol (honest, leakage-free):
1. Every dataset row has an ``item_group`` (e.g. all phrasings of
   "plastic water bottle"). Splits are made by group, so the test set only
   contains *items* the model never saw during training.
2. 25 % of the groups are held out as a test set (stratified by category).
3. The regularisation strength C is tuned with grouped cross-validation on
   the training portion only.
4. The tuned model is scored once on the held-out test set.
5. Grouped 5-fold cross-validation over the full dataset gives a second,
   more stable estimate (mean +/- std).
6. The final model shipped with the app is refit on all data.

Usage:
    python -m ml.train_model                 # train on the curated dataset
    python -m ml.train_model --include-feedback   # also learn from user corrections
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_validate
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from agent.perception import clean_text, model_text  # noqa: E402

C_GRID = [1.0, 3.0, 10.0, 30.0]


def build_pipeline(C: float = 10.0, use_char_ngrams: bool = True) -> Pipeline:
    word = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True,
        token_pattern=r"(?u)\b[a-z][a-z0-9\-]+\b",
    )
    features = [("word", word)]
    if use_char_ngrams:
        features.append(
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True))
        )
    return Pipeline(
        [
            ("features", FeatureUnion(features)),
            ("clf", LogisticRegression(C=C, max_iter=5000, class_weight="balanced")),
        ]
    )


def load_dataset(path: Path = config.DATASET_PATH, include_feedback: bool = False,
                 db_path: Path | None = None) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"text", "category", "item_group"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    df = df.dropna(subset=["text", "category"]).copy()
    df["category"] = df["category"].str.strip().str.lower()
    unknown = set(df["category"]) - set(config.CATEGORIES)
    if unknown:
        raise ValueError(f"Dataset has categories not in config.CATEGORIES: {sorted(unknown)}")

    if include_feedback:
        from database import database as db

        fb = db.get_corrections(db_path)
        if fb:
            extra = pd.DataFrame(
                {
                    "text": [r["description"] for r in fb],
                    "category": [r["corrected_category"] for r in fb],
                    "item_group": [f"feedback_{r['id']}" for r in fb],
                }
            )
            extra = extra[extra["category"].isin(config.CATEGORIES)]
            df = pd.concat([df, extra], ignore_index=True)

    df["clean"] = df["text"].map(lambda t: model_text(clean_text(t)))
    df = df.drop_duplicates(subset=["clean"]).reset_index(drop=True)
    return df


def grouped_split(df: pd.DataFrame, test_size: float = config.TEST_SIZE,
                  seed: int = config.RANDOM_STATE):
    """Hold out roughly `test_size` of item groups, stratified by category."""
    n_splits = max(2, round(1 / test_size))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, test_idx = next(sgkf.split(df["clean"], df["category"], df["item_group"]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


def evaluate(model: Pipeline, X, y) -> dict:
    labels = list(config.CATEGORIES)
    pred = model.predict(X)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "precision_macro": round(float(p), 4),
        "recall_macro": round(float(r), 4),
        "f1_macro": round(float(f), 4),
        "per_class": classification_report(y, pred, labels=labels, output_dict=True, zero_division=0),
        "confusion_matrix": {"labels": labels,
                             "matrix": confusion_matrix(y, pred, labels=labels).tolist()},
        "misclassified": [
            {"text": t, "true": a, "predicted": b}
            for t, a, b in zip(X, y, pred) if a != b
        ],
    }


def train(include_feedback: bool = False, save: bool = True, verbose: bool = True,
          model_path: Path = config.MODEL_PATH, metrics_path: Path = config.METRICS_PATH,
          db_path: Path | None = None) -> dict:
    df = load_dataset(include_feedback=include_feedback, db_path=db_path)
    train_df, test_df = grouped_split(df)

    inner_cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=config.RANDOM_STATE)
    search = GridSearchCV(build_pipeline(), {"clf__C": C_GRID}, cv=inner_cv,
                          scoring="f1_macro", n_jobs=1)
    search.fit(train_df["clean"], train_df["category"], groups=train_df["item_group"])
    best_C = float(search.best_params_["clf__C"])

    test_metrics = evaluate(search.best_estimator_, list(test_df["clean"]), list(test_df["category"]))

    cv = StratifiedGroupKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    cv_res = cross_validate(build_pipeline(C=best_C), df["clean"], df["category"],
                            groups=df["item_group"], cv=cv,
                            scoring=["accuracy", "f1_macro"], n_jobs=1)

    final_model = build_pipeline(C=best_C).fit(df["clean"], df["category"])

    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "model": "TF-IDF (word 1-2 grams + char_wb 3-5 grams) + Logistic Regression",
        "best_C": best_C,
        "include_feedback": include_feedback,
        "dataset": {
            "total_samples": int(len(df)),
            "item_groups": int(df["item_group"].nunique()),
            "per_category": {k: int(v) for k, v in df["category"].value_counts().sort_index().items()},
            "train_samples": int(len(train_df)),
            "test_samples": int(len(test_df)),
            "train_groups": int(train_df["item_group"].nunique()),
            "test_groups": int(test_df["item_group"].nunique()),
            "group_overlap": len(set(train_df["item_group"]) & set(test_df["item_group"])),
        },
        "test": test_metrics,
        "cross_validation": {
            "folds": config.CV_FOLDS,
            "accuracy_mean": round(float(np.mean(cv_res["test_accuracy"])), 4),
            "accuracy_std": round(float(np.std(cv_res["test_accuracy"])), 4),
            "f1_macro_mean": round(float(np.mean(cv_res["test_f1_macro"])), 4),
            "f1_macro_std": round(float(np.std(cv_res["test_f1_macro"])), 4),
            "fold_accuracy": [round(float(a), 4) for a in cv_res["test_accuracy"]],
        },
    }

    if save:
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(final_model, model_path)
        Path(metrics_path).write_text(json.dumps(metrics, indent=2))

    if verbose:
        d, t, c = metrics["dataset"], metrics["test"], metrics["cross_validation"]
        print(f"Dataset: {d['total_samples']} samples in {d['item_groups']} item groups")
        print(f"Split  : {d['train_samples']} train / {d['test_samples']} test "
              f"(group overlap: {d['group_overlap']})")
        print(f"Best C : {best_C}")
        print(f"Held-out test  -> accuracy {t['accuracy']:.3f} | precision {t['precision_macro']:.3f} "
              f"| recall {t['recall_macro']:.3f} | F1 {t['f1_macro']:.3f}")
        print(f"{c['folds']}-fold grouped CV -> accuracy {c['accuracy_mean']:.3f} "
              f"+/- {c['accuracy_std']:.3f} | F1 {c['f1_macro_mean']:.3f} +/- {c['f1_macro_std']:.3f}")
        if t["misclassified"]:
            print("Misclassified test samples:")
            for m in t["misclassified"]:
                print(f"  - '{m['text']}': true={m['true']} predicted={m['predicted']}")
        if save:
            print(f"Model saved to {model_path}")
    return metrics


def train_final_model(model_path: Path = config.MODEL_PATH) -> Path:
    """Fast path used on first app launch (e.g. on Streamlit Community Cloud).

    Fits the final pipeline once with the C recorded in metrics.json, skipping the
    grid search and cross-validation. Takes about a second. The committed
    metrics.json is left untouched.
    """
    best_C = 10.0
    if config.METRICS_PATH.exists():
        best_C = float(json.loads(config.METRICS_PATH.read_text()).get("best_C", best_C))
    df = load_dataset()
    model = build_pipeline(C=best_C).fit(df["clean"], df["category"])
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    return Path(model_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the ECOVIA AI waste classifier")
    parser.add_argument("--include-feedback", action="store_true",
                        help="add user corrections stored in the SQLite database to the training data")
    args = parser.parse_args()
    train(include_feedback=args.include_feedback)


if __name__ == "__main__":
    main()
