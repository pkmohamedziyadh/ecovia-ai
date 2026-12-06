"""Evaluate the ECOVIA AI classifier and agent, and write a Markdown report.

1. Compares the chosen pipeline with simpler baselines using the same grouped
   5-fold cross-validation (so the comparison is fair and leakage-free).
2. Runs the full agent on the assignment's test scenarios and records what it
   actually decided.

Usage:  python -m ml.evaluate_model        (writes docs/evaluation_report.md)
"""
from __future__ import annotations

import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from ml.train_model import build_pipeline, load_dataset  # noqa: E402

REPORT_PATH = config.BASE_DIR / "docs" / "evaluation_report.md"

SCENARIOS = [
    ("Plastic water bottle", "plastic"),
    ("Newspaper", "paper"),
    ("Banana peel", "organic"),
    ("Glass jar", "glass"),
    ("Old mobile phone", "electronic"),
    ("Cardboard box", "paper"),
    ("Food-contaminated paper", "paper (not recyclable)"),
    ("Used battery", "hazard"),
    ("Xyzzy flurbo material", "clarify"),
    ("Some stuff from the kitchen", "clarify / uncertain"),
    ("Broken mirror", "glass (not bottle bank)"),
    ("Half empty bottle of bleach", "hazard"),
    ("Empty aluminium soda can", "unsupported"),
    ("Paper coffee cup", "paper (lined, not standard)"),
]


def compare_models() -> list[dict]:
    df = load_dataset()
    best_C = 10.0
    if config.METRICS_PATH.exists():
        best_C = json.loads(config.METRICS_PATH.read_text()).get("best_C", best_C)
    candidates = {
        "Majority-class baseline": DummyClassifier(strategy="most_frequent"),
        "TF-IDF (words) + Multinomial Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)),
            ("nb", MultinomialNB(alpha=0.3))]),
        "TF-IDF (words) + Logistic Regression": build_pipeline(C=best_C, use_char_ngrams=False),
        "TF-IDF (words + char n-grams) + Logistic Regression [selected]": build_pipeline(C=best_C),
    }
    cv = StratifiedGroupKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    rows = []
    for name, model in candidates.items():
        res = cross_validate(model, df["clean"], df["category"], groups=df["item_group"], cv=cv,
                             scoring=["accuracy", "f1_macro"], n_jobs=1)
        rows.append({
            "model": name,
            "accuracy": float(np.mean(res["test_accuracy"])),
            "accuracy_std": float(np.std(res["test_accuracy"])),
            "f1": float(np.mean(res["test_f1_macro"])),
            "f1_std": float(np.std(res["test_f1_macro"])),
        })
    return rows


def run_scenarios() -> list[dict]:
    from agent.agent import EcoviaAgent

    with tempfile.TemporaryDirectory() as tmp:
        agent = EcoviaAgent(db_path=Path(tmp) / "eval.db")
        out = []
        for text, expected in SCENARIOS:
            r = agent.run(text, remember=False)
            out.append({
                "input": text, "expected": expected, "status": r.status,
                "category": r.category or "-",
                "confidence": r.classification.confidence if r.classification else None,
                "flags": ", ".join(f.id for f in r.decision.safety_flags) or "-",
                "recyclable": (r.recommendation.recyclable_label
                               if r.category or r.status == "hazard" else "-"),
            })
        return out


def write_report(models: list[dict], scenarios: list[dict]) -> str:
    m = json.loads(config.METRICS_PATH.read_text()) if config.METRICS_PATH.exists() else None
    lines = ["# ECOVIA AI - Evaluation report", "",
             f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} by `python -m ml.evaluate_model`. "
             "All numbers below were produced by running the code; none were entered by hand.", ""]
    if m:
        d, t, c = m["dataset"], m["test"], m["cross_validation"]
        lines += [
            "## 1. Dataset", "",
            f"- {d['total_samples']} manually written (synthetic) descriptions in {d['item_groups']} item groups.",
            "- Per category: " + ", ".join(f"{k} {v}" for k, v in d["per_category"].items()) + ".",
            f"- Held-out split by item group: {d['train_samples']} train / {d['test_samples']} test samples "
            f"({d['train_groups']} / {d['test_groups']} groups, overlap {d['group_overlap']}).", "",
            "## 2. Held-out test set (selected model)", "",
            f"Model: {m['model']}, C = {m['best_C']} (chosen by grouped CV on the training split).", "",
            "| Metric | Score |", "|---|---|",
            f"| Accuracy | {t['accuracy']:.3f} |",
            f"| Precision (macro) | {t['precision_macro']:.3f} |",
            f"| Recall (macro) | {t['recall_macro']:.3f} |",
            f"| F1 (macro) | {t['f1_macro']:.3f} |", "",
            "| Category | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
        for cat in config.CATEGORIES:
            pc = t["per_class"].get(cat)
            if pc:
                lines.append(f"| {cat} | {pc['precision']:.2f} | {pc['recall']:.2f} | {pc['f1-score']:.2f} | {int(pc['support'])} |")
        labels = t["confusion_matrix"]["labels"]
        lines += ["", "Confusion matrix (rows = true, columns = predicted):", "",
                  "| | " + " | ".join(labels) + " |", "|---" * (len(labels) + 1) + "|"]
        for lab, row in zip(labels, t["confusion_matrix"]["matrix"]):
            lines.append(f"| **{lab}** | " + " | ".join(map(str, row)) + " |")
        lines += ["", f"Grouped {c['folds']}-fold cross-validation on the full dataset: accuracy "
                  f"{c['accuracy_mean']:.3f} ± {c['accuracy_std']:.3f}, macro F1 {c['f1_macro_mean']:.3f} ± "
                  f"{c['f1_macro_std']:.3f}.", ""]
        if t["misclassified"]:
            lines += ["Misclassified held-out samples (model input after cleaning):", ""]
            lines += [f"- `{x['text']}`: true **{x['true']}**, predicted **{x['predicted']}**" for x in t["misclassified"]]
            lines.append("")

    lines += ["## 3. Model comparison (grouped 5-fold CV, same folds)", "",
              "| Model | Accuracy | Macro F1 |", "|---|---|---|"]
    lines += [f"| {r['model']} | {r['accuracy']:.3f} ± {r['accuracy_std']:.3f} | {r['f1']:.3f} ± {r['f1_std']:.3f} |"
              for r in models]
    lines += ["", "## 4. Agent scenario tests", "",
              "The complete agent (perception, classifier, reasoning, safety rules, recommendations) on the "
              "assignment's test cases:", "",
              "| Input | Expected behaviour | Status | Category | Confidence | Safety flags | Recyclability |",
              "|---|---|---|---|---|---|---|"]
    for s in scenarios:
        conf = f"{s['confidence']:.0%}" if s["confidence"] is not None else "-"
        lines.append(f"| {s['input']} | {s['expected']} | {s['status']} | {s['category']} | {conf} | "
                     f"{s['flags']} | {s['recyclable']} |")
    lines += ["", "## 5. Interpretation and limitations", "",
              "- Test items are unseen *item types*, which is harder (and more honest) than a random row split "
              "where paraphrases of the same item leak into the test set.",
              "- The data is small and written by the developer, so these scores describe performance on similar "
              "phrasing. Real-world user input is likely to score lower.",
              "- Errors mostly come from vocabulary gaps (e.g. items whose words never appear in training). The "
              "agent mitigates this with confidence thresholds, vocabulary coverage checks and clarification "
              "questions rather than guessing.", ""]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines))
    return "\n".join(lines)


def main() -> None:
    models = compare_models()
    for r in models:
        print(f"{r['model']:<66} acc {r['accuracy']:.3f} ± {r['accuracy_std']:.3f}  F1 {r['f1']:.3f}")
    scenarios = run_scenarios()
    for s in scenarios:
        print(f"{s['input']:<30} -> {s['status']:<11} {s['category']:<10} {s['flags']}")
    write_report(models, scenarios)
    print(f"Report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
