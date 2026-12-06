<p align="center">
  <img src="assets/logo/ecovia_logo.svg" alt="ECOVIA AI" width="300">
</p>

<h3 align="center">An Intelligent AI Agent for Waste Classification, Segregation and Disposal Management</h3>

<p align="center">Python · scikit-learn · Streamlit · Plotly · SQLite</p>

---

## Overview

ECOVIA AI is a locally run intelligent agent that helps people decide what to do with an item of waste.
The user describes the item in plain language ("greasy pizza box", "old phone charger"). The agent then:

1. **perceives** the description (cleaning, keywords, material and condition cues),
2. **classifies** it with a TF-IDF + Logistic Regression model into one of five categories,
3. **reasons** about confidence, ambiguity, hazards, contamination and its own memory,
4. **decides** whether it is confident, uncertain, needs clarification, or must give special-handling advice,
5. **acts** by producing practical disposal guidance from a configurable knowledge base,
6. **evaluates** and explains its own decision, and asks for feedback when unsure,
7. **remembers** the interaction in SQLite and reuses user corrections.

Every step is visible in an **agent activity log**.

## Problem statement

People often do not know which bin an item belongs in. Contaminated or hazardous items in the wrong stream
damage recycling batches, injure waste workers (sharps, broken glass) and cause fires (lithium batteries).
Static lookup lists do not handle free-text descriptions, ambiguous items, contamination or local variation.
They also never say "I'm not sure". ECOVIA AI addresses this with an explainable agent that combines machine
learning with explicit safety rules and is honest about uncertainty.

## Features

| Area | What it does |
|---|---|
| Waste Analyzer | Free-text input, example items, loading state, category, confidence meter, disposal method, preparation steps, safety precautions, environmental benefit, explanation, class-probability chart, full activity log |
| Reasoning | Confidence and margin thresholds, vocabulary-coverage check, consistency with materials the user names, composite-material detection, out-of-scope materials (metal, textiles, ceramics, rubber, furniture) |
| Safety layer | Rule-based detection of batteries, chemicals, medical waste/sharps, mercury lamps, broken glass, non-container glass, food contamination, plastic-lined paper, soft plastics and polystyrene. Hazards override generic advice. |
| Clarification | Low-evidence inputs get targeted questions plus a "re-analyze with this detail" flow, instead of a guess |
| Memory | SQLite history of every interaction (input, prediction, confidence, decision, advice, trace, timestamp, feedback) |
| Feedback loop | Confirm or correct each result. Corrections are recalled for identical descriptions and can be added to training (`--include-feedback`) |
| History | Search, category and status filters, record detail with reasoning trace, delete selected, clear all (with confirmation), CSV export |
| Dashboard & Analytics | KPIs, category distribution, recent items, decision breakdown, daily trend, recyclability, confidence distribution, user-confirmed accuracy, clearly labelled assumption-based weight estimate, model evaluation (confusion matrix, per-class scores, misclassified examples) |

## Architecture

```
            ┌────────────────────────── Streamlit UI (app.py + pages/) ──────────────────────────┐
            │  Dashboard · Waste Analyzer · History · Analytics · About                         │
            └───────────────────────────────────────┬────────────────────────────────────────────┘
                                                    │ text
┌─────────────────────────────── EcoviaAgent (agent/agent.py) ─────────────────────────────────┐
│ PERCEIVE ──► CLASSIFY ──► REASON ──► DECIDE ──► ACT ──► EVALUATE ──► REMEMBER                 │
│ perception   classifier   reasoning  reasoning  recommend- evaluation  memory                  │
│ .py          .py (ML)     + safety   .py        ations.py  .py         .py ──► database/ (SQLite)│
└──────────────────┬─────────────────────┬───────────────────┬──────────────────────────────────┘
                   │                     │                   │
     ml/model/waste_classifier.joblib    knowledge/safety_rules.json   knowledge/disposal_rules.json
     (TF-IDF + Logistic Regression)      knowledge/out_of_scope.json   (configurable guidance)
```

**Main design decision:** the ML model only answers *"what material is this?"*. Safety (batteries,
chemicals, medical waste, sharp glass, contamination) is decided by explicit, auditable rules, so a hazard
warning never depends on a statistical guess from a small dataset.

## Project structure

```
ecovia-ai/
├── app.py                  # Streamlit entry point and navigation
├── config.py               # paths, categories, thresholds, brand colours
├── agent/
│   ├── agent.py            # orchestrates the 7-step agent cycle + activity log
│   ├── perception.py       # PERCEIVE: cleaning, keywords, material/condition cues
│   ├── classifier.py       # CLASSIFY: loads the model, probabilities, word-level explanations
│   ├── reasoning.py        # REASON/DECIDE: thresholds, consistency, memory, scope
│   ├── safety.py           # rule-based hazard detection
│   ├── recommendations.py  # ACT: disposal guidance from the knowledge base
│   ├── evaluation.py       # EVALUATE: confidence band, explanation, feedback request
│   └── memory.py           # REMEMBER: persistence, recall, statistics
├── knowledge/              # configurable rules (JSON): disposal, safety, out-of-scope materials
├── ml/
│   ├── train_model.py      # training with grouped split, grid search, CV
│   ├── evaluate_model.py   # baseline comparison + agent scenarios -> docs/evaluation_report.md
│   └── model/              # metrics.json (committed) + waste_classifier.joblib (generated)
├── database/               # schema.sql + data-access layer
├── dataset/waste_dataset.csv
├── pages/                  # dashboard, analyzer, history, analytics, about
├── ui/                     # theme CSS, components, cached state
├── assets/logo/            # Eco Orbit logo (SVG) and favicon
├── tests/                  # pytest: classifier, agent, database, Streamlit AppTest UI tests
└── docs/                   # academic report, evaluation report, demo script, screenshots
```

## Technology stack

Python 3.11+ (tested on 3.13) · scikit-learn (TF-IDF, Logistic Regression, grouped CV) · Pandas · NumPy ·
Streamlit (multipage navigation, custom theme + CSS) · Plotly · SQLite · Joblib · pytest.
No paid APIs or internet services are needed. The Inter web font is loaded from Google Fonts when online,
and the app falls back to the system font when offline.

## Installation

```bash
git clone https://github.com/pkmohamedziyadh/ecovia-ai.git
cd ecovia-ai
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt   # app + pytest (use requirements.txt for the app only)
```

## Running the application

```bash
python -m ml.train_model         # optional: the app trains automatically on first launch
streamlit run app.py
```

Open http://localhost:8501. On the Dashboard, **Run sample items** runs the real agent on 12 sample
descriptions, so the dashboard and analytics have data to show.

Other commands:

```bash
python -m ml.evaluate_model                 # baseline comparison + scenario table -> docs/evaluation_report.md
python -m ml.train_model --include-feedback # retrain including user corrections from the database
```

## Deploying on Streamlit Community Cloud

1. Sign in at https://share.streamlit.io with GitHub and click **Create app → Deploy a public app from GitHub**.
2. Repository `pkmohamedziyadh/ecovia-ai`, branch `main`, main file `app.py`.
3. Under **Advanced settings**, choose Python 3.12 or 3.13. No secrets are needed.
4. Click **Deploy**. On first launch the app fits the model from the dataset (a few seconds) using the
   evaluated settings in `ml/model/metrics.json`.

Note: Streamlit Cloud storage is temporary, so the SQLite history resets whenever the app restarts or goes to
sleep. Run the app locally if you need history to persist.

## Dataset

`dataset/waste_dataset.csv` has 465 descriptions across five categories (plastic 98, paper 95, e-waste 95,
organic 93, glass 84). They are grouped into 156 **item groups** (different phrasings of the same item).

- **Source:** written manually for this project. It is a **synthetic, curated dataset**, not real-world user
  data, and it was not collected from any external source.
- **Why item groups:** splitting by group keeps paraphrases of the same item out of both train and test, so
  test scores measure performance on *unseen item types*.
- **Expanding it:** add rows (`text,category,item_group`) and retrain. To add a new category, also add an entry
  to `config.CATEGORIES` and `knowledge/disposal_rules.json`.

## Results (from `ml/model/metrics.json`, produced by running the training script)

| Evaluation | Accuracy | Macro F1 |
|---|---|---|
| Held-out test set (117 samples, 39 unseen item groups) | 0.889 | 0.890 |
| Grouped 5-fold cross-validation | 0.852 ± 0.035 | 0.854 ± 0.037 |
| Baseline: majority class (grouped CV) | 0.198 | 0.066 |
| Baseline: TF-IDF words + Naive Bayes (grouped CV) | 0.735 | 0.743 |
| TF-IDF words only + Logistic Regression (grouped CV) | 0.826 | 0.829 |

Full details, the confusion matrix and the agent scenario table are in
[`docs/evaluation_report.md`](docs/evaluation_report.md). These scores apply to this small curated dataset.
Real-world accuracy is expected to be lower.

## Testing

```bash
python -m pytest -q
```

66 automated tests cover perception, dataset integrity and leakage, the classifier, every required scenario
(plastic bottle, newspaper, banana peel, glass jar, old phone, cardboard box, food-contaminated paper, used
battery, unknown material, ambiguous description), hazards, unsupported materials, memory recall of
corrections, database operations (including SQL-injection and LIKE-wildcard safety) and statistics. They also
include Streamlit `AppTest` UI tests that render every page and drive the analyzer, clarification, feedback
and history flows.

## Screenshots

| Dashboard | Analyzer (hazard) |
|---|---|
| ![Dashboard](docs/screenshots/dashboard.png) | ![Analyzer](docs/screenshots/analyzer_hazard.png) |
| **Agent activity log** | **Clarification instead of guessing** |
| ![Log](docs/screenshots/activity_log.png) | ![Clarify](docs/screenshots/clarification.png) |
| **History** | **Model evaluation** |
| ![History](docs/screenshots/history.png) | ![Model](docs/screenshots/model_evaluation.png) |

## Limitations

- Text only: no image recognition.
- Small, synthetic dataset: vocabulary gaps cause most errors (e.g. "coffee grounds" vs "coffee machine").
- Disposal guidance is generic and not tied to a municipality. Users must follow local rules.
- Safety rules are keyword-based. They are deliberately cautious but cannot cover every phrasing.
- Single local user, with no authentication.
- Only five material categories. Metal, textiles, ceramics, rubber and furniture are detected and reported as
  out of scope rather than classified.

## Future scope

Image classification with a CNN trained on a public dataset such as TrashNet, region-specific rule profiles
selected by postcode, a larger crowd-sourced dataset with active learning from feedback, more categories
(metal, textiles, hazardous), multilingual input, and a mobile front end with barcode lookup.

## Documentation

- [`docs/report/ECOVIA_AI_Project_Report.pdf`](docs/report/ECOVIA_AI_Project_Report.pdf): project report (also as .docx)
- [`docs/ACADEMIC_REPORT.md`](docs/ACADEMIC_REPORT.md): academic report in Markdown
- [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md): presentation walkthrough and viva preparation
- [`docs/evaluation_report.md`](docs/evaluation_report.md): generated evaluation results
