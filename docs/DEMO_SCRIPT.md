# ECOVIA AI: Presentation demo and viva preparation

## Before the presentation (5 minutes)

```bash
source .venv/bin/activate
python -m pytest -q            # show the tests pass (66 tests)
python -m ml.train_model       # show the real training output and metrics
streamlit run app.py
```

Start from an empty history (History → **Clear all**) so the dashboard empty state can be shown.

## Demo flow (about 8–10 minutes)

| # | Page / action | What to say |
|---|---|---|
| 1 | **Dashboard** (empty) | "This is ECOVIA AI. History is empty, so we see a designed empty state." |
| 2 | **Analyzer** → "Plastic water bottle" | "The agent is confident (98 %). It recommends the dry recycling bin and explains why soft plastics differ." Open **Why this result**: show the probability chart and the most influential words. |
| 3 | **Agent activity log** tab | "Every run follows PERCEIVE → CLASSIFY → REASON → DECIDE → ACT → EVALUATE → REMEMBER, with timings." |
| 4 | "Greasy pizza box" | "The model says paper, but the contamination rule fires, so it's *not* standard recycling: tear off clean parts, compost or bin greasy parts." |
| 5 | "Used battery" | "Safety first: a critical rule overrides recycling advice and sends it to a battery collection point." |
| 6 | "Half empty bottle of bleach" | "The model is unsure of the material (32 %), so it doesn't guess a category, but the chemical rule still gives hazardous-waste advice." |
| 7 | "xyzzy flurbo" or "some stuff from the kitchen" | "It recognises it doesn't know and asks questions." Type "it's a plastic shampoo bottle" → **Re-analyze**. |
| 8 | "Empty aluminium soda can" | "Metal isn't one of the five categories, so it says so honestly instead of forcing a category." |
| 9 | Feedback | Analyse "tetra brick thing" → **No, correct it** → Paper → Save. Analyse it again: "The agent now applies my earlier correction from memory." Show the REASON step. |
| 10 | **Dashboard** → Run sample items | Real agent runs on 12 items. KPIs, donut and recent list appear. |
| 11 | **History** | Search "pizza", filter by category, select a row to show the stored reasoning trace, export CSV, delete a row. |
| 12 | **Analytics** | Charts. Point out the weight figure is labelled an **estimate** with editable assumptions. **Model evaluation** tab: confusion matrix, per-class scores, misclassified examples. |
| 13 | **About** | Architecture, agent concepts, "what the model learned", dataset limitations. |

## Likely viva questions and short answers

**Why is this an *agent* and not just a classifier?**
It runs a full sense–think–act loop with an internal state. It perceives input, uses a model and rules to
reason, decides between several actions (answer, warn, ask, decline), acts, evaluates itself, and remembers
corrections that change future decisions.

**What type of agent is it?**
A goal-based agent with a learning component. The goal is safe, correct disposal. It has a model-based
internal state (memory) and a feedback loop that can retrain the model.

**Why TF-IDF + Logistic Regression instead of deep learning or an LLM?**
The dataset is small. LR is fast, runs locally with no paid API, gives probabilities for the confidence
logic, and its coefficients make the decisions explainable. In our grouped cross-validation it beat Naive
Bayes (0.852 vs 0.735 accuracy).

**What are character n-grams for?**
They capture parts of words, so the model copes better with plurals, compounds and small spelling variations
it never saw. Adding them improved CV accuracy from 0.826 to 0.852.

**How did you avoid data leakage?**
Each item has an `item_group`. Splits keep all phrasings of an item on the same side, so the test set has
only unseen item types (group overlap = 0). C was tuned on the training split only.

**Why are hazards handled by rules instead of ML?**
Safety mistakes are costly and the dataset is small. Rules are auditable and deterministic. The model
decides the material, and the rules decide whether it is safe.

**How does the agent decide to ask for clarification?**
It asks when no input word is in the model's vocabulary, when the top probability is below 40 %, or, for
uncertain results, when it is between 40 % and 60 % or less than 15 points ahead of the runner-up.

**Is 88.9 % accuracy real?**
It is measured on a held-out set of unseen item types from our own curated dataset. Real-world accuracy
would likely be lower because the data is synthetic and small. We state this in the app and the report.

**How does memory change behaviour?**
If a user corrects a description, the same description later uses the correction (source = memory).
Corrections can also be added to training with `--include-feedback`.

**How would you add a sixth category, e.g. metal?**
Add labelled rows, add the category in `config.CATEGORIES` and `knowledge/disposal_rules.json`, remove
metal from `out_of_scope.json`, then retrain. No agent code changes are needed.

**What are the main limitations?**
A small synthetic dataset, text-only input, generic rules that are not tied to a municipality,
keyword-based safety rules, and uncalibrated probabilities.
