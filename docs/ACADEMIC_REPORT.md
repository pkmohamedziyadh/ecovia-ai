# ECOVIA AI
## An Intelligent AI Agent for Waste Classification, Segregation and Disposal Management

**Category:** Artificial Intelligence / Intelligent Agents / Machine Learning

> All results in this report were produced by running the code in this repository
> (`python -m ml.train_model`, `python -m ml.evaluate_model`, `python -m pytest`). Re-running the scripts
> regenerates them. Fill in your name, register number, guide and institution on the title page before
> submission.

---

## 1. Abstract

Incorrect waste segregation contaminates recycling streams and creates safety hazards. Hazardous items in
general waste are a particular problem. This project presents **ECOVIA AI**, an intelligent agent that takes
a free-text description of a waste item, classifies it into one of five categories (plastic, paper, organic,
glass, electronic), checks it for hazards and contamination, and recommends an appropriate, explained
disposal method. The agent follows an explicit **perceive → classify → reason → decide → act → evaluate →
remember** cycle. Classification uses TF-IDF features (word 1–2-grams and character 3–5-grams) with a
multinomial Logistic Regression model trained on a manually curated dataset of 465 descriptions. A rule-based
safety layer overrides generic advice for batteries, chemicals, medical waste, mercury lamps and broken glass.
The agent measures its own confidence, asks clarifying questions when evidence is weak, stores every
interaction in SQLite and reuses user corrections. On a held-out test set made only of item types unseen in
training, the model reached 88.9 % accuracy and a macro F1 of 0.890. Grouped 5-fold cross-validation gave
85.2 % ± 3.5 %. The system is delivered as a locally run Streamlit application with dashboard, analyzer,
history, analytics and documentation pages.

## 2. Introduction

Household waste management depends on individuals putting items in the correct stream. The World Bank
estimated that the world generated 2.01 billion tonnes of municipal solid waste in 2016, and projected this
to reach 3.40 billion tonnes by 2050 [4]. Electronic waste is an especially difficult stream: the Global
E-waste Monitor 2020 reported 53.6 million tonnes generated in 2019, of which only 17.4 % was documented as
properly collected and recycled [5].

At the point of disposal, the decision is made by a person who often lacks the necessary knowledge. An
intelligent assistant that understands everyday descriptions, explains its decisions and is honest about
uncertainty can support better segregation. This project applies intelligent-agent concepts [1] and classical
text classification [2], [3], [7] to build such an assistant.

## 3. Problem statement

Given a short natural-language description of a waste item, determine:

1. its material category,
2. whether it is hazardous, contaminated or otherwise unsuitable for standard recycling,
3. the safest suitable disposal action, with preparation steps and precautions,

and do so transparently. The agent must explain its reasoning, express confidence and ask for clarification
rather than guess when the evidence is insufficient. Recycling rules differ between municipalities, so the
guidance must be configurable and must point users to their local rules.

## 4. Objectives

1. Accept and pre-process free-text waste descriptions (perception).
2. Train and evaluate a TF-IDF + Logistic Regression classifier with a leakage-free protocol.
3. Implement a reasoning engine that uses confidence, margin, vocabulary coverage, explicit material cues,
   memory and safety rules.
4. Produce practical, configurable disposal recommendations with safety precautions.
5. Persist all interactions and user feedback in SQLite, and reuse corrections.
6. Make every decision explainable through an activity log and word-level evidence.
7. Provide a polished, usable interface with history, statistics and analytics.
8. Test the system thoroughly and document its limitations honestly.

## 5. Existing system

- **Printed or web lookup lists** published by councils: accurate for listed items, but they need exact item
  names, do not handle free text or contamination, and do not explain decisions.
- **Bin labels and symbols:** quick, but limited. Resin codes and material symbols are often misunderstood.
- **General-purpose chatbots:** flexible, but they may give confident answers without stating uncertainty,
  need internet access or paid APIs, and keep no structured memory of the user's items.
- **Image-based research systems,** for example CNNs trained on the TrashNet dataset [9]: promising, but they
  need large labelled image sets and controlled photos, and they classify material only, without disposal
  reasoning or safety handling.

**Drawbacks:** no handling of uncertainty, no hazard prioritisation, little or no explanation, no learning from
the user, and recycling rules presented as if they were universal.

## 6. Proposed system

ECOVIA AI is a goal-based intelligent agent with a learned component and an explicit knowledge base:

- Machine learning (TF-IDF + Logistic Regression) estimates the **material**.
- Explicit rules (JSON knowledge base) handle **safety**, contamination and out-of-scope materials.
- A reasoning engine combines both with **memory** and decides a status: *confident*, *uncertain*,
  *clarify*, *hazard*, *unsupported* or *invalid*.
- Recommendations come from a configurable file and always include a local-rules notice.
- All interactions are stored. User corrections are recalled and can retrain the model.

**Advantages:** works offline with no paid services, explains its decisions, says when it is unsure, puts
safety first, is easy to extend (new rows, categories or rules) and is fully testable.

## 7. System architecture

```
User ─► Streamlit UI (app.py, pages/)
          │
          ▼
     EcoviaAgent.run(text)            agent/agent.py
       1 PERCEIVE   perception.py     clean text, tokens, material & condition cues, validation
       2 CLASSIFY   classifier.py     TF-IDF ► Logistic Regression ► class probabilities
       3 REASON     reasoning.py      thresholds, margin, vocabulary coverage, cue consistency,
                    safety.py         out-of-scope check, memory recall, safety rules
       4 DECIDE     reasoning.py      status + final category + clarification questions
       5 ACT        recommendations.py disposal method, preparation, precautions, benefits
       6 EVALUATE   evaluation.py     confidence band, explanation, feedback request
       7 REMEMBER   memory.py ► database/database.py ► SQLite (data/ecovia.db)
          │
          ▼
     Result + activity log rendered in the UI
```

| Layer | Components |
|---|---|
| Presentation | `app.py`, `pages/*.py`, `ui/` (theme, components, cached agent) |
| Agent | `agent/*.py` |
| Knowledge | `knowledge/disposal_rules.json`, `safety_rules.json`, `out_of_scope.json` |
| Machine learning | `ml/train_model.py`, `ml/evaluate_model.py`, `ml/model/` |
| Persistence | `database/schema.sql`, `database/database.py` |

## 8. AI agent architecture

### 8.1 PEAS description

| Element | ECOVIA AI |
|---|---|
| **Performance measure** | correct category, safe disposal advice (never unsafe), appropriate requests for clarification, user-confirmed accuracy |
| **Environment** | a household user describing waste items, plus the local disposal context |
| **Actuators** | on-screen classification, disposal recommendation, safety warnings, clarification questions, memory writes |
| **Sensors** | the text description typed by the user, user feedback, stored memory |

### 8.2 Environment properties

Partially observable (only a text description is available), stochastic (the same item can be described in
many ways), episodic (each item is an independent decision, although memory carries information across
episodes), static during a decision, discrete actions, single agent.

### 8.3 Agent type

ECOVIA AI is a **goal-based agent with learning elements**. Its goal is to route the item to the safest
correct disposal path. It uses a learned model for perception of the material, explicit condition-action
rules for safety, an internal state (memory of past corrections), and a performance element plus a feedback
loop that can update the model.

### 8.4 Mapping to agent concepts

| Concept | Implementation |
|---|---|
| Perception | `perception.perceive()` validates input, cleans text, extracts content words, material cues (e.g. "glass") and condition cues (e.g. "broken", "greasy") |
| Actions | display category and advice, warn, ask questions, store memory |
| Decision-making | `ReasoningEngine.decide()` combines model confidence (≥ 0.60 = high, < 0.40 = clarify), margin over the runner-up (≥ 0.15), vocabulary coverage, consistency with materials the user names, out-of-scope detection, memory and safety rules |
| Goal-oriented behaviour | safety rules override generic recycling advice. When unsure, the agent asks instead of guessing, because a wrong item can contaminate a whole batch |
| Feedback and evaluation | `evaluation.evaluate()` grades confidence and explains the result. Users confirm or correct each result, and the correction is stored |
| Memory | SQLite history. `recall_correction()` re-applies a user's earlier correction for the same description. `train_model --include-feedback` learns from corrections |

## 9. Methodology

1. **Requirement analysis:** categories, hazards and user-facing outputs taken from the brief.
2. **Dataset construction:** 465 hand-written descriptions with natural variation in wording (for example
   "empty plastic water bottle", "clear plastic mineral water bottle crushed flat"). Each row has an
   `item_group` so that paraphrases of one item stay together.
3. **Pre-processing:** lower-casing, punctuation removal and whitespace normalisation. Condition words such as
   "old", "used" and "broken" are removed from the model input, because an early evaluation showed they acted
   as spurious shortcuts: "old" was predicting e-waste. These words are still used by the safety and
   reasoning layers.
4. **Feature extraction:** TF-IDF over word unigrams and bigrams (English stop words removed) combined with
   character 3–5-grams (`char_wb`), with sublinear term frequency.
5. **Model training and selection:** multinomial Logistic Regression with balanced class weights. The
   regularisation parameter C ∈ {1, 3, 10, 30} is chosen by grouped 4-fold CV on the training split only.
6. **Evaluation:** a stratified, grouped hold-out test set (25 % of item groups, zero overlap), grouped 5-fold
   CV over the whole dataset, a comparison with baselines on identical folds, and scenario tests of the full
   agent.
7. **Agent design:** reasoning thresholds, safety rules and the recommendation knowledge base.
8. **Implementation** of the UI and persistence, followed by **testing** (unit, integration and UI) and
   iterative fixes.

**Dataset iteration (disclosed):** the first version had 359 rows in 120 groups. The first evaluation showed
vocabulary-coverage errors, so 36 new item groups (106 rows) were added covering broader vocabulary. The
reported numbers are for the final dataset, with the same random seed and protocol.

## 10. Algorithms used

### 10.1 TF-IDF

For term *t* in document *d*: `tfidf(t, d) = (1 + log tf(t, d)) × idf(t)`, with the smoothed
`idf(t) = ln((1 + n) / (1 + df(t))) + 1`. Each vector is L2-normalised [3], [7]. Word and character blocks
are concatenated with scikit-learn's `FeatureUnion` [2].

### 10.2 Multinomial Logistic Regression

For K classes, `P(y = k | x) = exp(w_k · x + b_k) / Σ_j exp(w_j · x + b_j)` (softmax). The weights minimise
the regularised cross-entropy `Σ_i −log P(y_i | x_i) + (1 / 2C) Σ_k ||w_k||²`, solved with L-BFGS [6].
Class weights are inversely proportional to class frequency.

### 10.3 Explanation

For the predicted class k, the contribution of each word feature j present in the input is
`x_j × w_kj`. The top positive contributions are shown as "most influential words".

### 10.4 Decision procedure (simplified)

```
if input invalid                      -> INVALID
if user previously corrected same text -> use correction (CONFIDENT, source = memory)
if out-of-scope material and no supported material named -> UNSUPPORTED
elif no known vocabulary              -> CLARIFY
elif p_top >= 0.60 and margin >= 0.15 -> CONFIDENT
elif p_top < 0.40                     -> CLARIFY
else                                  -> UNCERTAIN
consistency check with materials the user named (may adopt the stated material, marked UNCERTAIN)
safety rules: any CRITICAL flag       -> HAZARD (special-handling advice overrides)
```

### 10.5 Safety rule matching

Whole-word, plural-tolerant regular expressions over the cleaned text. Some rules apply only to certain
categories (for example, contamination applies to paper and plastic) or require a second word (for example,
"broken" together with a glass word).

## 11. Implementation

| Module | Responsibility |
|---|---|
| `config.py` | paths, categories (labels and colours), ML settings, decision thresholds, brand palette |
| `agent/perception.py` | `clean_text`, `model_text`, `perceive()` → `Percept` |
| `agent/classifier.py` | `WasteClassifier`: loads (or trains) the pipeline, `predict()`, `explain()`, `top_terms_per_class()` |
| `agent/safety.py` | loads `safety_rules.json`, `assess()` → `SafetyFlag` list |
| `agent/reasoning.py` | `ReasoningEngine.decide()` → `Decision` |
| `agent/recommendations.py` | `RecommendationEngine.recommend()` → `Recommendation` |
| `agent/evaluation.py` | `evaluate()` → `Evaluation` (band, explanation, notes, feedback flag) |
| `agent/memory.py` | `AgentMemory`: remember, recall correction, feedback, history, statistics |
| `agent/agent.py` | `EcoviaAgent.run()` executes the cycle and builds the activity log |
| `database/` | schema with indexes; parameterised queries; LIKE-wildcard escaping |
| `ml/train_model.py` | grouped split, grid search, metrics JSON, model serialisation (Joblib) |
| `ml/evaluate_model.py` | baseline comparison and scenario report |
| `pages/` | Dashboard, Waste Analyzer, History, Analytics, About |
| `ui/` | theme CSS (brand palette, cards, badges, timeline), components with HTML escaping, cached agent |

**UI design:** a custom Streamlit theme (Forest #123D2A, Emerald #238B57, Lime #83C96B, Sage #EAF3E8,
Off-white #F8FAF7), Inter typography, rounded cards with subtle shadows, and an original "Eco Orbit" SVG
logo (planet, elliptical orbit, leaf). Chart category colours were checked with a colour-vision-deficiency
validator, and all charts carry text labels as well as colour.

## 12. Results and discussion

### 12.1 Classifier

| Evaluation | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|
| Held-out test set (117 samples / 39 unseen item groups) | 0.889 | 0.900 | 0.892 | 0.890 |
| Grouped 5-fold CV (full dataset) | 0.852 ± 0.035 | – | – | 0.854 ± 0.037 |

Selected regularisation: C = 3.

### 12.2 Model comparison (grouped 5-fold CV, identical folds)

| Model | Accuracy | Macro F1 |
|---|---|---|
| Majority-class baseline | 0.198 | 0.066 |
| TF-IDF (words) + Multinomial Naive Bayes | 0.735 | 0.743 |
| TF-IDF (words) + Logistic Regression | 0.826 | 0.829 |
| **TF-IDF (words + char n-grams) + Logistic Regression** | **0.852** | **0.854** |

Character n-grams help with unseen word forms (plurals, compounds such as "smartphone"), which justifies the
combined feature set.

### 12.3 Agent scenarios

| Input | Agent status | Category | Notes |
|---|---|---|---|
| Plastic water bottle | confident | plastic (98 %) | recyclable |
| Newspaper | confident | paper (85 %) | recyclable |
| Banana peel | confident | organic (88 %) | compostable |
| Glass jar | confident | glass (100 %) | recyclable |
| Old mobile phone | confident | e-waste (80 %) | e-waste collection point |
| Cardboard box | confident | paper (95 %) | recyclable |
| Food-contaminated paper | confident | paper | contamination flag → not standard recycling |
| Used battery | **hazard** | e-waste | battery rule → battery collection point |
| "Xyzzy flurbo material" | **clarify** | – | no known vocabulary → questions |
| "Some stuff from the kitchen" | **clarify** | – | low confidence (32 %) → questions |
| Broken mirror | confident | glass | sharp-glass and non-container-glass flags |
| Half empty bottle of bleach | **hazard** | – | chemical rule; no category guessed (32 %) |
| Empty aluminium soda can | **unsupported** | – | metal reported as out of scope |
| Paper coffee cup | confident | paper | plastic-lined paper → not standard recycling |

### 12.4 Discussion

Errors on the test set come mostly from **vocabulary gaps**. For example, "coffee grounds" was predicted as
paper because "coffee" appears mostly with paper cups in the training data, and "printer" was predicted as
paper. These are expected with a small dataset and are mitigated at the agent level: unknown vocabulary and
low confidence lead to clarification rather than a confident wrong answer, and user corrections are
remembered. The separation of ML (material) from rules (safety) meant that every hazardous scenario received
special-handling advice, even when the model's category was uncertain (bleach, syringe).

## 13. Testing

66 automated tests (`python -m pytest -q`), all passing at the time of writing:

| Suite | Tests | Covers |
|---|---|---|
| `test_classifier.py` | perception, dataset integrity (no duplicates, single-category groups, balance), zero-leakage split, metrics consistency, the six core items, probability validity, unknown-word detection, explanation terms |
| `test_agent.py` | all assignment scenarios, contamination, five hazard types, hazard without a category guess, unknown and ambiguous input, unsupported material, broken glass, invalid input, seven-step log, memory storage, recall of corrections, explanation, HTML input stored as data |
| `test_database.py` | CRUD, required fields, search and filters (including "unresolved"), LIKE-wildcard escaping, SQL-injection attempt, feedback validation, deletion, recreating a missing database file, statistics, feedback in training data |
| `test_app.py` | Streamlit `AppTest`: every page renders when empty and with data, sample run, analyzer end-to-end, feedback correction, clarification re-analysis, history search |

The application was also run in a real browser (headless Chrome) to check rendering, row selection and
deletion in History, the confirmation dialog, and feedback submission.

**Issues found and fixed during testing:** condition words acting as spurious features (removed from the
model input); the stored activity log missing the REMEMBER step (now updated after insert); a cached agent
bound to the wrong database during UI tests (cache now keyed by database path); widget-state errors in the
clarification flow (moved to callbacks); and a database file deleted at runtime not being recreated (now
detected).

## 14. Limitations

1. The dataset is synthetic and small (465 rows, hand-written). Scores do not represent real-world accuracy.
2. Input is text only, with no image recognition.
3. Disposal guidance is general. Real rules vary by municipality.
4. Safety detection is keyword-based and can miss unusual phrasings.
5. Logistic Regression probabilities are not calibrated, so thresholds were chosen by inspection.
6. Five categories only. Metal, textiles and others are detected but not classified.
7. Single-user local storage with no authentication.

## 15. Future enhancements

- Image input with a CNN trained on a public dataset (e.g. TrashNet [9]), fused with the text model.
- Region profiles (postcode → local rules) in the knowledge base.
- Larger and more diverse data, active learning from low-confidence items and corrections, and probability
  calibration.
- Additional categories (metal, textiles, hazardous household waste).
- Multilingual input, barcode lookup and a mobile interface.

## 16. Conclusion

ECOVIA AI shows that a compact, explainable intelligent agent can give useful waste-disposal guidance from
everyday language. Combining a classical, inspectable ML model with explicit safety rules, memory and
self-evaluation produced an assistant that is accurate on typical items, conservative on hazards, and honest
when it does not know. The modular design, configurable knowledge base and automated tests make it a sound
base for future extension.

## 17. References

[1] S. Russell and P. Norvig, *Artificial Intelligence: A Modern Approach*, 4th ed. Pearson, 2021.

[2] F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning
Research*, vol. 12, pp. 2825–2830, 2011.

[3] G. Salton and C. Buckley, "Term-weighting approaches in automatic text retrieval," *Information
Processing & Management*, vol. 24, no. 5, pp. 513–523, 1988.

[4] S. Kaza, L. C. Yao, P. Bhada-Tata and F. Van Woerden, *What a Waste 2.0: A Global Snapshot of Solid
Waste Management to 2050*. Washington, DC: World Bank, 2018.

[5] V. Forti, C. P. Baldé, R. Kuehr and G. Bel, *The Global E-waste Monitor 2020: Quantities, flows and the
circular economy potential*. UNU/UNITAR, ITU and ISWA, 2020.

[6] D. W. Hosmer, S. Lemeshow and R. X. Sturdivant, *Applied Logistic Regression*, 3rd ed. Wiley, 2013.

[7] C. D. Manning, P. Raghavan and H. Schütze, *Introduction to Information Retrieval*. Cambridge University
Press, 2008.

[8] Streamlit documentation, https://docs.streamlit.io; Plotly Python documentation,
https://plotly.com/python; SQLite documentation, https://www.sqlite.org/docs.html.

[9] M. Yang and G. Thung, "Classification of Trash for Recyclability Status," CS229 Project Report, Stanford
University, 2016.
