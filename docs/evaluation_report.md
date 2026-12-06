# ECOVIA AI - Evaluation report

Generated 2026-12-06 12:32 by `python -m ml.evaluate_model`. All numbers below were produced by running the code; none were entered by hand.

## 1. Dataset

- 465 manually written (synthetic) descriptions in 156 item groups.
- Per category: electronic 95, glass 84, organic 93, paper 95, plastic 98.
- Held-out split by item group: 348 train / 117 test samples (117 / 39 groups, overlap 0).

## 2. Held-out test set (selected model)

Model: TF-IDF (word 1-2 grams + char_wb 3-5 grams) + Logistic Regression, C = 3.0 (chosen by grouped CV on the training split).

| Metric | Score |
|---|---|
| Accuracy | 0.889 |
| Precision (macro) | 0.900 |
| Recall (macro) | 0.892 |
| F1 (macro) | 0.890 |

| Category | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| plastic | 0.96 | 1.00 | 0.98 | 24 |
| paper | 0.74 | 0.96 | 0.84 | 24 |
| organic | 0.90 | 0.79 | 0.84 | 24 |
| electronic | 0.89 | 0.71 | 0.79 | 24 |
| glass | 1.00 | 1.00 | 1.00 | 21 |

Confusion matrix (rows = true, columns = predicted):

| | plastic | paper | organic | electronic | glass |
|---|---|---|---|---|---|
| **plastic** | 24 | 0 | 0 | 0 | 0 |
| **paper** | 0 | 23 | 1 | 0 | 0 |
| **organic** | 0 | 3 | 19 | 2 | 0 |
| **electronic** | 1 | 5 | 1 | 17 | 0 |
| **glass** | 0 | 0 | 0 | 0 | 21 |

Grouped 5-fold cross-validation on the full dataset: accuracy 0.852 ± 0.035, macro F1 0.854 ± 0.037.

Misclassified held-out samples (model input after cleaning):

- `coffee grounds`: true **organic**, predicted **paper**
- `spent espresso coffee grounds`: true **organic**, predicted **paper**
- `coffee filter with grounds`: true **organic**, predicted **paper**
- `small branches and twigs`: true **organic**, predicted **electronic**
- `tomatoes`: true **organic**, predicted **electronic**
- `keyboard`: true **electronic**, predicted **paper**
- `ipad`: true **electronic**, predicted **organic**
- `printer`: true **electronic**, predicted **paper**
- `inkjet printer`: true **electronic**, predicted **paper**
- `manila folder`: true **paper**, predicted **organic**
- `coffee machine`: true **electronic**, predicted **paper**
- `set top box`: true **electronic**, predicted **paper**
- `dvd player`: true **electronic**, predicted **plastic**

## 3. Model comparison (grouped 5-fold CV, same folds)

| Model | Accuracy | Macro F1 |
|---|---|---|
| Majority-class baseline | 0.198 ± 0.008 | 0.066 ± 0.002 |
| TF-IDF (words) + Multinomial Naive Bayes | 0.735 ± 0.010 | 0.743 ± 0.013 |
| TF-IDF (words) + Logistic Regression | 0.826 ± 0.023 | 0.829 ± 0.019 |
| TF-IDF (words + char n-grams) + Logistic Regression [selected] | 0.852 ± 0.035 | 0.854 ± 0.037 |

## 4. Agent scenario tests

The complete agent (perception, classifier, reasoning, safety rules, recommendations) on the assignment's test cases:

| Input | Expected behaviour | Status | Category | Confidence | Safety flags | Recyclability |
|---|---|---|---|---|---|---|
| Plastic water bottle | plastic | confident | plastic | 98% | - | Recyclable |
| Newspaper | paper | confident | paper | 85% | - | Recyclable |
| Banana peel | organic | confident | organic | 88% | - | Compostable |
| Glass jar | glass | confident | glass | 100% | - | Recyclable |
| Old mobile phone | electronic | confident | electronic | 80% | - | Recyclable |
| Cardboard box | paper | confident | paper | 95% | - | Recyclable |
| Food-contaminated paper | paper (not recyclable) | confident | paper | 98% | contaminated | Not recyclable in standard bins |
| Used battery | hazard | hazard | electronic | 85% | battery | Not recyclable in standard bins |
| Xyzzy flurbo material | clarify | clarify | - | 27% | - | - |
| Some stuff from the kitchen | clarify / uncertain | clarify | - | 32% | - | - |
| Broken mirror | glass (not bottle bank) | confident | glass | 74% | sharp_glass, non_container_glass | Not recyclable in standard bins |
| Half empty bottle of bleach | hazard | hazard | - | 32% | chemical | Not recyclable in standard bins |
| Empty aluminium soda can | unsupported | unsupported | - | 35% | - | - |
| Paper coffee cup | paper (lined, not standard) | confident | paper | 91% | lined_paper | Not recyclable in standard bins |

## 5. Interpretation and limitations

- Test items are unseen *item types*, which is harder (and more honest) than a random row split where paraphrases of the same item leak into the test set.
- The data is small and written by the developer, so these scores describe performance on similar phrasing. Real-world user input is likely to score lower.
- Errors mostly come from vocabulary gaps (e.g. items whose words never appear in training). The agent mitigates this with confidence thresholds, vocabulary coverage checks and clarification questions rather than guessing.
