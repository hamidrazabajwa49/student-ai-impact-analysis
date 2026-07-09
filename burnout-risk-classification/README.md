# 🔥 Student Burnout Risk Classification — Random Forest

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green.svg)

Classifies a student's **burnout risk** (Low / Medium / High) from GenAI usage habits, study
behavior, and institutional context, using a class-balanced Random Forest on 50,000 student
records.

---

## 🧠 Why This Project Exists

- **Class-imbalance-aware modeling** — the three risk classes aren't evenly split
  (Low: 16,369 · Medium: 21,144 · High: 12,487), so the Random Forest uses
  `class_weight='balanced'` and is tuned on **F1-macro** (not accuracy) so the minority
  classes aren't ignored in favor of the majority class.
- **Compounding-risk feature engineering** — `dependency_anxiety` (AI dependency × exam
  anxiety) and `retention_ai_pressure` (GenAI hours relative to skill retention) are
  engineered as interaction terms, since burnout is rarely caused by one factor alone.
- **Stratified cross-validation throughout** — every CV split (both the initial evaluation
  and the 30-iteration `RandomizedSearchCV`) uses `StratifiedKFold` so each fold preserves the
  same class proportions as the full dataset.
- **Full multi-class diagnostics** — per-class precision/recall/F1, a 3×3 confusion matrix,
  and macro one-vs-rest ROC-AUC, rather than a single overall accuracy figure that would hide
  how the model treats each risk tier.

---

## 🚀 Quickstart (60 Seconds)

```bash
git clone <repo-url>
cd burnout-risk-classification
pip install -r requirements.txt
jupyter notebook burnout_classification.ipynb
```

> The notebook reads `data/student_ai_impact.csv` directly — no separate download needed.

---

## 🏗️ Architecture / Under the Hood

**Tech stack:** `pandas` · `scikit-learn` (`RandomForestClassifier`) · `matplotlib` / `seaborn`

```mermaid
flowchart LR
    A[student_ai_impact.csv] --> B[EDA:\nclass balance, boxplots by risk]
    B --> C[Feature Engineering:\nratios + interactions]
    C --> D[Encode ordinal + one-hot\n+ target label]
    D --> E[Stratified 80/20 split]
    E --> F[Baseline\nRandom Forest, balanced]
    F --> G[RandomizedSearchCV\nF1-macro tuning]
    G --> H[Tuned Random Forest\n+ confusion matrix + ROC-AUC]
```

**Pipeline flow:**
1. Load 50,000 student records (16 raw columns) — same source data as the GPA project.
2. EDA: class distribution bar chart, boxplots of 6 numeric features by risk level, and
   burnout-rate breakdowns by major and institutional AI policy.
3. Engineer `total_study_hours`, `ai_study_ratio`, `dependency_anxiety`, `gpa_delta`, and
   `retention_ai_pressure`; encode `Paid_Subscription` as int.
4. Ordinal-encode `Year_of_Study`, `Prompt_Engineering_Skill`; one-hot encode
   `Major_Category`, `Primary_Use_Case`, `Institutional_Policy`; label-encode the target
   (`Low=0`, `Medium=1`, `High=2`).
5. Stratified 80/20 train/test split (40,000 / 10,000 rows) to preserve class balance.
6. Baseline balanced Random Forest → tuned via 30-iteration `RandomizedSearchCV`
   (`StratifiedKFold`, 5 folds, scored on F1-macro) → confusion matrix + ROC-AUC + feature
   importance.

---

## 📊 Data & Model Details

**Dataset:** `student_ai_impact.csv` — 50,000 student records, 16 raw features (same dataset
as the companion GPA-prediction project). No missing values.

**Target:** `Burnout_Risk_Level` — 3-class categorical (`Low` 32.7% / `Medium` 42.3% /
`High` 25.0%).

**Model comparison (macro-averaged, since all 3 classes matter equally):**

| Model | Precision (macro) | Recall (macro) | F1 (macro) | Accuracy |
|---|---|---|---|---|
| Baseline Random Forest | 0.52 | 0.52 | 0.52 | 0.51 |
| **Tuned Random Forest (best)** | **0.53** | **0.53** | **0.53** | **0.52** |

**Best hyperparameters** (`RandomizedSearchCV`, 30 iterations, `StratifiedKFold` 5-fold,
scored on F1-macro): `n_estimators=300`, `max_depth=20`, `min_samples_split=2`,
`min_samples_leaf=4`, `max_features='log2'`, `bootstrap=False`.

**Additional metrics:** Macro one-vs-rest **ROC-AUC = 0.7045**; 5-fold CV F1-macro =
**0.5281 ± 0.0040** (low variance — the model's performance is stable across folds, it's just
genuinely a hard 3-class problem rather than an unstable one).

<details>
<summary>Full classification report (tuned model)</summary>

```
              precision    recall  f1-score   support

         Low       0.51      0.61      0.56      3274
      Medium       0.49      0.44      0.47      4229
        High       0.58      0.54      0.56      2497

    accuracy                           0.52     10000
   macro avg       0.53      0.53      0.53     10000
weighted avg       0.52      0.52      0.52     10000
```
</details>

### 🧩 Intuition: why is 52% accuracy actually a reasonable result here?
With 3 balanced-ish classes, random guessing would score around 33% accuracy — so 52% means
the model is picking up real signal, just not a strong one. The gap between ROC-AUC (0.70,
decent ranking ability) and accuracy/F1 (~0.52) tells a specific story: the model is fairly
good at **ordering** students by risk (who's riskier than whom) but the three risk tiers
genuinely overlap in behavior — a "Medium" risk student and a "High" risk student aren't always
cleanly separable from GenAI usage and study habits alone. That's a property of the underlying
psychology (burnout is gradual, not categorical), not necessarily a modeling failure.

**Top predictors** (by feature importance): expect `Perceived_AI_Dependency`,
`Anxiety_Level_During_Exams`, `dependency_anxiety`, and `Skill_Retention_Score` to dominate —
consistent with burnout being driven by dependency and stress rather than raw usage hours.

---

## 📁 Repository Structure

```
burnout-risk-classification/
├── burnout_classification.ipynb      # full analysis: EDA → FE → modeling → tuning → diagnostics
├── requirements.txt
└── README.md
```

---

## 🤝 Contribution & License

Issues and PRs are welcome — natural next steps include collapsing to a binary
"at-risk vs. not" target (may raise F1 substantially) or testing gradient-boosted trees
(XGBoost/LightGBM) against this Random Forest baseline.

Licensed under the **MIT License**.
