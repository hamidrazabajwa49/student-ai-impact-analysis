# 📈 GPA Prediction from GenAI Usage Patterns — XGBoost Regression

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-red)
![License](https://img.shields.io/badge/License-MIT-green.svg)

Predicts a student's **`Post_Semester_GPA`** from their GenAI usage habits, study behavior,
and institutional AI policy, using a tuned XGBoost regressor on 50,000 student records.

---

## 🧠 Why This Project Exists

- **Leakage-aware feature engineering** — `gpa_delta` (post minus pre GPA) is engineered for
  EDA insight but explicitly **excluded** from the model inputs, since it's derived directly
  from the target and would let the model "cheat."
- **Behavioral ratio features** — raw hours are converted into `ai_study_ratio`
  (GenAI hours relative to total study time) and `dependency_anxiety` (an interaction term
  capturing compounding risk from AI dependency and exam anxiety), which are more predictive
  than the raw counts alone.
- **Full regression diagnostics, not just R²** — predicted-vs-actual, residuals-vs-predicted,
  and residual distribution plots are used to check the model isn't systematically biased at
  the high or low end of the GPA scale.
- **Randomized hyperparameter search** — 30-iteration `RandomizedSearchCV` over 8 XGBoost
  hyperparameters (depth, learning rate, subsampling, regularization) with 5-fold CV.

---

## 🚀 Quickstart (60 Seconds)

```bash
git clone <repo-url>
cd gpa-prediction-genai-impact
pip install -r requirements.txt
jupyter notebook gpa_prediction.ipynb
```

> The notebook reads `data/student_ai_impact.csv` directly — no separate download needed.

---

## 🏗️ Architecture / Under the Hood

**Tech stack:** `pandas` · `scikit-learn` · `XGBoost` · `matplotlib` / `seaborn`

```mermaid
flowchart LR
    A[student_ai_impact.csv] --> B[EDA:\ndistributions, correlations]
    B --> C[Feature Engineering:\nratios + interactions]
    C --> D[Encode ordinal + one-hot]
    D --> E[Train/Test Split\n80/20]
    E --> F[Baseline XGBoost]
    F --> G[RandomizedSearchCV\ntuning]
    G --> H[Tuned XGBoost\n+ residual diagnostics]
```

**Pipeline flow:**
1. Load 50,000 student records (16 raw columns): demographics, GenAI usage, study hours, GPA.
2. EDA: GPA distribution, pre-vs-post GPA scatter, correlation heatmap, GPA by major/policy,
   GPA by prompt-engineering skill level.
3. Engineer `gpa_delta` (dropped before training — leakage guard), `total_study_hours`,
   `ai_study_ratio`, `dependency_anxiety`; encode `Paid_Subscription` as int.
4. Ordinal-encode `Year_of_Study`, `Prompt_Engineering_Skill`, `Burnout_Risk_Level`;
   one-hot encode `Major_Category`, `Primary_Use_Case`, `Institutional_Policy`.
5. 80/20 train/test split (40,000 / 10,000 rows).
6. Baseline `XGBRegressor` → tuned via 30-iteration `RandomizedSearchCV` (5-fold CV,
   scored on RMSE) → final evaluation with residual diagnostics and feature importance.

---

## 📊 Data & Model Details

**Dataset:** `student_ai_impact.csv` — 50,000 student records, 16 raw features spanning
demographics (major, year), GenAI usage (weekly hours, tool diversity, use case, skill level,
paid subscription), study behavior (traditional study hours, perceived AI dependency, exam
anxiety), and outcomes (pre/post semester GPA, skill retention, burnout risk). No missing
values in any column.

**Target:** `Post_Semester_GPA` (continuous, range ≈ 1.18–4.0, mean ≈ 3.1).

**Model comparison:**

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Baseline XGBoost | 0.1159 | 0.1475 | 0.9099 |
| **Tuned XGBoost (best)** | **0.1123** | **0.1426** | **0.9158** |

**Best hyperparameters** (`RandomizedSearchCV`, 30 iterations, 5-fold CV, scored on RMSE):
`n_estimators=300`, `max_depth=4`, `learning_rate=0.05`, `subsample=1.0`,
`colsample_bytree=0.8`, `min_child_weight=5`, `reg_alpha=0`, `reg_lambda=1`.

**Cross-validated stability:** 5-fold CV RMSE = **0.1452 ± 0.0007** — very low variance across
folds, meaning the model generalizes consistently rather than overfitting to one split.

### 🧩 Intuition: what does R² = 0.92 actually mean?
Think of R² as "how much of the up-and-down movement in GPA the model explains, out of 100%."
A score of 0.92 means the model explains 92% of why students' GPAs differ from each other —
only 8% is left to noise or factors not captured in the data. An MAE of 0.11 means predictions
are, on average, off by about a tenth of a GPA point (e.g., predicting 3.3 when the real value
is 3.2–3.4) — tight enough to be practically useful for early-warning academic advising.

**Top predictors** (by feature importance): `Pre_Semester_GPA` dominates (unsurprising — past
GPA is the strongest predictor of future GPA), followed by AI-usage and study-behavior features
like `ai_study_ratio` and `Perceived_AI_Dependency`.

---

## 📁 Repository Structure

```
gpa-prediction-genai-impact/
├── gpa_prediction.ipynb            # full analysis: EDA → FE → modeling → tuning → diagnostics
├── requirements.txt
└── README.md
```

---

## 🤝 Contribution & License

Issues and PRs are welcome — natural extensions include SHAP-based interpretability or
testing whether `ai_study_ratio` has a nonlinear ("too much AI use") effect on GPA.

Licensed under the **MIT License**.
