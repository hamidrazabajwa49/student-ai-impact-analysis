# 🎓 Student AI-Impact Analysis Suite

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-red)
![License](https://img.shields.io/badge/License-MIT-green.svg)

Two complementary analyses of how **GenAI usage habits affect student outcomes**, both built
on the same 50,000-record dataset: a **regression** model predicting semester GPA, and a
**classification** model predicting burnout risk. Same data, two different lenses on the same
underlying question — does heavy GenAI use help or hurt students, and how?

---

## 🧠 Why This Repo Exists

- **One dataset, two outcomes** — GPA (continuous, "how well are they doing academically?")
  and burnout risk (categorical, "how strained are they psychologically?") are both driven by
  the same underlying GenAI-usage and study-behavior features, so studying them side by side
  reveals whether the two outcomes trade off against each other.
- **Shared, leakage-aware feature engineering philosophy** — both projects independently
  engineer `ai_study_ratio` and `dependency_anxiety` from the same raw columns, and both are
  explicit about which derived features get dropped before training to avoid target leakage
  (e.g. `gpa_delta` is used only for EDA, never as a model input).
- **Two different modeling problems, two appropriate metrics** — the GPA project is scored on
  RMSE/R² (regression), the burnout project on F1-macro/ROC-AUC (imbalanced 3-class
  classification) — each README documents why that metric fits its problem.
- **Consistent, reproducible structure** — identical EDA → feature engineering → encode →
  split → tune → diagnose pipeline shape across both projects, making them easy to compare or
  extend together.

---

## 🚀 Quickstart (60 Seconds)

```bash
git clone <repo-url>
cd student-ai-impact-analysis

pip install -r gpa-prediction-genai-impact/requirements.txt
pip install -r burnout-risk-classification/requirements.txt

# Run either analysis independently
jupyter notebook gpa-prediction-genai-impact/gpa_prediction.ipynb
jupyter notebook burnout-risk-classification/burnout_classification.ipynb
```

> Both notebooks read the same file: `data/student_ai_impact.csv` at the repo root. If a
> notebook's `pd.read_csv` path still points to a local `data/` folder inside its own
> subfolder, update it to `../data/student_ai_impact.csv` to match this shared-data layout.

---

## 🏗️ Architecture / Under the Hood

**Tech stack:** `pandas` · `scikit-learn` · `XGBoost` (GPA) · `RandomForestClassifier`
(burnout) · `matplotlib` / `seaborn`

```mermaid
flowchart TB
    A[("data/student_ai_impact.csv\n50,000 student records")]
    A --> B[GPA Prediction\nXGBoost Regression]
    A --> C[Burnout Risk Classification\nRandom Forest]

    B --> B1[EDA + leakage-safe FE]
    B1 --> B2[Encode + 80/20 split]
    B2 --> B3[Baseline → RandomizedSearchCV\nscored on RMSE]
    B3 --> B4["Tuned XGBoost\nR2 = 0.9158"]

    C --> C1[EDA + interaction FE]
    C1 --> C2[Encode + Stratified 80/20 split]
    C2 --> C3[Baseline → RandomizedSearchCV\nscored on F1-macro]
    C3 --> C4["Tuned Random Forest\nF1-macro = 0.53"]
```

Both pipelines start from the identical raw dataset and diverge only after feature
engineering — the GPA project keeps `Pre_Semester_GPA` as a feature (it's not the target
there), while the burnout project treats burnout risk itself as a separate categorical
outcome unrelated to leakage from GPA.

---

## 📊 Data & Project Summary

**Shared dataset:** `data/student_ai_impact.csv` — 50,000 student records, 16 raw columns
covering demographics (major, year), GenAI usage (weekly hours, tool diversity, use case,
skill level, paid subscription), study behavior (traditional study hours, perceived AI
dependency, exam anxiety), and outcomes (pre/post semester GPA, skill retention, burnout risk
level). No missing values.

| Project | Task | Target | Model | Headline Metric | Result |
|---|---|---|---|---|---|
| [`gpa-prediction-genai-impact/`](gpa-prediction-genai-impact/README.md) | Regression | `Post_Semester_GPA` | Tuned XGBoost | R² / RMSE | **0.9158** / **0.1426** |
| [`burnout-risk-classification/`](burnout-risk-classification/README.md) | 3-class Classification | `Burnout_Risk_Level` | Tuned Random Forest | F1-macro / ROC-AUC | **0.53** / **0.7045** |

### 🧩 Intuition: why do these two results look so different?
GPA is easier to predict (R² = 0.92) mainly because `Pre_Semester_GPA` is a very strong
starting signal — past performance strongly predicts future performance. Burnout risk has no
such anchor feature; it's a genuinely fuzzier psychological state that unfolds gradually
rather than in three clean buckets, which is why even a well-tuned model tops out around
F1 = 0.53 despite scoring a respectable 0.70 on ROC-AUC (it's better at *ranking* risk than at
cleanly *classifying* it into Low/Medium/High). Neither number reflects a modeling mistake —
they reflect how predictable each outcome genuinely is from this data.

See each subproject's own README for full EDA notes, feature engineering rationale,
hyperparameters, and diagnostic plots.

---

## 📁 Repository Structure

```
student-ai-impact-analysis/
├── data/
│   └── student_ai_impact.csv                  # shared dataset for both projects
│
├── gpa-prediction-genai-impact/
│   ├── gpa_prediction.ipynb                    # EDA → FE → XGBoost → tuning → diagnostics
│   ├── requirements.txt
│   └── README.md                               # project-specific documentation
│
├── burnout-risk-classification/
│   ├── burnout_classification.ipynb            # EDA → FE → Random Forest → tuning → diagnostics
│   ├── requirements.txt
│   └── README.md                               # project-specific documentation
│
└── README.md                                   # you are here
```

---

## 🤝 Contribution & License

Issues and PRs are welcome. Natural next steps that span both projects: a joint notebook
testing whether `ai_study_ratio` predicts a GPA/burnout trade-off directly, or SHAP-based
interpretability shared across both models.

Licensed under the **MIT License**.
