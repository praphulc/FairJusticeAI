# FairJusticeAI: Continuous Bias Auditing & Explainability in Criminal Justice Systems

A trustworthy AI framework for criminal recidivism prediction that combines machine learning, **Explainable AI (SHAP & LIME)**, and **DistilBERT-based Continuous Bias Auditing** to detect fairness degradation and model drift after deployment.

## Overview
Predictive models in criminal justice are often trained on historical data, creating risks of demographic bias and opaque "black-box" decisions. **FairJusticeAI** addresses this on the **COMPAS dataset** (7,214 records, 9 selected features) by pairing interpretable risk prediction with local/global explanations and real-time drift monitoring across deployment batches.

## Model Performance (COMPAS Dataset)
| Model | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | ROC-AUC (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **66.17** | **66.67** | **61.30** | **63.87** | **66.05** |
| XGBoost | 64.49 | 65.64 | 57.09 | 61.07 | 64.31 |
| Random Forest | 56.36 | 55.26 | 55.36 | 55.31 | 56.33 |
| Decision Tree | 51.59 | 50.40 | 48.08 | 49.22 | 51.51 |

## Key Components
- **Explainability (SHAP & LIME):** Combines global feature importance (**SHAP**, **82.89% fidelity**) with instance-level explanations (**LIME**, **22.42% fidelity**, **40.65% consistency**), identifying `priors_count`, `age`, juvenile offence history, and charge degree as top predictors.
- **Fairness Evaluation:** Audits Demographic Parity Difference and Equalized Odds Difference across gender (`0.3077` / `0.3576`) and race (`0.1343` / `0.1419`) to surface subgroup disparities beyond aggregate accuracy.
- **Continuous Bias Monitoring:** Integrates a **DistilBERT** attention mechanism to extract key crime-detail tokens and tracks **Attention Drift**, **Confidence Drift**, and **Explanation Drift** alongside an overall bias score threshold (Low / Moderate / High).

## Tech Stack
- **Machine Learning & NLP:** Python, Scikit-learn, XGBoost, PyTorch, Hugging Face Transformers (DistilBERT)
- **Explainability & Auditing:** SHAP, LIME
- **Data & Visualization:** Pandas, NumPy, Matplotlib, Seaborn

## Quickstart
```bash
git clone [https://github.com/praphulc/FairJusticeAI.git](https://github.com/praphulc/FairJusticeAI.git)
cd FairJusticeAI
pip install -r requirements.txt
```

## Authors
Drishya Harish, Harini S, George K Mathew, **Praphul C Shaji**, and Shivanath A — Department of Artificial Intelligence and Data Science Engineering, CHRIST (Deemed to be University), Bengaluru.
