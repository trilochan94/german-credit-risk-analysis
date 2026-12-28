# Credit Risk Analysis: Who Is Likely to Default?

Exploratory analysis and classification models on the Statlog German Credit dataset (1,000 applicants, 20 features, 30% bad credit).

## What's inside
- Story-driven EDA: loan amount, duration, checking and savings status, employment, credit history, purpose and customer profiles
- Logistic Regression, Random Forest (grid search) and XGBoost
- Explainability: coefficients, feature importance, SHAP and partial dependence

## Key findings
- Bad-credit applicants borrow more on average (3,938 vs 2,985 DM) and for longer (24.9 vs 19.2 months).
- Bad-credit rate is 49% for a checking balance below 0 DM, and 12% for applicants with no checking account.
- Bad-credit rate falls from 36% (savings below 100 DM) to 13% (1,000 DM or more).
- In this sample, "critical account" history has the lowest bad-credit rate (17%) and "no credits / all paid" the highest (63%).

## Results (200-applicant test set)

| Model | Accuracy | ROC AUC | Bad applicants caught | Cost* |
|---|---|---|---|---|
| Logistic Regression | 0.755 | 0.763 | 35 of 60 | 149 |
| Random Forest | 0.690 | 0.765 | 43 of 60 | 130 |
| XGBoost | 0.675 | 0.747 | 41 of 60 | 141 |

\*Dataset cost matrix: approving a bad applicant costs 5, rejecting a good one costs 1. Lower is better.

Logistic Regression is the most accurate. Random Forest has the lowest cost.

## How to run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost shap ucimlrepo jupyter
jupyter notebook code.ipynb
```
The notebook downloads the data with `ucimlrepo` and saves `german_credit_full_data.csv`.

## Limitations
- The dataset is small and old (donated in 1994).
- Models were compared on a single test split.
- Features include sex/marital status, age and foreign-worker status. Do not use this model for real lending decisions without a fairness review.

## Data
Hofmann, H. (1994). Statlog (German Credit Data). UCI Machine Learning Repository. https://doi.org/10.24432/C5NC77 (CC BY 4.0)
