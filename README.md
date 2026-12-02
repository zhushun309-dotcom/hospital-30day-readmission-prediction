# Hospital 30-Day Readmission Risk Prediction (Diabetes 130-US Hospitals)

Predicting 30-day hospital readmission among U.S. diabetic inpatients using leakage-free cohort construction, 5-fold stratified cross-validation, and permutation-based feature importance.

## Overview
Unplanned 30-day hospital readmission is a core quality and reimbursement metric in U.S. healthcare (e.g., CMS Hospital Readmissions Reduction Program). Using the public **Diabetes 130-US Hospitals (1999–2008)** dataset from the UCI Machine Learning Repository (`101,766` inpatient encounters across `71,518` unique patients), this project builds an end-to-end Python classification pipeline to identify high-risk patients at discharge.

## Data Cleaning & Leakage Prevention
Following standard clinical modeling practice for this dataset (Strack et al., 2014):
1. **Exclude ineligible outcomes:** Removed encounters ending in death or hospice (`discharge_disposition_id` in `[11, 13, 14, 19, 20, 21]`), leaving `99,343` encounters.
2. **Prevent patient-level leakage:** Sorted by `encounter_id` and retained only the **first encounter per patient** (`69,990` patients) so the same patient never appears in both training and test sets.
3. **Clean missing and invalid values:** Removed `3` rows with `Unknown/Invalid` gender (`69,987` final patients; **8.98%** 30-day readmission rate). Dropped `weight` (`96.86%` missing), ID columns, and zero-variance medication columns (`examide`, `citoglipton`, `glimepiride-pioglitazone`). Restored literal `"None"` values in `max_glu_serum` (`66,638`) and `A1Cresult` (`57,141`) parsed as `NaN` by pandas, and retained `?` as an explicit `"Missing"` category.
4. **Feature engineering:** Mapped age brackets to numeric midpoints (`age_num`) and grouped 700+ raw ICD-9 codes (`diag_1`, `diag_2`, `diag_3`) into 9 clinical disease categories.

## Modeling & Evaluation
- **Split:** Stratified 80/20 split (`55,989` train / `13,998` holdout test), with `StandardScaler` and `OneHotEncoder` fit strictly inside `scikit-learn` `Pipeline` objects.
- **Validation:** 5-fold Stratified Cross-Validation on the training set evaluated by **ROC-AUC** and **PR-AUC** (appropriate for the 8.98% positive rate).

| Model | CV ROC-AUC (mean ± std) | CV PR-AUC (mean) | Test ROC-AUC | Test PR-AUC |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.6465 ± 0.0040 | 0.1665 | 0.6514 | 0.1726 |
| Random Forest | 0.6525 ± 0.0070 | 0.1696 | **0.6569** | 0.1755 |
| HistGradientBoosting | **0.6536 ± 0.0069** | **0.1768** | 0.6505 | **0.1835** |

![ROC and Precision-Recall Curves](roc_pr_curves.png)

## Key Predictors (Permutation Importance on Test PR-AUC)
Evaluating feature importance on the holdout test set with `HistGradientBoosting` (5 repeats):
1. `discharge_disposition_id` (`0.06497 ± 0.00191`) — Discharge destination (e.g., skilled nursing, rehab, home health) is the strongest signal of 30-day readmission.
2. `number_inpatient` (`0.02204 ± 0.00124`) — Prior inpatient utilization strongly predicts repeat admission.
3. `payer_code` (`0.00905 ± 0.00264`) — Insurance payer type ranks third, reflecting socioeconomic and care-access differences.
4. `number_diagnoses` (`0.00440 ± 0.00172`) and `diag_1_group` (`0.00388 ± 0.00389`) — Comorbidity burden and primary diagnosis category.

![Top 12 Predictors of 30-Day Readmission](feature_importance.png)

## Operational Risk Stratification (Holdout Test Set, n = 13,998)
Ranking patients by predicted risk from `HistGradientBoosting` (baseline 30-day readmission rate: **8.98%**):

| Top Risk Segment | Patients Flagged | Actual Readmission Rate | Lift vs. Baseline | Share of All Readmissions Captured |
| :--- | :---: | :---: | :---: | :---: |
| Top 10% | 1,399 | 23.23% | 2.59× | 25.86% |
| Top 20% | 2,799 | 17.11% | 1.91× | 38.11% |
| Top 30% | 4,199 | 14.65% | 1.63× | 48.93% |

Targeting post-discharge follow-up to the top 10% highest-risk patients captures over a quarter of all 30-day readmissions at 2.59× the baseline rate.

## How to Reproduce
1. Download `diabetic_data.csv` from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) and place it in the project root.
2. Install dependencies: `pip install pandas numpy scikit-learn matplotlib jupyter`.
3. Run the notebook from top to bottom.
