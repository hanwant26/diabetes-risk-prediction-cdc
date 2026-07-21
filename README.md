# Diabetes Risk Prediction using CDC Health Indicators

**Author:** Hanwant Singh  
**Programme:** MCA (Data Science)

This applied healthcare data-science project analyses 253,680 CDC health-survey records and builds an imbalance-aware binary classifier for whether a respondent is recorded as having prediabetes or diabetes.

> **Medical-use warning:** This is an educational portfolio project. It is not a medical device, diagnostic system, or substitute for professional healthcare.

## Project objectives

- Validate and explore a real healthcare survey dataset.
- Identify demographic, behavioural, and health-status patterns.
- Compare Logistic Regression, Decision Tree, Random Forest, and HistGradientBoosting.
- Handle class imbalance and evaluate with suitable metrics.
- Protect the test set from model-selection leakage.
- Explain the selected model with permutation importance.
- Document limitations, privacy concerns, and non-causal interpretation.

## Key results

- Dataset: 253,680 records and 21 model features.
- Positive class: 35,346 records (13.9%).
- Split: 70% training, 15% validation, and 15% untouched test data.
- Selected model: HistGradientBoosting, chosen by validation PR-AUC.
- Test ROC-AUC: 0.830.
- Test PR-AUC: 0.430 versus a 0.139 positive-class baseline.
- Test recall: 79.9%.
- Test precision: 30.8%.
- Main predictive features include BMI, general health, high blood pressure, age group, and high cholesterol.

High recall is accompanied by many false positives. The model is not clinically validated.

## Project structure

```text
Diabetes_Risk_Prediction_Project_Hanwant_Singh/
|-- data/
|   |-- raw/cdc_diabetes_health_indicators.csv
|   `-- processed/cdc_diabetes_health_indicators_processed.csv
|-- models/
|   |-- best_diabetes_risk_model.joblib
|   `-- model_metadata.json
|-- notebooks/Diabetes_Risk_Prediction_Hanwant_Singh.ipynb
|-- outputs/
|   |-- charts/
|   |-- tables/
|   |-- findings.json
|   `-- test_predictions.csv
|-- report/Diabetes_Risk_Prediction_Report_Hanwant_Singh.pdf
|-- src/
|   |-- analysis.py
|   |-- create_notebook.py
|   |-- create_report.py
|   `-- predict.py
|-- tests/test_project.py
|-- run_project.py
|-- sample_prediction.py
|-- requirements.txt
`-- DATA_SOURCE.md
```

## Run on Windows

Open PowerShell inside the extracted project folder:

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run_project.py
```

The full pipeline trains four models, creates twelve charts, exports summary tables and predictions, saves the selected model, creates the notebook, and generates the PDF report.

Open the notebook:

```powershell
jupyter notebook notebooks\Diabetes_Risk_Prediction_Hanwant_Singh.ipynb
```

Run tests:

```powershell
python -m unittest discover -s tests -v
```

Run the fictional-record demonstration:

```powershell
python sample_prediction.py
```

## Methods

The project excludes the ID and uses 21 model features. A stratified 70/15/15 train-validation-test split is applied with `random_state=42`. Class weighting addresses the 13.9% positive class. The best model is selected using validation precision-recall AUC, refitted on training plus validation data, and evaluated once on the untouched test set.

Permutation importance is calculated on a fixed test subsample using PR-AUC. Importance is predictive, not causal.

## Dataset

The official UCI entry is available at https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators with DOI https://doi.org/10.24432/C53919. The underlying source is the CDC 2014 Behavioral Risk Factor Surveillance System.

## Limitations

The data is self-reported, cross-sectional, US-specific, and historical. The target combines prediabetes and diabetes. The model has not been externally or prospectively validated, audited for subgroup fairness, or approved for clinical use.

