"""Create a runnable Jupyter notebook for the diabetes project."""

from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "Diabetes_Risk_Prediction_Hanwant_Singh.ipynb"


def markdown_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code_cell(code: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": code.splitlines(keepends=True)}


def build_notebook(output_path: Path | str = NOTEBOOK_PATH) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    cells = [
        markdown_cell(
            "# Diabetes Risk Prediction using CDC Health Indicators\n\n"
            "**Author:** Hanwant Singh  \n"
            "**Programme:** MCA (Data Science)  \n\n"
            "> **Medical-use warning:** This is an educational data-science project, not a diagnostic tool or medical advice."
        ),
        markdown_cell(
            "## 1. Objective\n\n"
            "Analyse health and lifestyle patterns, compare imbalance-aware classification models, evaluate the selected model on an untouched test set, and explain predictive feature importance without making causal claims."
        ),
        code_cell(
            "from pathlib import Path\n"
            "import sys\n"
            "import json\n"
            "import pandas as pd\n"
            "from IPython.display import display, Image\n\n"
            "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "if str(PROJECT_ROOT) not in sys.path:\n"
            "    sys.path.insert(0, str(PROJECT_ROOT))\n\n"
            "from src.analysis import (\n"
            "    load_and_prepare, prevalence_tables, run_analysis, FEATURE_COLUMNS\n"
            ")\n"
            "PROJECT_ROOT\n"
        ),
        markdown_cell("## 2. Load and validate the official dataset"),
        code_cell(
            "raw_path = PROJECT_ROOT / 'data/raw/cdc_diabetes_health_indicators.csv'\n"
            "raw = pd.read_csv(raw_path)\n"
            "print(f'Shape: {raw.shape[0]:,} rows x {raw.shape[1]} columns')\n"
            "display(raw.head())\n"
            "print('Missing values:', raw.isna().sum().sum())\n"
            "print('Duplicate rows:', raw.duplicated().sum())\n"
            "print('Duplicate IDs:', raw['ID'].duplicated().sum())\n"
        ),
        markdown_cell("## 3. Preparation and readable labels"),
        code_cell(
            "df, audit = load_and_prepare(raw_path)\n"
            "display(pd.Series(audit, name='audit'))\n"
            "display(df[['ID', 'Diabetes_label', 'Age_group', 'BMI_group', 'General_health_label']].head())\n"
        ),
        markdown_cell("## 4. Statistical summary"),
        code_cell(
            "numeric = ['BMI', 'MentHlth', 'PhysHlth', 'GenHlth', 'Age', 'Education', 'Income']\n"
            "display(df[numeric].describe().T.round(2))\n"
            "print('Positive-class prevalence:', f\"{df['Diabetes_binary'].mean() * 100:.1f}%\")\n"
        ),
        markdown_cell("## 5. Run the complete reproducible pipeline"),
        code_cell(
            "processed, findings = run_analysis()\n"
            "print('Best model:', findings['modeling']['best_model'])\n"
            "display(pd.Series(findings['modeling']['final_test_metrics']))\n"
        ),
        markdown_cell("## 6. Class distribution"),
        code_cell("display(Image(filename=str(PROJECT_ROOT / 'outputs/charts/01_class_distribution.png')))\n"),
        markdown_cell(
            "The positive class is only 13.9% of the sample. Accuracy alone is therefore insufficient; PR-AUC, recall, precision, F1, balanced accuracy, and ROC-AUC are also reported."
        ),
        markdown_cell("## 7. Age and BMI patterns"),
        code_cell(
            "display(Image(filename=str(PROJECT_ROOT / 'outputs/charts/02_prevalence_by_age.png')))\n"
            "display(Image(filename=str(PROJECT_ROOT / 'outputs/charts/03_prevalence_by_bmi.png')))\n"
        ),
        markdown_cell(
            "Observed prevalence increases across age and BMI categories. These are unadjusted survey associations and do not establish causal effects for individuals."
        ),
        markdown_cell("## 8. Health-indicator patterns"),
        code_cell(
            "display(Image(filename=str(PROJECT_ROOT / 'outputs/charts/04_prevalence_by_health_indicator.png')))\n"
            "display(Image(filename=str(PROJECT_ROOT / 'outputs/charts/05_prevalence_by_general_health.png')))\n"
        ),
        markdown_cell(
            "High blood pressure, difficulty walking, cardiovascular history, and poorer self-rated general health are associated with higher observed prevalence. Confounding and reverse causality remain possible."
        ),
        markdown_cell("## 9. Correlations"),
        code_cell(
            "display(Image(filename=str(PROJECT_ROOT / 'outputs/charts/06_target_correlations.png')))\n"
            "display(Image(filename=str(PROJECT_ROOT / 'outputs/charts/07_feature_correlation_heatmap.png')))\n"
        ),
        markdown_cell(
            "Correlations summarize linear association. Related health-status variables overlap, and correlation does not imply causation."
        ),
        markdown_cell("## 10. Model comparison and validation curves"),
        code_cell(
            "comparison = pd.read_csv(PROJECT_ROOT / 'outputs/tables/validation_model_comparison.csv')\n"
            "display(comparison.style.format({c: '{:.3f}' for c in comparison.columns if c != 'model'}))\n"
            "display(Image(filename=str(PROJECT_ROOT / 'outputs/charts/08_model_comparison.png')))\n"
            "display(Image(filename=str(PROJECT_ROOT / 'outputs/charts/09_validation_roc_curves.png')))\n"
            "display(Image(filename=str(PROJECT_ROOT / 'outputs/charts/10_validation_pr_curves.png')))\n"
        ),
        markdown_cell(
            "The model is selected by validation PR-AUC. The test set remains untouched until after model selection and refitting."
        ),
        markdown_cell("## 11. Final held-out performance"),
        code_cell(
            "display(Image(filename=str(PROJECT_ROOT / 'outputs/charts/11_final_confusion_matrix.png')))\n"
            "display(pd.read_csv(PROJECT_ROOT / 'outputs/tables/final_test_metrics.csv'))\n"
        ),
        markdown_cell(
            "The selected model achieves high recall but low precision at threshold 0.5, producing many false positives. Threshold changes must be decided for a defined clinical workflow and never tuned on the test set."
        ),
        markdown_cell("## 12. Predictive feature importance"),
        code_cell(
            "display(Image(filename=str(PROJECT_ROOT / 'outputs/charts/12_permutation_importance.png')))\n"
            "display(pd.read_csv(PROJECT_ROOT / 'outputs/tables/permutation_importance.csv').head(12))\n"
        ),
        markdown_cell(
            "Permutation importance is model-agnostic and predictive, not causal. Correlated features can share or mask importance."
        ),
        markdown_cell(
            "## 13. Conclusions\n\n"
            "1. Class imbalance makes accuracy alone misleading.\n"
            "2. Age, BMI, general health, blood pressure, and mobility show strong descriptive patterns.\n"
            "3. HistGradientBoosting provides the best validation PR-AUC.\n"
            "4. The untouched test set shows useful ranking performance and high recall, but many false positives.\n"
            "5. The model is not clinically validated and must not be used for diagnosis.\n\n"
            "### Next steps\n"
            "Evaluate calibration and subgroup fairness, define a real clinical use case, select thresholds with professionals, and validate prospectively on recent independent data."
        ),
        markdown_cell(
            "## Sources\n\n"
            "- UCI dataset: https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators\n"
            "- DOI: https://doi.org/10.24432/C53919\n"
            "- CDC BRFSS 2014: https://www.cdc.gov/brfss/annual_data/annual_2014.html"
        ),
    ]
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10+"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    output.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    return output


if __name__ == "__main__":
    created = build_notebook()
    print(f"Notebook created: {created}")

