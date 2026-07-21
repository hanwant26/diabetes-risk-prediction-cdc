"""End-to-end EDA and diabetes risk-classification pipeline.

This project uses CDC BRFSS-derived survey data distributed through the UCI
Machine Learning Repository. The model is educational and must not be used as
a medical diagnosis or a substitute for professional healthcare.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-diabetes-project")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "cdc_diabetes_health_indicators.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cdc_diabetes_health_indicators_processed.csv"
CHART_DIR = PROJECT_ROOT / "outputs" / "charts"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FINDINGS_PATH = PROJECT_ROOT / "outputs" / "findings.json"
PREDICTIONS_PATH = PROJECT_ROOT / "outputs" / "test_predictions.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "best_diabetes_risk_model.joblib"
MODEL_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"

TARGET = "Diabetes_binary"
ID_COLUMN = "ID"
FEATURE_COLUMNS = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "BMI",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "DiffWalk",
    "Sex",
    "Age",
    "Education",
    "Income",
]

AGE_LABELS = {
    1: "18-24",
    2: "25-29",
    3: "30-34",
    4: "35-39",
    5: "40-44",
    6: "45-49",
    7: "50-54",
    8: "55-59",
    9: "60-64",
    10: "65-69",
    11: "70-74",
    12: "75-79",
    13: "80+",
}
GENERAL_HEALTH_LABELS = {
    1: "Excellent",
    2: "Very good",
    3: "Good",
    4: "Fair",
    5: "Poor",
}
EDUCATION_LABELS = {
    1: "No school / kindergarten",
    2: "Grades 1-8",
    3: "Grades 9-11",
    4: "High school graduate",
    5: "Some college",
    6: "College graduate",
}
INCOME_LABELS = {
    1: "Under $10k",
    2: "$10k-$15k",
    3: "$15k-$20k",
    4: "$20k-$25k",
    5: "$25k-$35k",
    6: "$35k-$50k",
    7: "$50k-$75k",
    8: "$75k+",
}

FEATURE_LABELS = {
    "HighBP": "High blood pressure",
    "HighChol": "High cholesterol",
    "CholCheck": "Cholesterol check",
    "BMI": "BMI",
    "Smoker": "Smoking history",
    "Stroke": "Stroke history",
    "HeartDiseaseorAttack": "Heart disease / attack",
    "PhysActivity": "Recent physical activity",
    "Fruits": "Daily fruit consumption",
    "Veggies": "Daily vegetable consumption",
    "HvyAlcoholConsump": "Heavy alcohol consumption",
    "AnyHealthcare": "Healthcare coverage",
    "NoDocbcCost": "Could not see doctor due to cost",
    "GenHlth": "General health rating",
    "MentHlth": "Poor mental-health days",
    "PhysHlth": "Poor physical-health days",
    "DiffWalk": "Difficulty walking",
    "Sex": "Sex",
    "Age": "Age group",
    "Education": "Education level",
    "Income": "Income level",
}

TEAL = "#007C83"
DARK_TEAL = "#00565B"
BLUE = "#3A7CA5"
DARK = "#253237"
GREY = "#D9E2E3"
PALE_TEAL = "#B9E3E4"
ORANGE = "#F28E2B"
RED = "#D1495B"


def configure_style() -> None:
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": GREY,
            "axes.titleweight": "bold",
            "axes.titlecolor": DARK,
            "axes.labelcolor": DARK,
            "xtick.color": DARK,
            "ytick.color": DARK,
            "font.family": "DejaVu Sans",
            "savefig.dpi": 180,
            "savefig.bbox": "tight",
        }
    )


def load_and_prepare(path: Path | str = RAW_DATA_PATH) -> tuple[pd.DataFrame, dict]:
    """Load the source, validate its schema, and add readable labels."""
    df = pd.read_csv(path)
    expected = [ID_COLUMN, TARGET, *FEATURE_COLUMNS]
    missing_columns = set(expected).difference(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")
    df = df[expected].copy()

    audit = {
        "rows": int(len(df)),
        "source_columns": int(len(df.columns)),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_ids": int(df[ID_COLUMN].duplicated().sum()),
        "target_values": sorted(int(x) for x in df[TARGET].unique()),
    }
    if audit["duplicate_ids"]:
        raise ValueError("Duplicate patient IDs detected.")
    if set(df[TARGET].unique()) != {0, 1}:
        raise ValueError("Target must contain only 0 and 1.")
    if df[FEATURE_COLUMNS].isna().any().any():
        raise ValueError("Unexpected missing values in model features.")

    binary_columns = [
        "HighBP", "HighChol", "CholCheck", "Smoker", "Stroke",
        "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
        "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "DiffWalk", "Sex",
    ]
    invalid_binary = {
        column: sorted(df.loc[~df[column].isin([0, 1]), column].unique().tolist())
        for column in binary_columns
        if not df[column].isin([0, 1]).all()
    }
    if invalid_binary:
        raise ValueError(f"Invalid binary values: {invalid_binary}")

    df["Age_group"] = df["Age"].map(AGE_LABELS)
    df["General_health_label"] = df["GenHlth"].map(GENERAL_HEALTH_LABELS)
    df["Education_label"] = df["Education"].map(EDUCATION_LABELS)
    df["Income_label"] = df["Income"].map(INCOME_LABELS)
    df["BMI_group"] = pd.cut(
        df["BMI"],
        bins=[-np.inf, 18.5, 25, 30, 35, 40, np.inf],
        labels=["Underweight", "Healthy range", "Overweight", "Obesity I", "Obesity II", "Obesity III"],
        right=False,
    )
    df["Diabetes_label"] = df[TARGET].map({0: "No diabetes", 1: "Prediabetes or diabetes"})
    return df, audit


def build_models() -> dict[str, object]:
    return {
        "Logistic Regression": Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        solver="lbfgs",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=100,
            class_weight="balanced",
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=14,
            min_samples_leaf=20,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=120,
            learning_rate=0.08,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=42,
        ),
    }


def _fit_model(name: str, model: object, X: pd.DataFrame, y: pd.Series) -> object:
    if name == "HistGradientBoosting":
        weights = compute_sample_weight(class_weight="balanced", y=y)
        model.fit(X, y, sample_weight=weights)
    else:
        model.fit(X, y)
    return model


def classification_metrics(y_true: pd.Series, probability: np.ndarray, threshold: float = 0.5) -> dict:
    predicted = (probability >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "pr_auc": float(average_precision_score(y_true, probability)),
    }


def split_dataset(df: pd.DataFrame) -> dict[str, pd.DataFrame | pd.Series]:
    X = df[FEATURE_COLUMNS]
    y = df[TARGET]
    ids = df[ID_COLUMN]
    X_train, X_temp, y_train, y_temp, id_train, id_temp = train_test_split(
        X, y, ids, test_size=0.30, stratify=y, random_state=42
    )
    X_valid, X_test, y_valid, y_test, id_valid, id_test = train_test_split(
        X_temp, y_temp, id_temp, test_size=0.50, stratify=y_temp, random_state=42
    )
    return {
        "X_train": X_train,
        "y_train": y_train,
        "id_train": id_train,
        "X_valid": X_valid,
        "y_valid": y_valid,
        "id_valid": id_valid,
        "X_test": X_test,
        "y_test": y_test,
        "id_test": id_test,
    }


def train_and_evaluate(df: pd.DataFrame) -> dict:
    """Train candidates, select on validation PR-AUC, and test once."""
    split = split_dataset(df)
    models = build_models()
    validation_rows = []
    validation_predictions: dict[str, np.ndarray] = {}

    for name, candidate in models.items():
        fitted = _fit_model(name, clone(candidate), split["X_train"], split["y_train"])
        probability = fitted.predict_proba(split["X_valid"])[:, 1]
        validation_predictions[name] = probability
        metrics = classification_metrics(split["y_valid"], probability)
        validation_rows.append({"model": name, **metrics})

    validation_table = pd.DataFrame(validation_rows).sort_values("pr_auc", ascending=False, ignore_index=True)
    best_name = str(validation_table.iloc[0]["model"])

    X_development = pd.concat([split["X_train"], split["X_valid"]])
    y_development = pd.concat([split["y_train"], split["y_valid"]])
    best_model = _fit_model(best_name, clone(models[best_name]), X_development, y_development)
    test_probability = best_model.predict_proba(split["X_test"])[:, 1]
    test_prediction = (test_probability >= 0.5).astype(int)
    test_metrics = classification_metrics(split["y_test"], test_probability)
    test_confusion = confusion_matrix(split["y_test"], test_prediction)

    sample_size = min(10000, len(split["X_test"]))
    sample_indices = split["X_test"].sample(sample_size, random_state=42).index
    importance = permutation_importance(
        best_model,
        split["X_test"].loc[sample_indices],
        split["y_test"].loc[sample_indices],
        scoring="average_precision",
        n_repeats=5,
        random_state=42,
        n_jobs=-1,
    )
    importance_table = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "feature_label": [FEATURE_LABELS[x] for x in FEATURE_COLUMNS],
            "importance_mean": importance.importances_mean,
            "importance_std": importance.importances_std,
        }
    ).sort_values("importance_mean", ascending=False, ignore_index=True)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    model_metadata = {
        "model": best_name,
        "selection_metric": "Validation precision-recall AUC",
        "decision_threshold": 0.5,
        "features": FEATURE_COLUMNS,
        "target": TARGET,
        "positive_class": "Prediabetes or diabetes",
        "training_rows_after_refit": int(len(X_development)),
        "test_rows": int(len(split["X_test"])),
        "random_state": 42,
        "medical_use_warning": "Educational risk classification only; not a diagnostic device.",
    }
    MODEL_METADATA_PATH.write_text(json.dumps(model_metadata, indent=2), encoding="utf-8")

    predictions = pd.DataFrame(
        {
            ID_COLUMN: split["id_test"].to_numpy(),
            "actual": split["y_test"].to_numpy(),
            "predicted": test_prediction,
            "probability_positive": test_probability,
        }
    )
    predictions.to_csv(PREDICTIONS_PATH, index=False)

    return {
        "split": split,
        "validation_table": validation_table,
        "validation_predictions": validation_predictions,
        "best_name": best_name,
        "best_model": best_model,
        "test_probability": test_probability,
        "test_prediction": test_prediction,
        "test_metrics": test_metrics,
        "test_confusion": test_confusion,
        "importance_table": importance_table,
        "model_metadata": model_metadata,
    }


def _save_figure(fig: plt.Figure, filename: str) -> None:
    path = CHART_DIR / filename
    temporary = path.with_name(f"{path.stem}.tmp{path.suffix}")
    fig.savefig(temporary, facecolor="white")
    temporary.replace(path)
    if temporary.exists():
        temporary.unlink()
    plt.close(fig)


def prevalence_tables(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    age_order = list(AGE_LABELS.values())
    age = (
        df.groupby("Age_group", observed=True)[TARGET]
        .agg(respondents="size", positive="sum", prevalence="mean")
        .reindex(age_order)
        .reset_index()
    )
    age["prevalence_percent"] = age["prevalence"] * 100

    bmi_order = ["Underweight", "Healthy range", "Overweight", "Obesity I", "Obesity II", "Obesity III"]
    bmi = (
        df.groupby("BMI_group", observed=True)[TARGET]
        .agg(respondents="size", positive="sum", prevalence="mean")
        .reindex(bmi_order)
        .reset_index()
    )
    bmi["prevalence_percent"] = bmi["prevalence"] * 100

    health_order = list(GENERAL_HEALTH_LABELS.values())
    general_health = (
        df.groupby("General_health_label", observed=True)[TARGET]
        .agg(respondents="size", positive="sum", prevalence="mean")
        .reindex(health_order)
        .reset_index()
    )
    general_health["prevalence_percent"] = general_health["prevalence"] * 100

    factors = [
        "HighBP", "HighChol", "Smoker", "Stroke", "HeartDiseaseorAttack",
        "PhysActivity", "DiffWalk", "NoDocbcCost",
    ]
    risk_rows = []
    for feature in factors:
        absent = float(df.loc[df[feature].eq(0), TARGET].mean())
        present = float(df.loc[df[feature].eq(1), TARGET].mean())
        risk_rows.append(
            {
                "feature": feature,
                "feature_label": FEATURE_LABELS[feature],
                "prevalence_absent": absent,
                "prevalence_present": present,
                "difference_percentage_points": (present - absent) * 100,
                "prevalence_ratio_present_vs_absent": present / absent if absent else np.nan,
            }
        )
    risk_factors = pd.DataFrame(risk_rows).sort_values(
        "difference_percentage_points", ascending=False, key=lambda s: s.abs(), ignore_index=True
    )
    return {"age": age, "bmi": bmi, "general_health": general_health, "risk_factors": risk_factors}


def create_charts(df: pd.DataFrame, modeling: dict, tables: dict[str, pd.DataFrame]) -> None:
    configure_style()
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    counts = df[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(9, 6))
    wedges, _, autotexts = ax.pie(
        counts,
        labels=["No diabetes", "Prediabetes or diabetes"],
        autopct=lambda p: f"{p:.1f}%\n({int(round(p / 100 * counts.sum())):,})",
        startangle=90,
        colors=[PALE_TEAL, TEAL],
        pctdistance=0.76,
        wedgeprops={"width": 0.42, "edgecolor": "white", "linewidth": 2},
        textprops={"fontsize": 12},
    )
    for i, text in enumerate(autotexts):
        text.set_color(DARK if i == 0 else "white")
        text.set_weight("bold")
    ax.text(0, 0, f"{len(df):,}\nrespondents", ha="center", va="center", fontsize=17, weight="bold", color=DARK)
    ax.set_title("The positive class is a minority of the survey sample", pad=18)
    _save_figure(fig, "01_class_distribution.png")

    age = tables["age"]
    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.bar(age["Age_group"], age["prevalence_percent"], color=[PALE_TEAL] * 8 + [TEAL] * 5)
    ax.bar_label(bars, labels=[f"{v:.1f}%" for v in age["prevalence_percent"]], padding=3, fontsize=9)
    ax.set_title("Observed diabetes prevalence rises across age groups")
    ax.set_xlabel("Age group")
    ax.set_ylabel("Prediabetes or diabetes prevalence (%)")
    ax.tick_params(axis="x", rotation=35)
    ax.set_ylim(0, age["prevalence_percent"].max() * 1.18)
    sns.despine(ax=ax)
    _save_figure(fig, "02_prevalence_by_age.png")

    bmi = tables["bmi"]
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(bmi["BMI_group"], bmi["prevalence_percent"], color=[BLUE, PALE_TEAL, GREY, ORANGE, ORANGE, RED])
    ax.bar_label(bars, labels=[f"{v:.1f}%" for v in bmi["prevalence_percent"]], padding=4, fontsize=10)
    ax.set_title("Observed prevalence increases across higher BMI categories")
    ax.set_xlabel("BMI category")
    ax.set_ylabel("Prediabetes or diabetes prevalence (%)")
    ax.tick_params(axis="x", rotation=25)
    ax.set_ylim(0, bmi["prevalence_percent"].max() * 1.2)
    sns.despine(ax=ax)
    _save_figure(fig, "03_prevalence_by_bmi.png")

    risk = tables["risk_factors"].sort_values("difference_percentage_points")
    y = np.arange(len(risk))
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.barh(y - 0.18, risk["prevalence_absent"] * 100, height=0.35, color=GREY, label="Indicator absent")
    ax.barh(y + 0.18, risk["prevalence_present"] * 100, height=0.35, color=TEAL, label="Indicator present")
    ax.set_yticks(y, risk["feature_label"])
    ax.set_xlabel("Prediabetes or diabetes prevalence (%)")
    ax.set_title("Health indicators show large prevalence differences")
    ax.legend(frameon=False, loc="lower right")
    sns.despine(ax=ax)
    _save_figure(fig, "04_prevalence_by_health_indicator.png")

    health = tables["general_health"]
    fig, ax = plt.subplots(figsize=(9.5, 6))
    bars = ax.bar(health["General_health_label"], health["prevalence_percent"], color=[PALE_TEAL, GREY, BLUE, ORANGE, RED])
    ax.bar_label(bars, labels=[f"{v:.1f}%" for v in health["prevalence_percent"]], padding=4, fontsize=11)
    ax.set_title("Poorer self-rated health is linked to higher prevalence")
    ax.set_xlabel("Self-rated general health")
    ax.set_ylabel("Prediabetes or diabetes prevalence (%)")
    ax.set_ylim(0, health["prevalence_percent"].max() * 1.18)
    sns.despine(ax=ax)
    _save_figure(fig, "05_prevalence_by_general_health.png")

    correlations = df[[TARGET, *FEATURE_COLUMNS]].corr(numeric_only=True)[TARGET].drop(TARGET)
    correlations = correlations.reindex(correlations.abs().sort_values().index)
    fig, ax = plt.subplots(figsize=(10, 8))
    colors_list = [BLUE if value < 0 else TEAL for value in correlations]
    bars = ax.barh([FEATURE_LABELS[x] for x in correlations.index], correlations.values, color=colors_list)
    ax.axvline(0, color=DARK, linewidth=0.8)
    ax.bar_label(bars, labels=[f"{v:.2f}" for v in correlations.values], padding=4, fontsize=9)
    ax.set_xlabel("Pearson correlation with binary target")
    ax.set_title("General health, blood pressure, BMI, and age lead correlations")
    ax.set_xlim(min(-0.18, correlations.min() * 1.35), max(0.40, correlations.max() * 1.25))
    sns.despine(ax=ax)
    _save_figure(fig, "06_target_correlations.png")

    top_features = correlations.abs().nlargest(9).index.tolist()
    readable = {x: FEATURE_LABELS[x] for x in top_features}
    corr_matrix = df[top_features].corr().rename(index=readable, columns=readable)
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        cmap=sns.diverging_palette(240, 10, as_cmap=True),
        center=0,
        vmin=-1,
        vmax=1,
        annot=True,
        fmt=".2f",
        linewidths=0.5,
        cbar_kws={"label": "Pearson correlation"},
        ax=ax,
    )
    ax.set_title("Related health indicators contain overlapping information", pad=16)
    fig.tight_layout()
    _save_figure(fig, "07_feature_correlation_heatmap.png")

    comparison = modeling["validation_table"].copy().sort_values("pr_auc")
    metrics = ["roc_auc", "pr_auc", "recall", "f1"]
    labels = ["ROC-AUC", "PR-AUC", "Recall", "F1"]
    fig, ax = plt.subplots(figsize=(11, 7))
    y = np.arange(len(comparison))
    height = 0.18
    palette = [TEAL, BLUE, ORANGE, DARK]
    for i, (metric, label, color) in enumerate(zip(metrics, labels, palette)):
        ax.barh(y + (i - 1.5) * height, comparison[metric], height=height, label=label, color=color)
    ax.set_yticks(y, comparison["model"])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Validation score")
    ax.set_title("Validation metrics balance discrimination and minority-class detection")
    ax.legend(frameon=False, ncol=4, loc="lower right")
    sns.despine(ax=ax)
    _save_figure(fig, "08_model_comparison.png")

    y_valid = modeling["split"]["y_valid"]
    fig, ax = plt.subplots(figsize=(9, 7))
    for i, row in modeling["validation_table"].iterrows():
        name = row["model"]
        fpr, tpr, _ = roc_curve(y_valid, modeling["validation_predictions"][name])
        ax.plot(fpr, tpr, linewidth=2, label=f"{name} ({row['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#777777", label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Validation ROC curves")
    ax.legend(frameon=False, fontsize=10, loc="lower right")
    sns.despine(ax=ax)
    _save_figure(fig, "09_validation_roc_curves.png")

    baseline = float(y_valid.mean())
    fig, ax = plt.subplots(figsize=(9, 7))
    for _, row in modeling["validation_table"].iterrows():
        name = row["model"]
        precision, recall, _ = precision_recall_curve(y_valid, modeling["validation_predictions"][name])
        ax.plot(recall, precision, linewidth=2, label=f"{name} ({row['pr_auc']:.3f})")
    ax.axhline(baseline, linestyle="--", color="#777777", label=f"Positive-class baseline ({baseline:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Validation precision-recall curves")
    ax.legend(frameon=False, fontsize=10, loc="upper right")
    sns.despine(ax=ax)
    _save_figure(fig, "10_validation_pr_curves.png")

    cm = modeling["test_confusion"]
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt=",d",
        cmap=sns.light_palette(TEAL, as_cmap=True),
        cbar=False,
        xticklabels=["No diabetes", "Prediabetes / diabetes"],
        yticklabels=["No diabetes", "Prediabetes / diabetes"],
        ax=ax,
    )
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title(f"Final test confusion matrix - {modeling['best_name']}")
    fig.tight_layout()
    _save_figure(fig, "11_final_confusion_matrix.png")

    importance = modeling["importance_table"].head(12).sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(importance["feature_label"], importance["importance_mean"], xerr=importance["importance_std"], color=TEAL, ecolor=DARK, capsize=3)
    ax.set_xlabel("Decrease in test-sample PR-AUC after permutation")
    ax.set_title("Model-agnostic permutation importance")
    ax.text(0.99, 0.02, "Importance is predictive, not causal", transform=ax.transAxes, ha="right", fontsize=10, color=DARK)
    sns.despine(ax=ax)
    _save_figure(fig, "12_permutation_importance.png")


def write_tables(df: pd.DataFrame, audit: dict, modeling: dict, tables: dict[str, pd.DataFrame]) -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    data_quality = pd.DataFrame(
        [
            ("Rows", audit["rows"]),
            ("Source columns", audit["source_columns"]),
            ("Missing values", audit["missing_values"]),
            ("Duplicate rows", audit["duplicate_rows"]),
            ("Duplicate IDs", audit["duplicate_ids"]),
        ],
        columns=["check", "value"],
    )
    descriptive = df[["BMI", "MentHlth", "PhysHlth", "GenHlth", "Age", "Education", "Income"]].describe().T.reset_index(names="feature")
    confusion = pd.DataFrame(
        modeling["test_confusion"],
        index=["actual_0", "actual_1"],
        columns=["predicted_0", "predicted_1"],
    ).reset_index(names="actual_class")
    final_metrics = pd.DataFrame([{"model": modeling["best_name"], "split": "held-out test", **modeling["test_metrics"]}])

    outputs = {
        "data_quality.csv": data_quality,
        "descriptive_statistics.csv": descriptive,
        "prevalence_by_age.csv": tables["age"],
        "prevalence_by_bmi.csv": tables["bmi"],
        "prevalence_by_general_health.csv": tables["general_health"],
        "health_indicator_prevalence.csv": tables["risk_factors"],
        "validation_model_comparison.csv": modeling["validation_table"],
        "final_test_metrics.csv": final_metrics,
        "final_confusion_matrix.csv": confusion,
        "permutation_importance.csv": modeling["importance_table"],
    }
    for filename, table in outputs.items():
        table.to_csv(TABLE_DIR / filename, index=False)


def build_findings(df: pd.DataFrame, audit: dict, modeling: dict, tables: dict[str, pd.DataFrame]) -> dict:
    positive = int(df[TARGET].sum())
    prevalence = float(df[TARGET].mean())
    risk = tables["risk_factors"].set_index("feature")
    age = tables["age"]
    bmi = tables["bmi"]
    health = tables["general_health"]
    importance = modeling["importance_table"]

    return {
        "project_title": "Diabetes Risk Prediction using CDC Health Indicators",
        "author": "Hanwant Singh",
        "dataset": {
            "rows": int(len(df)),
            "source_columns": 23,
            "model_features": len(FEATURE_COLUMNS),
            "positive_records": positive,
            "negative_records": int(len(df) - positive),
            "positive_prevalence_percent": round(prevalence * 100, 1),
            "source_url": "https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators",
            "doi": "10.24432/C53919",
            "underlying_source": "CDC 2014 Behavioral Risk Factor Surveillance System",
        },
        "quality": audit,
        "splits": {
            "training_rows": int(len(modeling["split"]["X_train"])),
            "validation_rows": int(len(modeling["split"]["X_valid"])),
            "test_rows": int(len(modeling["split"]["X_test"])),
            "method": "70% train, 15% validation, 15% test; stratified; random_state=42",
        },
        "eda": {
            "youngest_age_group_prevalence_percent": round(float(age.iloc[0]["prevalence_percent"]), 1),
            "highest_age_group": str(age.loc[age["prevalence"].idxmax(), "Age_group"]),
            "highest_age_prevalence_percent": round(float(age["prevalence_percent"].max()), 1),
            "healthy_bmi_prevalence_percent": round(float(bmi.loc[bmi["BMI_group"].eq("Healthy range"), "prevalence_percent"].iloc[0]), 1),
            "obesity_iii_prevalence_percent": round(float(bmi.loc[bmi["BMI_group"].eq("Obesity III"), "prevalence_percent"].iloc[0]), 1),
            "excellent_health_prevalence_percent": round(float(health.iloc[0]["prevalence_percent"]), 1),
            "poor_health_prevalence_percent": round(float(health.iloc[-1]["prevalence_percent"]), 1),
            "high_bp_present_prevalence_percent": round(float(risk.loc["HighBP", "prevalence_present"] * 100), 1),
            "high_bp_absent_prevalence_percent": round(float(risk.loc["HighBP", "prevalence_absent"] * 100), 1),
            "difficulty_walking_present_prevalence_percent": round(float(risk.loc["DiffWalk", "prevalence_present"] * 100), 1),
            "difficulty_walking_absent_prevalence_percent": round(float(risk.loc["DiffWalk", "prevalence_absent"] * 100), 1),
        },
        "modeling": {
            "selection_metric": "Validation precision-recall AUC",
            "best_model": modeling["best_name"],
            "decision_threshold": 0.5,
            "validation_results": [
                {
                    key: (str(value) if key == "model" else round(float(value), 4))
                    for key, value in row.items()
                }
                for row in modeling["validation_table"].to_dict(orient="records")
            ],
            "final_test_metrics": {key: round(float(value), 4) for key, value in modeling["test_metrics"].items()},
            "confusion_matrix": modeling["test_confusion"].astype(int).tolist(),
            "top_predictive_features": importance.head(8)["feature_label"].tolist(),
        },
        "conclusions": [
            "The positive class represents a minority of the sample, so accuracy alone is misleading.",
            "Observed prevalence increases with age, BMI category, poorer self-rated health, high blood pressure, and difficulty walking.",
            "The selected model improves substantially over the positive-class PR-AUC baseline, but false positives remain common at the 0.5 threshold.",
            "Permutation importance identifies predictive signals, not causal or clinical risk factors.",
            "The model is educational and population-specific; it is not validated for diagnosis or individual medical decisions.",
        ],
    }


def run_analysis() -> tuple[pd.DataFrame, dict]:
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)

    df, audit = load_and_prepare()
    tables = prevalence_tables(df)
    modeling = train_and_evaluate(df)
    create_charts(df, modeling, tables)
    write_tables(df, audit, modeling, tables)
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    findings = build_findings(df, audit, modeling, tables)
    FINDINGS_PATH.write_text(json.dumps(findings, indent=2), encoding="utf-8")
    return df, findings


if __name__ == "__main__":
    data, summary = run_analysis()
    print(f"Analysis complete: {len(data):,} health survey records")
    print(f"Best model: {summary['modeling']['best_model']}")
    print(f"Report inputs: {CHART_DIR}")
