"""Generate the structured PDF report for the diabetes project."""

from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch, mm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FINDINGS_PATH = PROJECT_ROOT / "outputs" / "findings.json"
CHART_DIR = PROJECT_ROOT / "outputs" / "charts"
REPORT_PATH = PROJECT_ROOT / "report" / "Diabetes_Risk_Prediction_Report_Hanwant_Singh.pdf"

TEAL = colors.HexColor("#007C83")
DARK_TEAL = colors.HexColor("#00565B")
BLUE = colors.HexColor("#3A7CA5")
DARK = colors.HexColor("#253237")
GREY = colors.HexColor("#D9E2E3")
LIGHT_GREY = colors.HexColor("#F0F5F5")
PALE_TEAL = colors.HexColor("#E4F4F4")
ORANGE = colors.HexColor("#F28E2B")
RED = colors.HexColor("#D1495B")


def _page_header_footer(canvas, doc) -> None:
    canvas.saveState()
    if doc.page > 1:
        canvas.setFillColor(TEAL)
        canvas.rect(0, A4[1] - 8 * mm, A4[0], 8 * mm, fill=1, stroke=0)
        canvas.setFillColor(DARK)
        canvas.setFont("Helvetica", 8.5)
        canvas.drawString(18 * mm, 11 * mm, "Diabetes Risk Prediction - CDC Health Indicators")
        canvas.drawRightString(A4[0] - 18 * mm, 11 * mm, f"Page {doc.page}")
    canvas.restoreState()


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "cover_title": ParagraphStyle(
            "CoverTitle", parent=base["Title"], fontName="Helvetica-Bold",
            fontSize=27, leading=33, textColor=colors.white, alignment=TA_LEFT,
        ),
        "cover_subtitle": ParagraphStyle(
            "CoverSubtitle", parent=base["Normal"], fontName="Helvetica",
            fontSize=14, leading=20, textColor=colors.white, alignment=TA_LEFT,
        ),
        "h1": ParagraphStyle(
            "H1", parent=base["Heading1"], fontName="Helvetica-Bold",
            fontSize=20, leading=24, textColor=DARK, spaceBefore=4, spaceAfter=12,
        ),
        "h2": ParagraphStyle(
            "H2", parent=base["Heading2"], fontName="Helvetica-Bold",
            fontSize=13, leading=17, textColor=TEAL, spaceBefore=10, spaceAfter=6,
        ),
        "body": ParagraphStyle(
            "Body", parent=base["BodyText"], fontName="Helvetica",
            fontSize=10.2, leading=15.2, textColor=DARK, spaceAfter=8,
        ),
        "small": ParagraphStyle(
            "Small", parent=base["BodyText"], fontName="Helvetica",
            fontSize=8.4, leading=11.5, textColor=DARK,
        ),
        "callout": ParagraphStyle(
            "Callout", parent=base["BodyText"], fontName="Helvetica-Bold",
            fontSize=10.7, leading=15, textColor=DARK,
        ),
        "warning": ParagraphStyle(
            "Warning", parent=base["BodyText"], fontName="Helvetica-Bold",
            fontSize=10, leading=14, textColor=RED,
        ),
        "kpi_value": ParagraphStyle(
            "KPIValue", parent=base["BodyText"], fontName="Helvetica-Bold",
            fontSize=18, leading=21, textColor=TEAL, alignment=TA_CENTER,
        ),
        "kpi_label": ParagraphStyle(
            "KPILabel", parent=base["BodyText"], fontName="Helvetica",
            fontSize=8.4, leading=11, textColor=DARK, alignment=TA_CENTER,
        ),
    }


def _p(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(text, style)


def _chart(filename: str, max_width: float = 7.0 * inch, max_height: float = 4.5 * inch) -> Image:
    path = CHART_DIR / filename
    reader = ImageReader(str(path))
    width, height = reader.getSize()
    scale = min(max_width / width, max_height / height)
    return Image(str(path), width=width * scale, height=height * scale)


def _callout(text: str, style: ParagraphStyle, warning: bool = False) -> Table:
    background = colors.HexColor("#FDEBEC") if warning else PALE_TEAL
    border = RED if warning else TEAL
    table = Table([[_p(text, style)]], colWidths=[174 * mm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), background),
                ("BOX", (0, 0), (-1, -1), 0.7, border),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 9),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
            ]
        )
    )
    return table


def _kpi_table(findings: dict, styles: dict[str, ParagraphStyle]) -> Table:
    test = findings["modeling"]["final_test_metrics"]
    cells = [
        (f"{findings['dataset']['rows']:,}", "Survey records"),
        (f"{findings['dataset']['positive_prevalence_percent']:.1f}%", "Positive class"),
        (f"{test['roc_auc']:.3f}", "Test ROC-AUC"),
        (f"{test['recall'] * 100:.1f}%", "Positive-class recall"),
    ]
    data = [
        [_p(value, styles["kpi_value"]) for value, _ in cells],
        [_p(label, styles["kpi_label"]) for _, label in cells],
    ]
    table = Table(data, colWidths=[43.5 * mm] * 4, rowHeights=[12 * mm, 9 * mm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.white),
                ("BOX", (0, 0), (-1, -1), 0.7, GREY),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, GREY),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return table


def _quality_table(findings: dict) -> Table:
    quality = findings["quality"]
    rows = [
        ["Quality check", "Result"],
        ["Rows", f"{quality['rows']:,}"],
        ["Source columns", str(quality["source_columns"])],
        ["Missing values", str(quality["missing_values"])],
        ["Duplicate rows", str(quality["duplicate_rows"])],
        ["Duplicate IDs", str(quality["duplicate_ids"])],
        ["Target values", "0 and 1"],
    ]
    table = Table(rows, colWidths=[105 * mm, 45 * mm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), DARK),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_GREY]),
                ("LINEBELOW", (0, 0), (-1, -1), 0.4, GREY),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return table


def _model_table(findings: dict) -> Table:
    header = ["Model", "ROC-AUC", "PR-AUC", "Recall", "F1"]
    rows = [header]
    for result in findings["modeling"]["validation_results"]:
        rows.append(
            [
                result["model"],
                f"{result['roc_auc']:.3f}",
                f"{result['pr_auc']:.3f}",
                f"{result['recall']:.3f}",
                f"{result['f1']:.3f}",
            ]
        )
    table = Table(rows, colWidths=[62 * mm, 25 * mm, 25 * mm, 25 * mm, 25 * mm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), DARK),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_GREY]),
                ("LINEBELOW", (0, 0), (-1, -1), 0.4, GREY),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return table


def build_report(findings_path: Path | str = FINDINGS_PATH, output_path: Path | str = REPORT_PATH) -> Path:
    findings = json.loads(Path(findings_path).read_text(encoding="utf-8"))
    styles = _styles()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
        topMargin=16 * mm, bottomMargin=18 * mm, title=findings["project_title"],
        author=findings["author"], subject="Educational diabetes risk classification using CDC health indicators",
    )
    story = []

    cover = Table(
        [[
            _p("DIABETES<br/>RISK<br/>PREDICTION", styles["cover_title"]),
            _p(
                "CDC Health Indicators<br/><br/>End-to-end data analysis, model comparison, and interpretable classification",
                styles["cover_subtitle"],
            ),
        ]],
        colWidths=[84 * mm, 90 * mm], rowHeights=[138 * mm],
    )
    cover.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, 0), TEAL),
                ("BACKGROUND", (1, 0), (1, 0), DARK),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 14),
            ]
        )
    )
    story.extend(
        [
            Spacer(1, 28 * mm), cover, Spacer(1, 15 * mm),
            _p("Prepared by <b>Hanwant Singh</b>", styles["h2"]),
            _p("MCA (Data Science) | Applied healthcare analytics project", styles["body"]),
            _callout("Important: This project is educational. It is not a diagnostic tool and must not be used for individual medical decisions.", styles["warning"], warning=True),
            PageBreak(),
        ]
    )

    story.extend(
        [
            _p("Executive Summary", styles["h1"]),
            _p(
                "This project analyses 253,680 CDC health-survey records and builds a binary classifier for whether a respondent is recorded as having prediabetes or diabetes. It combines data-quality validation, exploratory analysis, stratified train-validation-test splitting, class-imbalance handling, four model candidates, held-out evaluation, and model-agnostic permutation importance.",
                styles["body"],
            ),
            Spacer(1, 4 * mm), _kpi_table(findings, styles), Spacer(1, 7 * mm),
            _p("Principal findings", styles["h2"]),
        ]
    )
    for item in findings["conclusions"]:
        story.append(_p(f"- {item}", styles["body"]))
    story.extend(
        [
            Spacer(1, 4 * mm),
            _callout(
                f"Selected model: {findings['modeling']['best_model']}. On the untouched test set it achieved ROC-AUC {findings['modeling']['final_test_metrics']['roc_auc']:.3f}, PR-AUC {findings['modeling']['final_test_metrics']['pr_auc']:.3f}, and recall {findings['modeling']['final_test_metrics']['recall'] * 100:.1f}%.",
                styles["callout"],
            ),
            PageBreak(),
        ]
    )

    story.extend(
        [
            _p("1. Dataset, Ethics, and Methodology", styles["h1"]),
            _p("Dataset scope", styles["h2"]),
            _p(
                "The UCI CDC Diabetes Health Indicators dataset is derived from the 2014 Behavioral Risk Factor Surveillance System. Each row represents one survey respondent. The binary target equals 1 when the record indicates prediabetes or diabetes and 0 otherwise. The model uses 21 demographic, behavioural, access-to-care, and health-status features; the respondent ID is excluded.",
                styles["body"],
            ),
            _p("Data-quality validation", styles["h2"]), _quality_table(findings), Spacer(1, 6 * mm),
            _p("Experimental design", styles["h2"]),
            _p(
                f"The data is split into {findings['splits']['training_rows']:,} training rows, {findings['splits']['validation_rows']:,} validation rows, and {findings['splits']['test_rows']:,} test rows. Splits are stratified so class proportions remain stable. Candidate models are selected using validation precision-recall AUC, which is more informative than accuracy when the positive class is uncommon. The selected model is refitted on training plus validation data and evaluated once on the untouched test set.",
                styles["body"],
            ),
            _p("Ethics and privacy", styles["h2"]),
            _p(
                "The dataset contains sensitive demographic variables, including sex, income, education, and age group. Predictive performance does not establish fairness. Before clinical or public-service deployment, subgroup calibration, error rates, external validation, informed consent, privacy controls, and professional oversight would be required.",
                styles["body"],
            ),
            PageBreak(),
        ]
    )

    story.extend(
        [
            _p("2. Target Distribution and Class Imbalance", styles["h1"]),
            _chart("01_class_distribution.png"), Spacer(1, 4 * mm),
            _callout(
                f"The positive class contains {findings['dataset']['positive_records']:,} records ({findings['dataset']['positive_prevalence_percent']:.1f}%). A classifier that predicts only the majority class would appear accurate while detecting no positive cases.",
                styles["callout"],
            ),
            Spacer(1, 5 * mm),
            _p(
                "Class-weighted learning is used for all candidate models. Model comparison includes balanced accuracy, precision, recall, F1, ROC-AUC, and PR-AUC. Recall is important for missed positive cases, while precision reveals how many positive predictions are correct.",
                styles["body"],
            ),
            PageBreak(),
        ]
    )

    eda = findings["eda"]
    story.extend(
        [
            _p("3. Age Pattern", styles["h1"]), _chart("02_prevalence_by_age.png"), Spacer(1, 4 * mm),
            _callout(
                f"Observed prevalence rises from {eda['youngest_age_group_prevalence_percent']:.1f}% for ages 18-24 to a peak of {eda['highest_age_prevalence_percent']:.1f}% in the {eda['highest_age_group']} group.",
                styles["callout"],
            ),
            Spacer(1, 5 * mm),
            _p(
                "This is an unadjusted survey association. Age is related to many other health and socioeconomic variables, so the chart does not isolate a causal effect.",
                styles["body"],
            ),
            PageBreak(),
            _p("4. BMI Pattern", styles["h1"]), _chart("03_prevalence_by_bmi.png"), Spacer(1, 4 * mm),
            _callout(
                f"Observed prevalence is {eda['healthy_bmi_prevalence_percent']:.1f}% in the healthy BMI range and {eda['obesity_iii_prevalence_percent']:.1f}% in the Obesity III category.",
                styles["callout"],
            ),
            Spacer(1, 5 * mm),
            _p(
                "BMI is a broad screening measure and does not capture body composition or individual clinical context. The pattern is descriptive and should not be used to diagnose a respondent.",
                styles["body"],
            ),
            PageBreak(),
        ]
    )

    story.extend(
        [
            _p("5. Health-Indicator Differences", styles["h1"]),
            _chart("04_prevalence_by_health_indicator.png"), Spacer(1, 4 * mm),
            _callout(
                f"High blood pressure is associated with {eda['high_bp_present_prevalence_percent']:.1f}% observed prevalence versus {eda['high_bp_absent_prevalence_percent']:.1f}% when absent. Difficulty walking shows {eda['difficulty_walking_present_prevalence_percent']:.1f}% versus {eda['difficulty_walking_absent_prevalence_percent']:.1f}%.",
                styles["callout"],
            ),
            Spacer(1, 5 * mm),
            _p(
                "These gaps are useful for exploration but are not adjusted risk ratios. Reverse causality, age, access to care, and other confounders may explain part of each difference.",
                styles["body"],
            ),
            PageBreak(),
            _p("6. Self-Rated General Health", styles["h1"]),
            _chart("05_prevalence_by_general_health.png"), Spacer(1, 4 * mm),
            _callout(
                f"Observed prevalence rises from {eda['excellent_health_prevalence_percent']:.1f}% among respondents reporting excellent health to {eda['poor_health_prevalence_percent']:.1f}% among those reporting poor health.",
                styles["callout"],
            ),
            Spacer(1, 5 * mm),
            _p(
                "General health is self-reported and may partly reflect existing disease burden. Its predictive value does not mean it is a modifiable causal driver.",
                styles["body"],
            ),
            PageBreak(),
        ]
    )

    story.extend(
        [
            _p("7. Correlations and Overlapping Information", styles["h1"]),
            _chart("06_target_correlations.png", max_height=4.3 * inch), Spacer(1, 4 * mm),
            _p(
                "General health rating, high blood pressure, BMI, difficulty walking, age group, and poor physical-health days have the strongest simple correlations with the binary target. Negative correlations for income, education, and physical activity reflect lower observed prevalence at higher values or when activity is present.",
                styles["body"],
            ),
            PageBreak(),
            _p("7. Correlations and Overlapping Information (continued)", styles["h1"]),
            _chart("07_feature_correlation_heatmap.png", max_height=4.3 * inch), Spacer(1, 4 * mm),
            _p(
                "Several health-status variables overlap. Poor physical health, difficulty walking, general health, age, and cardiovascular indicators are related, so individual coefficients or importance scores should not be interpreted independently as clinical effects.",
                styles["body"],
            ),
            PageBreak(),
        ]
    )

    story.extend(
        [
            _p("8. Model Comparison", styles["h1"]), _chart("08_model_comparison.png", max_height=3.9 * inch),
            Spacer(1, 4 * mm), _model_table(findings), Spacer(1, 5 * mm),
            _callout(
                f"{findings['modeling']['best_model']} achieved the highest validation PR-AUC and was selected before final test evaluation.",
                styles["callout"],
            ),
            PageBreak(),
        ]
    )

    curves = Table(
        [[
            _chart("09_validation_roc_curves.png", max_width=3.35 * inch, max_height=2.7 * inch),
            _chart("10_validation_pr_curves.png", max_width=3.35 * inch, max_height=2.7 * inch),
        ]],
        colWidths=[87 * mm, 87 * mm],
    )
    curves.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
    story.extend(
        [
            _p("9. Validation Curves", styles["h1"]), curves, Spacer(1, 7 * mm),
            _p(
                "ROC curves measure ranking across thresholds, while precision-recall curves focus more directly on positive-class performance. PR-AUC is compared with the positive-class prevalence baseline; every candidate substantially exceeds that baseline.",
                styles["body"],
            ),
            _callout(
                "Threshold choice changes the precision-recall trade-off. The report retains the fixed 0.5 threshold for transparent comparison rather than tuning it on the test set.",
                styles["callout"],
            ),
            PageBreak(),
        ]
    )

    test = findings["modeling"]["final_test_metrics"]
    cm = findings["modeling"]["confusion_matrix"]
    story.extend(
        [
            _p("10. Final Held-Out Test Performance", styles["h1"]),
            _chart("11_final_confusion_matrix.png", max_height=4.1 * inch), Spacer(1, 4 * mm),
            _callout(
                f"Test results: accuracy {test['accuracy']:.3f}, balanced accuracy {test['balanced_accuracy']:.3f}, precision {test['precision']:.3f}, recall {test['recall']:.3f}, F1 {test['f1']:.3f}, ROC-AUC {test['roc_auc']:.3f}, and PR-AUC {test['pr_auc']:.3f}.",
                styles["callout"],
            ),
            Spacer(1, 5 * mm),
            _p(
                f"At threshold 0.5, the model produces {cm[0][0]:,} true negatives, {cm[0][1]:,} false positives, {cm[1][0]:,} false negatives, and {cm[1][1]:,} true positives. High recall comes with low precision and many false positives. That trade-off could be unacceptable without clinical workflow design and prospective validation.",
                styles["body"],
            ),
            PageBreak(),
        ]
    )

    story.extend(
        [
            _p("11. Model Explainability", styles["h1"]),
            _chart("12_permutation_importance.png"), Spacer(1, 4 * mm),
            _callout(
                "Leading predictive features include " + ", ".join(findings["modeling"]["top_predictive_features"][:6]) + ".",
                styles["callout"],
            ),
            Spacer(1, 5 * mm),
            _p(
                "Permutation importance measures how much test-sample PR-AUC decreases when one feature is shuffled. Correlated variables can share or mask importance. A large score means the model relies on that feature for prediction, not that changing the feature would causally change diabetes risk.",
                styles["body"],
            ),
            PageBreak(),
        ]
    )

    story.extend(
        [
            _p("12. Recommendations, Limitations, and Conclusion", styles["h1"]),
            _p("Recommendations", styles["h2"]),
            _p(
                "- Use PR-AUC, recall, precision, calibration, and subgroup error rates together; never report accuracy alone.<br/>"
                "- Evaluate performance across age, sex, income, education, and other protected or sensitive groups.<br/>"
                "- Calibrate probabilities and select thresholds with clinicians and a defined use case.<br/>"
                "- Validate prospectively on recent, independent populations before considering operational use.<br/>"
                "- Keep human review, privacy protection, informed consent, and clear appeal mechanisms in any real deployment.",
                styles["body"],
            ),
            _p("Limitations", styles["h2"]),
            _p(
                "The data is self-reported, cross-sectional, US-specific, and based on a 2014 survey. The positive class combines prediabetes and diabetes. The public file does not provide a clinical diagnostic standard, time-to-event outcome, medication details, laboratory measurements, sampling-weight analysis, or external validation cohort. Associations may be confounded, and model performance may shift across populations and years.",
                styles["body"],
            ),
            _p("Conclusion", styles["h2"]),
            _p(
                "The project demonstrates a careful end-to-end healthcare data-science workflow: transparent data validation, imbalance-aware metrics, leakage-resistant model selection, untouched test evaluation, and non-causal explainability. HistGradientBoosting provides useful discrimination and high recall, but its low precision and population limitations prevent diagnostic interpretation.",
                styles["body"],
            ),
            _callout("Medical-use warning: This model is an educational portfolio artifact, not a medical device or diagnostic system.", styles["warning"], warning=True),
            Spacer(1, 5 * mm),
            _p("Sources", styles["h2"]),
            _p(
                "UCI dataset: https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators<br/>"
                "DOI: https://doi.org/10.24432/C53919<br/>"
                "Underlying CDC BRFSS 2014 source: https://www.cdc.gov/brfss/annual_data/annual_2014.html",
                styles["small"],
            ),
        ]
    )

    doc.build(story, onFirstPage=_page_header_footer, onLaterPages=_page_header_footer)
    return output


if __name__ == "__main__":
    generated = build_report()
    print(f"Report created: {generated}")

