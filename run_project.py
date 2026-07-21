"""Run the full diabetes risk-prediction project in one command."""

from src.analysis import run_analysis
from src.create_notebook import build_notebook
from src.create_report import build_report


if __name__ == "__main__":
    data, findings = run_analysis()
    notebook = build_notebook()
    report = build_report()
    print(f"Completed analysis for {len(data):,} health survey records.")
    print(f"Best model: {findings['modeling']['best_model']}")
    print(f"Notebook: {notebook}")
    print(f"Report: {report}")
    print("Educational project only - not a medical diagnosis.")

