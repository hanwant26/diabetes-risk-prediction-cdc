"""Integrity tests for data, outputs, and the saved model."""

import json
import unittest

import pandas as pd

from src.analysis import FEATURE_COLUMNS, FINDINGS_PATH, RAW_DATA_PATH, split_dataset
from src.predict import DISCLAIMER, predict_record


class DiabetesProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = pd.read_csv(RAW_DATA_PATH)
        cls.findings = json.loads(FINDINGS_PATH.read_text(encoding="utf-8"))

    def test_source_integrity(self):
        self.assertEqual(self.raw.shape, (253680, 23))
        self.assertEqual(self.raw.isna().sum().sum(), 0)
        self.assertEqual(self.raw["ID"].nunique(), 253680)
        self.assertEqual(self.raw["Diabetes_binary"].value_counts().to_dict(), {0: 218334, 1: 35346})

    def test_no_identifier_or_target_leakage(self):
        self.assertNotIn("ID", FEATURE_COLUMNS)
        self.assertNotIn("Diabetes_binary", FEATURE_COLUMNS)
        self.assertEqual(len(FEATURE_COLUMNS), 21)

    def test_stratified_split_sizes(self):
        prepared = self.raw.copy()
        split = split_dataset(prepared)
        self.assertEqual(len(split["X_train"]), 177576)
        self.assertEqual(len(split["X_valid"]), 38052)
        self.assertEqual(len(split["X_test"]), 38052)
        overall = prepared["Diabetes_binary"].mean()
        for key in ["y_train", "y_valid", "y_test"]:
            self.assertAlmostEqual(float(split[key].mean()), float(overall), places=3)

    def test_final_metrics_in_valid_range(self):
        metrics = self.findings["modeling"]["final_test_metrics"]
        self.assertEqual(self.findings["modeling"]["best_model"], "HistGradientBoosting")
        for value in metrics.values():
            self.assertGreaterEqual(value, 0)
            self.assertLessEqual(value, 1)
        self.assertGreater(metrics["pr_auc"], self.findings["dataset"]["positive_prevalence_percent"] / 100)

    def test_saved_model_predicts_probability(self):
        record = {column: int(self.raw.iloc[0][column]) for column in FEATURE_COLUMNS}
        result = predict_record(record)
        self.assertGreaterEqual(result["model_probability"], 0)
        self.assertLessEqual(result["model_probability"], 1)
        self.assertEqual(result["disclaimer"], DISCLAIMER)


if __name__ == "__main__":
    unittest.main()

