"""Safe programmatic interface for the saved educational classifier."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from src.analysis import FEATURE_COLUMNS, MODEL_PATH


DISCLAIMER = "Educational output only. This is not a diagnosis or medical advice."


def predict_record(record: dict, model_path: Path | str = MODEL_PATH) -> dict:
    """Predict one fully encoded record after validating feature completeness."""
    missing = set(FEATURE_COLUMNS).difference(record)
    extra = set(record).difference(FEATURE_COLUMNS)
    if missing or extra:
        raise ValueError(f"Feature mismatch. Missing: {sorted(missing)}; extra: {sorted(extra)}")
    model = joblib.load(model_path)
    frame = pd.DataFrame([[record[column] for column in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
    probability = float(model.predict_proba(frame)[0, 1])
    return {
        "predicted_class_at_0_5": int(probability >= 0.5),
        "model_probability": probability,
        "disclaimer": DISCLAIMER,
    }

