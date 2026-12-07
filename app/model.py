"""Load the trained model and make predictions."""
import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from app.features import INPUT_COLUMNS

MODEL_DIR = Path(__file__).resolve().parents[1] / "model"


def risk_level(probability: float) -> str:
    if probability < 0.3:
        return "low"
    if probability < 0.6:
        return "medium"
    return "high"


class LoanModel:
    def __init__(self, model_dir: Path = MODEL_DIR):
        self.pipeline = joblib.load(model_dir / "model.joblib")
        self.metadata = json.loads((model_dir / "metadata.json").read_text())
        self.threshold = self.metadata["threshold"]

    def predict(self, customers: list[dict]) -> list[dict]:
        proba = self.pipeline.predict_proba(pd.DataFrame(customers, columns=INPUT_COLUMNS))[:, 1]
        return [{"default_probability": round(float(p), 4),
                 "predicted_default": bool(p >= self.threshold),
                 "risk_level": risk_level(float(p))} for p in proba]


@lru_cache
def get_model() -> LoanModel:
    return LoanModel()
