"""Feature engineering shared by the training script and the API."""
import numpy as np
import pandas as pd

INPUT_COLUMNS = ["age", "ed", "employ", "address", "income", "debtinc", "creddebt", "othdebt"]
ED_LEVELS = [2, 3, 4, 5]  # education level 1 is the reference category


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn the raw customer columns into the model features."""
    d = pd.DataFrame(df, columns=INPUT_COLUMNS).astype(float)
    for level in ED_LEVELS:
        d[f"ed_{level}"] = (d["ed"] == level).astype(int)
    d = d.drop(columns="ed")
    d["total_debt"] = d["creddebt"] + d["othdebt"]
    d["creddebt_ratio"] = (d["creddebt"] / d["total_debt"].replace(0, np.nan)).fillna(0.0)
    d["debt_per_income"] = d["total_debt"] / d["income"]
    d["employ_ratio"] = d["employ"] / d["age"]
    d["address_ratio"] = d["address"] / d["age"]
    return d
