"""Train the loan default model and save it in model/.

Two models are compared with 5-fold cross-validation (ROC AUC) on the training set.
The best one is evaluated once on the test set, then trained again on all labelled customers.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from app.features import INPUT_COLUMNS, build_features

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "bank-loan.csv"
MODEL_DIR = ROOT / "model"
THRESHOLD = 0.5

CANDIDATES = {
    "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "random_forest": RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=3,
                                            class_weight="balanced", random_state=42),
}


def make_pipeline(model):
    return Pipeline([
        ("features", FunctionTransformer(build_features)),
        ("scaler", StandardScaler()),
        ("model", clone(model)),
    ])


def main():
    df = pd.read_csv(DATA)
    labelled = df.dropna(subset=["default"])
    X, y = labelled[INPUT_COLUMNS], labelled["default"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_auc = {name: round(cross_val_score(make_pipeline(m), X_train, y_train, cv=cv, scoring="roc_auc").mean(), 4)
              for name, m in CANDIDATES.items()}
    best = max(cv_auc, key=cv_auc.get)

    pipe = make_pipeline(CANDIDATES[best]).fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= THRESHOLD).astype(int)
    test_metrics = {
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "recall_default": round(recall_score(y_test, pred), 4),
        "precision_default": round(precision_score(y_test, pred), 4),
        "f1_default": round(f1_score(y_test, pred), 4),
    }

    final = make_pipeline(CANDIDATES[best]).fit(X, y)
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(final, MODEL_DIR / "model.joblib")
    metadata = {
        "model": best,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "training_rows": int(len(X)),
        "default_rate": round(float(y.mean()), 4),
        "threshold": THRESHOLD,
        "cv_roc_auc": cv_auc,
        "test_metrics": test_metrics,
        "features": INPUT_COLUMNS,
        "scikit_learn_version": sklearn.__version__,
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
