"""
train.py  —  End-to-end training pipeline for house price prediction.

Run:
    python src/train.py

Outputs:
    models/pipeline.joblib   – trained scikit-learn Pipeline
    models/feature_names.txt – feature names in order
    models/metrics.json      – evaluation metrics
"""

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

MODELS_DIR = Path(__file__).parent.parent / "models"
DATA_DIR   = Path(__file__).parent.parent / "data"
MODELS_DIR.mkdir(exist_ok=True)


# ── 1. Load data ─────────────────────────────────────────────────────────────

def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load California Housing-style dataset from local CSV files."""
    X = pd.read_csv(DATA_DIR / "features.csv")
    y = pd.read_csv(DATA_DIR / "target.csv").squeeze()
    return X, y


# ── 2. Build pipeline ─────────────────────────────────────────────────────────

def build_pipeline() -> Pipeline:
    """Return a scikit-learn Pipeline: scaler → GradientBoostingRegressor."""
    model = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.08,
        max_depth=5,
        min_samples_split=5,
        subsample=0.85,
        random_state=42,
    )
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model",  model),
    ])


# ── 3. Train & evaluate ───────────────────────────────────────────────────────

def evaluate(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Return dict of evaluation metrics."""
    y_pred = pipeline.predict(X_test)
    mae   = mean_absolute_error(y_test, y_pred)
    rmse  = np.sqrt(mean_squared_error(y_test, y_pred))
    r2    = r2_score(y_test, y_pred)
    mape  = np.mean(np.abs((y_test - y_pred) / y_test.clip(lower=1))) * 100
    return {
        "mae":  round(mae,  2),
        "rmse": round(rmse, 2),
        "r2":   round(r2,   4),
        "mape": round(mape, 2),
    }


def main():
    print("── Loading data …")
    X, y = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"   Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    print("── Training pipeline …")
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    print("── Evaluating …")
    metrics = evaluate(pipeline, X_test, y_test)
    print(f"   MAE  : ${metrics['mae']:>12,.0f}")
    print(f"   RMSE : ${metrics['rmse']:>12,.0f}")
    print(f"   R²   : {metrics['r2']:.4f}")
    print(f"   MAPE : {metrics['mape']:.2f}%")

    print("── Cross-validation (5-fold) …")
    cv_r2 = cross_val_score(pipeline, X, y, cv=5, scoring="r2")
    metrics["cv_r2_mean"] = round(float(cv_r2.mean()), 4)
    metrics["cv_r2_std"]  = round(float(cv_r2.std()),  4)
    print(f"   CV R² : {metrics['cv_r2_mean']:.4f} ± {metrics['cv_r2_std']:.4f}")

    print("── Saving artefacts …")
    joblib.dump(pipeline, MODELS_DIR / "pipeline.joblib")

    feature_names = list(X.columns)
    (MODELS_DIR / "feature_names.txt").write_text("\n".join(feature_names))

    with open(MODELS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("   ✓ models/pipeline.joblib")
    print("   ✓ models/feature_names.txt")
    print("   ✓ models/metrics.json")
    print("── Done.")


if __name__ == "__main__":
    main()
