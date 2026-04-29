"""Machine learning pair selector: labels from validation, train, score."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_PATH = Path("results/tables/ml_pair_selector.joblib")
ML_TEST_PREDICTIONS_PATH = Path("results/tables/ml_test_predictions.csv")
ML_SCORED_PAIRS_PATH = Path("results/tables/ml_scored_pairs.csv")

FEATURE_COLS: list[str] = [
    "return_corr",
    "price_corr",
    "normalized_distance",
    "hedge_beta",
    "spread_std",
    "spread_volatility",
    "spread_skew",
    "spread_kurtosis",
    "spread_adf_pvalue",
    "coint_pvalue",
    "half_life",
    "mean_crossings",
    "zscore_max_abs",
]


def create_training_labels(
    validation_results_df: pd.DataFrame,
    label_method: str = "top_quantile",
    quantile: float = 0.70,
) -> pd.DataFrame:
    """Build binary labels from validation performance (aggregated per ``pair_id``)."""
    if validation_results_df.empty or "pair_id" not in validation_results_df.columns:
        return pd.DataFrame(
            columns=["pair_id", "label", "validation_sharpe", "validation_total_return"]
        )

    if label_method != "top_quantile":
        raise ValueError(f"Unsupported label_method: {label_method!r}")

    agg = (
        validation_results_df.groupby("pair_id", as_index=False)
        .agg(
            validation_sharpe=("sharpe", "mean"),
            validation_total_return=("total_return", "mean"),
        )
    )
    thr = agg["validation_sharpe"].quantile(quantile)
    agg["label"] = (agg["validation_sharpe"] >= thr).astype(np.int8)
    return agg[["pair_id", "label", "validation_sharpe", "validation_total_return"]]


def _prepare_feature_block(
    df: pd.DataFrame,
    feature_cols: list[str],
) -> pd.DataFrame:
    """Numeric coerce, inf→nan, median impute, cap ``half_life`` at 252."""
    X = df.reindex(columns=feature_cols).copy()
    for c in feature_cols:
        if c not in X.columns:
            X[c] = np.nan
        X[c] = pd.to_numeric(X[c], errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    medians = X.median(numeric_only=True)
    X = X.fillna(medians).fillna(0.0)
    if "half_life" in X.columns:
        X["half_life"] = X["half_life"].clip(upper=252.0)
    return X


def prepare_ml_dataset(
    features_df: pd.DataFrame,
    labels_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, list[str]]:
    """Merge features with labels; return design matrix, target, metadata, column names."""
    missing = [c for c in FEATURE_COLS if c not in features_df.columns]
    if missing:
        raise ValueError(f"features_df missing columns: {missing}")
    feature_cols = list(FEATURE_COLS)

    merged = features_df.merge(labels_df, on="pair_id", how="inner")
    merged = merged.dropna(subset=["label"])
    if merged.empty:
        empty_X = pd.DataFrame(columns=feature_cols)
        return (
            empty_X,
            pd.Series(dtype=np.int8),
            pd.DataFrame(),
            feature_cols,
        )

    meta_cols = [
        c
        for c in ["pair_id", "etf", "sector", "role", "ticker_1", "ticker_2"]
        if c in merged.columns
    ]
    metadata_df = merged[meta_cols].copy()
    y = merged["label"].astype(int)
    X = _prepare_feature_block(merged, feature_cols)
    return X, y, metadata_df, feature_cols


def train_pair_selector(
    X: pd.DataFrame,
    y: pd.Series,
    model_type: str = "random_forest",
) -> tuple[Any, dict[str, Any], pd.DataFrame]:
    """Train classifier; return fitted estimator, metrics, and test-set predictions."""
    metrics: dict[str, Any] = {
        "roc_auc": None,
        "classification_report": "",
        "train_size": 0,
        "test_size": 0,
        "positive_rate": float(np.nan),
    }
    empty_pred = pd.DataFrame(columns=["y_true", "pred_prob", "pred_label"])

    if X.empty or y.empty or len(X) != len(y):
        return None, metrics, empty_pred

    positive_rate = float(np.mean(y.to_numpy(dtype=float)))
    metrics["positive_rate"] = positive_rate

    if y.nunique() < 2:
        metrics["classification_report"] = "skipped: only one class in y"
        return None, metrics, empty_pred

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.25,
            random_state=42,
            stratify=y,
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.25,
            random_state=42,
            stratify=None,
        )

    metrics["train_size"] = int(len(X_train))
    metrics["test_size"] = int(len(X_test))

    model_type = str(model_type).lower().strip()
    if model_type == "logistic":
        model: Any = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        )
    elif model_type == "random_forest":
        model = RandomForestClassifier(
            n_estimators=300,
            max_depth=4,
            min_samples_leaf=5,
            random_state=42,
            class_weight="balanced",
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type!r}")

    model.fit(X_train, y_train)
    pred_label = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        pred_prob = model.predict_proba(X_test)[:, 1]
    else:
        pred_prob = np.full(len(X_test), np.nan)

    test_predictions = pd.DataFrame(
        {
            "y_true": y_test.to_numpy(),
            "pred_prob": pred_prob,
            "pred_label": pred_label,
        }
    )

    try:
        if len(np.unique(y_test)) >= 2 and np.isfinite(pred_prob).all():
            metrics["roc_auc"] = float(roc_auc_score(y_test, pred_prob))
    except ValueError:
        metrics["roc_auc"] = None

    metrics["classification_report"] = classification_report(
        y_test, pred_label, zero_division=0
    )

    return model, metrics, test_predictions


def score_pairs(
    features_df: pd.DataFrame,
    model: Any,
    feature_cols: list[str],
) -> pd.DataFrame:
    """Add ``ml_score`` (positive-class probability when available)."""
    out = features_df.copy()
    if model is None or not feature_cols:
        out["ml_score"] = np.nan
        return out

    X = _prepare_feature_block(out, feature_cols)
    if hasattr(model, "predict_proba"):
        out["ml_score"] = model.predict_proba(X)[:, 1]
    else:
        out["ml_score"] = np.nan
    return out


def save_model(model: Any, path: Path = MODEL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: Path = MODEL_PATH) -> Any:
    return joblib.load(path)
