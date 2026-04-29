"""Traditional statistical baselines for ranking and selecting pairs."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

BASELINE_SELECTED_PAIRS_PATH = Path("results/tables/baseline_selected_pairs.csv")

_BASE_COLS = ["pair_id", "etf", "sector", "role", "ticker_1", "ticker_2"]
_METRIC_COLS = [
    "return_corr",
    "normalized_distance",
    "coint_pvalue",
    "half_life",
    "price_corr",
]


def _clean_numeric(df: pd.DataFrame, cols: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c not in out.columns:
            continue
        out[c] = pd.to_numeric(out[c], errors="coerce")
        out[c] = out[c].replace([np.inf, -np.inf], np.nan)
    return out


def _ensure_base_columns(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in _BASE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"features_df missing required columns: {missing}")
    return df


def _attach_metrics(df: pd.DataFrame, extra: list[str]) -> pd.DataFrame:
    """Keep id columns, method, score, method-specific extras, and common metrics if present."""
    cols = _BASE_COLS + ["method", "selection_score"]
    for c in extra:
        if c in df.columns and c not in cols:
            cols.append(c)
    for c in _METRIC_COLS:
        if c in df.columns and c not in cols:
            cols.append(c)
    return df[cols].reset_index(drop=True)


def rank_pairs_by_method(
    features_df: pd.DataFrame,
    method: str,
    top_n: int = 10,
) -> pd.DataFrame:
    """Rank pairs by a single baseline ``method`` and keep the top ``top_n`` rows.

    ``selection_score`` is oriented so that **higher is better** for every method.
    """
    _ensure_base_columns(features_df)
    df = features_df.copy()
    method = str(method).lower().strip()
    allowed = {"correlation", "distance", "cointegration", "half_life", "hybrid"}
    if method not in allowed:
        raise ValueError(f"Unknown method {method!r}. Expected one of {sorted(allowed)}")

    if method == "correlation":
        df = _clean_numeric(df, ["return_corr"])
        df = df.dropna(subset=["return_corr"])
        df = df[(df["return_corr"] >= -1.0) & (df["return_corr"] <= 1.0)]
        df = df.sort_values("return_corr", ascending=False).head(top_n)
        df["method"] = method
        df["selection_score"] = df["return_corr"]
        extra = ["return_corr"]

    elif method == "distance":
        df = _clean_numeric(df, ["normalized_distance"])
        df = df.dropna(subset=["normalized_distance"])
        df = df[df["normalized_distance"] >= 0.0]
        df = df.sort_values("normalized_distance", ascending=True).head(top_n)
        df["method"] = method
        df["selection_score"] = -df["normalized_distance"]
        extra = ["normalized_distance"]

    elif method == "cointegration":
        df = _clean_numeric(df, ["coint_pvalue"])
        df = df.dropna(subset=["coint_pvalue"])
        df = df[(df["coint_pvalue"] >= 0.0) & (df["coint_pvalue"] <= 1.0)]
        df = df.sort_values("coint_pvalue", ascending=True).head(top_n)
        df["method"] = method
        df["selection_score"] = -df["coint_pvalue"]
        extra = ["coint_pvalue"]

    elif method == "half_life":
        df = _clean_numeric(df, ["half_life"])
        df = df.dropna(subset=["half_life"])
        df = df[(df["half_life"] > 0.0) & (df["half_life"] <= 252.0)]
        df = df.sort_values("half_life", ascending=True).head(top_n)
        df["method"] = method
        df["selection_score"] = -df["half_life"]
        extra = ["half_life"]

    else:  # hybrid
        df = _clean_numeric(
            df, ["return_corr", "normalized_distance", "coint_pvalue", "half_life"]
        )
        df = df.dropna(subset=["return_corr", "normalized_distance", "coint_pvalue", "half_life"])
        df = df[
            (df["return_corr"] >= -1.0)
            & (df["return_corr"] <= 1.0)
            & (df["normalized_distance"] >= 0.0)
            & (df["coint_pvalue"] >= 0.0)
            & (df["coint_pvalue"] <= 1.0)
            & (df["half_life"] > 0.0)
            & (df["half_life"] <= 252.0)
        ]
        if df.empty:
            return pd.DataFrame()
        rc = df["return_corr"].rank(pct=True, method="average")
        nd = df["normalized_distance"].rank(pct=True, method="average")
        cp = df["coint_pvalue"].rank(pct=True, method="average")
        hl = df["half_life"].rank(pct=True, method="average")
        hybrid = 0.25 * rc + 0.25 * (1.0 - nd) + 0.25 * (1.0 - cp) + 0.25 * (1.0 - hl)
        df = df.assign(_hybrid_score=hybrid).sort_values("_hybrid_score", ascending=False).head(top_n)
        df["method"] = method
        df["selection_score"] = df["_hybrid_score"]
        df = df.drop(columns=["_hybrid_score"])
        extra = ["return_corr", "normalized_distance", "coint_pvalue", "half_life"]

    if df.empty:
        return pd.DataFrame()
    return _attach_metrics(df, extra)


def select_pairs_by_etf(
    features_df: pd.DataFrame,
    method: str,
    top_n_per_etf: int = 5,
) -> pd.DataFrame:
    """Run ``rank_pairs_by_method`` within each ETF and concatenate results."""
    _ensure_base_columns(features_df)
    parts: list[pd.DataFrame] = []
    for etf in sorted(features_df["etf"].dropna().unique()):
        sub = features_df[features_df["etf"] == etf]
        if sub.empty:
            continue
        ranked = rank_pairs_by_method(sub, method, top_n=top_n_per_etf)
        if not ranked.empty:
            parts.append(ranked)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def summarize_selected_pairs(selected_df: pd.DataFrame) -> pd.DataFrame:
    """Counts and feature averages by ETF and baseline method."""
    empty = pd.DataFrame(
        columns=[
            "etf",
            "method",
            "n_selected",
            "avg_return_corr",
            "avg_normalized_distance",
            "avg_coint_pvalue",
            "avg_half_life",
        ]
    )
    if selected_df.empty:
        return empty

    agg_kwargs: dict[str, tuple[str, str]] = {"n_selected": ("pair_id", "size")}
    if "return_corr" in selected_df.columns:
        agg_kwargs["avg_return_corr"] = ("return_corr", "mean")
    if "normalized_distance" in selected_df.columns:
        agg_kwargs["avg_normalized_distance"] = ("normalized_distance", "mean")
    if "coint_pvalue" in selected_df.columns:
        agg_kwargs["avg_coint_pvalue"] = ("coint_pvalue", "mean")
    if "half_life" in selected_df.columns:
        agg_kwargs["avg_half_life"] = ("half_life", "mean")

    out = selected_df.groupby(["etf", "method"], as_index=False).agg(**agg_kwargs)
    for col in [
        "avg_return_corr",
        "avg_normalized_distance",
        "avg_coint_pvalue",
        "avg_half_life",
    ]:
        if col not in out.columns:
            out[col] = np.nan
    return out[
        [
            "etf",
            "method",
            "n_selected",
            "avg_return_corr",
            "avg_normalized_distance",
            "avg_coint_pvalue",
            "avg_half_life",
        ]
    ]
