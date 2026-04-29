"""Batch backtests and performance summaries for selected pairs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.backtest import backtest_pair

BASELINE_VALIDATION_RESULTS_PATH = Path("results/tables/baseline_validation_results.csv")
BASELINE_VALIDATION_SUMMARY_BY_METHOD_PATH = Path(
    "results/tables/baseline_validation_summary_by_method.csv"
)
BASELINE_VALIDATION_SUMMARY_BY_ETF_METHOD_PATH = Path(
    "results/tables/baseline_validation_summary_by_etf_method.csv"
)

ML_SELECTED_PAIRS_PATH = Path("results/tables/ml_selected_pairs.csv")
OOS_RESULTS_ALL_METHODS_PATH = Path("results/tables/oos_results_all_methods.csv")
OOS_SUMMARY_BY_METHOD_PATH = Path("results/tables/oos_summary_by_method.csv")
OOS_SUMMARY_BY_ETF_METHOD_PATH = Path("results/tables/oos_summary_by_etf_method.csv")

_METRIC_KEYS = [
    "total_return",
    "annualized_return",
    "annualized_volatility",
    "sharpe",
    "max_drawdown",
    "hit_rate",
    "n_trades",
    "avg_trade_return",
    "avg_holding_days",
]


def _nan_metrics_row() -> dict[str, Any]:
    return {k: (np.nan if k != "n_trades" else np.nan) for k in _METRIC_KEYS}


def _slice_prices(
    prices: pd.DataFrame,
    start_date: str | pd.Timestamp | None,
    end_date: str | pd.Timestamp | None,
) -> pd.DataFrame:
    """Return ``prices`` restricted to an optional inclusive date window."""
    p = prices.copy()
    idx = p.index
    if not isinstance(idx, pd.DatetimeIndex):
        p.index = pd.to_datetime(idx, errors="coerce")
        p = p[~p.index.isna()]
    if start_date is not None:
        p = p.loc[p.index >= pd.Timestamp(start_date)]
    if end_date is not None:
        p = p.loc[p.index <= pd.Timestamp(end_date)]
    return p


def backtest_selected_pairs(
    prices: pd.DataFrame,
    selected_pairs_df: pd.DataFrame,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Run ``backtest_pair`` for each row in ``selected_pairs_df``.

    Returns one row per input row with identity columns, ``selection_score``,
    performance metrics, and an ``error`` string (empty on success).
    """
    base_cols = [
        "method",
        "pair_id",
        "etf",
        "sector",
        "role",
        "ticker_1",
        "ticker_2",
        "selection_score",
    ] + _METRIC_KEYS + ["error"]

    if selected_pairs_df.empty:
        return pd.DataFrame(columns=base_cols)

    prices_window = _slice_prices(prices, start_date, end_date)
    rows: list[dict[str, Any]] = []

    for _, row in tqdm(
        selected_pairs_df.iterrows(),
        total=len(selected_pairs_df),
        desc="Backtesting selected pairs",
    ):
        t1 = str(row.get("ticker_1", ""))
        t2 = str(row.get("ticker_2", ""))
        meta: dict[str, Any] = {
            "method": row.get("method", np.nan),
            "pair_id": row.get("pair_id", np.nan),
            "etf": row.get("etf", np.nan),
            "sector": row.get("sector", np.nan),
            "role": row.get("role", np.nan),
            "ticker_1": t1,
            "ticker_2": t2,
            "selection_score": row.get("selection_score", np.nan),
        }
        try:
            bt = backtest_pair(prices_window, t1, t2)
            m = bt["metrics"]
            out = {**meta}
            for k in _METRIC_KEYS:
                out[k] = m.get(k, np.nan)
                if k == "n_trades" and out[k] is not None:
                    try:
                        out[k] = int(out[k])
                    except (TypeError, ValueError):
                        out[k] = np.nan
            out["error"] = ""
        except Exception as exc:  # noqa: BLE001 — keep row for diagnostics
            out = {**meta, **_nan_metrics_row(), "error": str(exc)}
        rows.append(out)

    return pd.DataFrame(rows)


def summarize_performance(
    results_df: pd.DataFrame,
    group_cols: list[str] | tuple[str, ...],
) -> pd.DataFrame:
    """Aggregate metrics by ``group_cols``; sorted by ``avg_sharpe`` descending."""
    cols = list(group_cols)
    if results_df.empty:
        return pd.DataFrame(
            columns=cols
            + [
                "n_pairs",
                "avg_total_return",
                "median_total_return",
                "avg_annualized_return",
                "avg_sharpe",
                "median_sharpe",
                "avg_max_drawdown",
                "avg_hit_rate",
                "total_trades",
            ]
        )

    g = results_df.groupby(cols, dropna=False)
    out = g.agg(
        n_pairs=("pair_id", "size"),
        avg_total_return=("total_return", "mean"),
        median_total_return=("total_return", "median"),
        avg_annualized_return=("annualized_return", "mean"),
        avg_sharpe=("sharpe", "mean"),
        median_sharpe=("sharpe", "median"),
        avg_max_drawdown=("max_drawdown", "mean"),
        avg_hit_rate=("hit_rate", "mean"),
        total_trades=("n_trades", "sum"),
    ).reset_index()
    return out.sort_values("avg_sharpe", ascending=False, na_position="last")


def select_top_ml_pairs(
    scored_pairs_df: pd.DataFrame,
    top_n_per_etf: int = 5,
    role_filter: str | None = None,
) -> pd.DataFrame:
    """Pick top ``ml_score`` pairs per ETF from scored training features.

    Does not retrain or refit any model; uses precomputed ``ml_score`` only.
    """
    out_cols = [
        "method",
        "pair_id",
        "etf",
        "sector",
        "role",
        "ticker_1",
        "ticker_2",
        "selection_score",
        "ml_score",
    ]
    if scored_pairs_df.empty or "ml_score" not in scored_pairs_df.columns:
        return pd.DataFrame(columns=out_cols)

    df = scored_pairs_df.copy()
    df = df.loc[df["ml_score"].notna()].copy()
    if df.empty:
        return pd.DataFrame(columns=out_cols)

    if role_filter is not None:
        rf = str(role_filter).strip().lower()
        if "role" not in df.columns:
            return pd.DataFrame(columns=out_cols)
        mask = df["role"].astype(str).str.strip().str.lower() == rf
        df = df.loc[mask].copy()
        if df.empty:
            return pd.DataFrame(columns=out_cols)

    parts: list[pd.DataFrame] = []
    for etf in sorted(df["etf"].dropna().unique()):
        sub = df[df["etf"] == etf].sort_values("ml_score", ascending=False)
        n = min(top_n_per_etf, len(sub))
        if n <= 0:
            continue
        take = sub.head(n).copy()
        take["method"] = "ml"
        take["selection_score"] = take["ml_score"]
        parts.append(take)

    if not parts:
        return pd.DataFrame(columns=out_cols)

    merged = pd.concat(parts, ignore_index=True)
    for c in out_cols:
        if c not in merged.columns:
            merged[c] = np.nan
    merged = merged[out_cols]
    return merged.sort_values(
        ["etf", "ml_score"],
        ascending=[True, False],
    ).reset_index(drop=True)


def find_best_pairs(
    results_df: pd.DataFrame,
    top_n: int = 10,
    sort_by: str = "sharpe",
) -> pd.DataFrame:
    """Return up to ``top_n`` rows with highest ``sort_by`` (NaNs dropped)."""
    if results_df.empty:
        return results_df.copy()

    col = sort_by
    if col not in results_df.columns:
        raise ValueError(
            f"sort_by column {sort_by!r} not in results_df; "
            f"available: {list(results_df.columns)}"
        )
    ranked = results_df.dropna(subset=[col])
    return ranked.sort_values(col, ascending=False).head(top_n).reset_index(drop=True)
