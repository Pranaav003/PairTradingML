"""Statistical features for pair-level mean-reversion diagnostics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, coint
from tqdm import tqdm

PAIR_FEATURES_TRAIN_PATH = Path("data/processed/pair_features_train.csv")


def compute_half_life(spread: pd.Series) -> float:
    """Estimate mean-reversion half-life from :math:`\\Delta S_t = \\alpha + \\beta S_{t-1} + \\epsilon`.

    Half-life is :math:`-\\ln(2) / \\beta` when :math:`\\beta < 0`. If :math:`\\beta \\geq 0`
    or the regression fails, returns ``nan``.
    """
    s = spread.dropna()
    if len(s) < 10:
        return float(np.nan)

    lag = s.shift(1)
    delta = s.diff()
    reg = pd.DataFrame({"delta": delta, "lag": lag}).dropna()
    if len(reg) < 10:
        return float(np.nan)

    y = reg["delta"].to_numpy(dtype=float)
    x_lag = reg["lag"].to_numpy(dtype=float)
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(x_lag)):
        return float(np.nan)

    try:
        X = sm.add_constant(x_lag)
        res = sm.OLS(y, X).fit()
        beta = float(res.params[1])
    except Exception:
        return float(np.nan)

    if not np.isfinite(beta) or beta >= 0:
        return float(np.nan)

    half_life = -np.log(2.0) / beta
    if not np.isfinite(half_life) or half_life <= 0:
        return float(np.nan)
    return float(half_life)


def compute_pair_features(
    prices: pd.DataFrame,
    ticker_1: str,
    ticker_2: str,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
) -> dict[str, Any] | None:
    """Compute spread and summary statistics for one pair; ``None`` if insufficient data."""
    px = prices.sort_index().copy()
    if start_date is not None:
        px = px.loc[px.index >= pd.Timestamp(start_date)]
    if end_date is not None:
        px = px.loc[px.index <= pd.Timestamp(end_date)]

    if ticker_1 not in px.columns or ticker_2 not in px.columns:
        return None

    p1 = px[ticker_1].astype(float)
    p2 = px[ticker_2].astype(float)
    aligned = pd.concat([p1, p2], axis=1, keys=["p1", "p2"]).dropna(how="any")
    if len(aligned) < 252:
        return None

    p1 = aligned["p1"]
    p2 = aligned["p2"]

    if p1.nunique() < 2 or p2.nunique() < 2:
        return None

    r1 = p1.pct_change()
    r2 = p2.pct_change()
    ret_frame = pd.concat([r1, r2], axis=1).dropna(how="any")
    if len(ret_frame) < 2:
        return_corr = float(np.nan)
    else:
        rc = ret_frame.iloc[:, 0].corr(ret_frame.iloc[:, 1])
        return_corr = float(rc) if np.isfinite(rc) else float(np.nan)

    pc = p1.corr(p2)
    price_corr = float(pc) if np.isfinite(pc) else float(np.nan)

    first1, first2 = float(p1.iloc[0]), float(p2.iloc[0])
    if first1 == 0 or first2 == 0 or not np.isfinite(first1) or not np.isfinite(first2):
        normalized_distance = float(np.nan)
    else:
        n1 = p1 / first1
        n2 = p2 / first2
        normalized_distance = float(np.mean((n1 - n2) ** 2))

    try:
        X = sm.add_constant(p2.to_numpy(dtype=float))
        y = p1.to_numpy(dtype=float)
        ols = sm.OLS(y, X).fit()
        hedge_beta = float(ols.params[1])
    except Exception:
        return None

    if not np.isfinite(hedge_beta):
        return None

    spread = p1 - hedge_beta * p2
    spread = spread.dropna()
    if len(spread) < 252:
        return None

    spread_mean = float(spread.mean())
    spread_std = float(spread.std(ddof=1)) if len(spread) > 1 else float(np.nan)
    d_spread = spread.diff().dropna()
    if len(d_spread) > 1:
        spread_volatility = float(d_spread.std(ddof=1))
    else:
        spread_volatility = float(np.nan)

    spread_skew = float(spread.skew()) if len(spread) > 2 else float(np.nan)
    spread_kurtosis = float(spread.kurtosis()) if len(spread) > 3 else float(np.nan)

    spread_adf_pvalue = float(np.nan)
    svals = spread.astype(float).dropna()
    if len(svals) > 20:
        try:
            spread_adf_pvalue = float(adfuller(svals, autolag="AIC")[1])
        except Exception:
            spread_adf_pvalue = float(np.nan)

    coint_pvalue = float(np.nan)
    try:
        _, p_c, _ = coint(
            p1.astype(float).values,
            p2.astype(float).values,
            trend="c",
            autolag="AIC",
        )
        coint_pvalue = float(p_c) if np.isfinite(p_c) else float(np.nan)
    except Exception:
        coint_pvalue = float(np.nan)

    half_life = float(compute_half_life(spread))

    mean_crossings = int(_count_mean_crossings(spread))

    if spread_std > 0 and np.isfinite(spread_std):
        zscore_max_abs = float(((spread - spread_mean) / spread_std).abs().max())
    else:
        zscore_max_abs = float(np.nan)

    observations = int(len(spread))

    return {
        "return_corr": return_corr,
        "price_corr": price_corr,
        "normalized_distance": normalized_distance,
        "hedge_beta": hedge_beta,
        "spread_mean": spread_mean,
        "spread_std": spread_std,
        "spread_volatility": spread_volatility,
        "spread_skew": spread_skew,
        "spread_kurtosis": spread_kurtosis,
        "spread_adf_pvalue": spread_adf_pvalue,
        "coint_pvalue": coint_pvalue,
        "half_life": half_life,
        "mean_crossings": mean_crossings,
        "zscore_max_abs": zscore_max_abs,
        "observations": observations,
    }


def _count_mean_crossings(spread: pd.Series) -> int:
    """Count dates where the spread crosses its sample mean (side flips)."""
    m = float(spread.mean())
    side = spread > m
    flips = side.ne(side.shift(1)) & side.shift(1).notna()
    return int(flips.sum())


def compute_features_for_pairs(
    prices: pd.DataFrame,
    pairs_df: pd.DataFrame,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    max_pairs: int | None = None,
) -> pd.DataFrame:
    """Vectorise over ``pairs_df`` rows; attach identifiers and filter bad rows."""
    rows: list[dict[str, Any]] = []
    sub = pairs_df
    if max_pairs is not None:
        sub = sub.iloc[: int(max_pairs)].copy()

    meta_cols = ["pair_id", "etf", "sector", "role", "ticker_1", "ticker_2"]
    for _, row in tqdm(sub.iterrows(), total=len(sub), desc="Pair features"):
        t1, t2 = str(row["ticker_1"]), str(row["ticker_2"])
        feats = compute_pair_features(prices, t1, t2, start_date=start_date, end_date=end_date)
        if feats is None:
            continue
        rec = {c: row[c] for c in meta_cols if c in row.index}
        if "pair_id" not in rec:
            rec["pair_id"] = f"{row['etf']}:{t1}-{t2}"
        rec.update(feats)
        rows.append(rec)

    if not rows:
        return pd.DataFrame()

    out = pd.DataFrame(rows)
    numeric = out.select_dtypes(include=[np.number]).columns
    out[numeric] = out[numeric].replace([np.inf, -np.inf], np.nan)
    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.dropna(how="all")
    out = out.reset_index(drop=True)
    return out
