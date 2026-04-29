"""Generate candidate stock pairs within each ETF-defined universe."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.universe import ETF_UNIVERSES

PAIRS_CSV_PATH = Path("data/processed/pairs.csv")


def generate_pairs_for_etf(
    etf: str,
    available_tickers: Iterable[str] | pd.Index | None = None,
) -> pd.DataFrame:
    """All unordered pairs of configured tickers for ``etf`` that exist in prices.

    Parameters
    ----------
    etf
        Key in ``ETF_UNIVERSES`` (e.g. ``\"XLK\"``).
    available_tickers
        If set, intersect universe tickers with this set (e.g. cleaned price columns).
        Missing names (delisted symbols) are dropped automatically.
    """
    if etf not in ETF_UNIVERSES:
        raise KeyError(f"Unknown ETF {etf!r}. Valid: {sorted(ETF_UNIVERSES)}")

    meta = ETF_UNIVERSES[etf]
    tickers = list(meta["tickers"])
    if available_tickers is not None:
        avail = {str(x) for x in available_tickers}
        tickers = sorted(t for t in tickers if t in avail)

    cols = ["etf", "sector", "role", "ticker_1", "ticker_2"]
    if len(tickers) < 2:
        return pd.DataFrame(columns=cols)

    rows: list[dict[str, str]] = []
    sector = meta["sector"]
    role = meta["role"]
    for t1, t2 in combinations(tickers, 2):
        rows.append(
            {
                "etf": etf,
                "sector": sector,
                "role": role,
                "ticker_1": t1,
                "ticker_2": t2,
            }
        )
    return pd.DataFrame(rows, columns=cols)


def generate_all_pairs(
    available_tickers: Iterable[str] | pd.Index | None = None,
    etfs: list[str] | None = None,
) -> pd.DataFrame:
    """Concatenate pair tables for each ETF and add a stable ``pair_id``.

    ``pair_id`` format: ``ETF:TICKER1-TICKER2`` (same order as ``ticker_1`` /
    ``ticker_2`` from ``combinations`` on sorted tickers).
    """
    if etfs is None:
        etfs = sorted(ETF_UNIVERSES.keys())

    parts = [generate_pairs_for_etf(e, available_tickers=available_tickers) for e in etfs]
    if not parts or all(p.empty for p in parts):
        out = pd.DataFrame(columns=["etf", "sector", "role", "ticker_1", "ticker_2"])
    else:
        out = pd.concat(parts, ignore_index=True)

    if out.empty:
        out["pair_id"] = pd.Series(dtype=str)
    else:
        out["pair_id"] = (
            out["etf"].astype(str)
            + ":"
            + out["ticker_1"].astype(str)
            + "-"
            + out["ticker_2"].astype(str)
        )
    return out


def get_pair_counts_by_etf(pairs_df: pd.DataFrame) -> pd.DataFrame:
    """One row per ETF with sector, role, and number of generated pairs."""
    if pairs_df.empty:
        return pd.DataFrame(columns=["etf", "sector", "role", "n_pairs"])

    grouped = (
        pairs_df.groupby(["etf", "sector", "role"], as_index=False)
        .size()
        .rename(columns={"size": "n_pairs"})
    )
    return grouped
