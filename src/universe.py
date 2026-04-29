"""ETF-based stock universes for train / test pair-trading experiments.

Universes are *research* approximations (hand-picked liquid large caps per sector
ETF theme), not point-in-time ETF holdings.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

# Per-ETF metadata and representative tickers. Train vs test split is by ETF
# symbol so models never see test-sector names during pair discovery training.
ETF_UNIVERSES: dict[str, dict[str, Any]] = {
    "XLK": {
        "sector": "Technology",
        "role": "train",
        "tickers": [
            "AAPL",
            "MSFT",
            "NVDA",
            "AVGO",
            "ORCL",
            "AMD",
            "CRM",
            "ADBE",
            "CSCO",
            "ACN",
            "INTU",
            "IBM",
            "QCOM",
            "TXN",
            "AMAT",
            "MU",
            "NOW",
            "PANW",
            "LRCX",
            "KLAC",
        ],
    },
    "XLF": {
        "sector": "Financials",
        "role": "train",
        "tickers": [
            # yfinance often accepts "BRK-B"; if downloads fail, try "BRK.B".
            "BRK-B",
            "JPM",
            "BAC",
            "WFC",
            "GS",
            "MS",
            "C",
            "SCHW",
            "BLK",
            "AXP",
            "SPGI",
            "CME",
            "ICE",
            "PNC",
            "USB",
            "COF",
            "MET",
            "PRU",
            "AFL",
            "TRV",
        ],
    },
    "XLE": {
        "sector": "Energy",
        "role": "train",
        "tickers": [
            "XOM",
            "CVX",
            "COP",
            "SLB",
            "EOG",
            "MPC",
            "PSX",
            "VLO",
            "OXY",
            "KMI",
            "WMB",
            "HAL",
            "BKR",
            "FANG",
            "DVN",
            "HES",
            "APA",
            "EQT",
            "CTRA",
            "MRO",
        ],
    },
    "XLV": {
        "sector": "Healthcare",
        "role": "test",
        "tickers": [
            "LLY",
            "UNH",
            "JNJ",
            "ABBV",
            "MRK",
            "TMO",
            "ABT",
            "DHR",
            "PFE",
            "ISRG",
            "AMGN",
            "GILD",
            "BMY",
            "MDT",
            "SYK",
            "REGN",
            "CVS",
            "CI",
            "HUM",
            "BSX",
        ],
    },
    "XLY": {
        "sector": "Consumer Discretionary",
        "role": "test",
        "tickers": [
            "AMZN",
            "TSLA",
            "HD",
            "MCD",
            "LOW",
            "NKE",
            "SBUX",
            "TJX",
            "BKNG",
            "CMG",
            "ORLY",
            "AZO",
            "GM",
            "F",
            "RCL",
            "MAR",
            "HLT",
            "LEN",
            "DHI",
            "YUM",
        ],
    },
    "XLI": {
        "sector": "Industrials",
        "role": "test",
        "tickers": [
            "GE",
            "CAT",
            "RTX",
            "HON",
            "UPS",
            "BA",
            "UNP",
            "DE",
            "LMT",
            "ADP",
            "ETN",
            "ITW",
            "NOC",
            "WM",
            "CSX",
            "NSC",
            "EMR",
            "GD",
            "PH",
            "MMM",
        ],
    },
}


def get_all_etfs() -> list[str]:
    """Return all ETF symbols defined in ``ETF_UNIVERSES``, sorted."""
    return sorted(ETF_UNIVERSES.keys())


def get_train_etfs() -> list[str]:
    """ETFs whose ``role`` is ``\"train\"``."""
    return sorted(
        sym for sym, meta in ETF_UNIVERSES.items() if meta["role"] == "train"
    )


def get_test_etfs() -> list[str]:
    """ETFs whose ``role`` is ``\"test\"``."""
    return sorted(
        sym for sym, meta in ETF_UNIVERSES.items() if meta["role"] == "test"
    )


def get_tickers_for_etf(etf: str) -> list[str]:
    """Return the configured ticker list for ``etf`` (defensive copy)."""
    if etf not in ETF_UNIVERSES:
        raise KeyError(f"Unknown ETF symbol: {etf!r}. Known: {get_all_etfs()}")
    return list(ETF_UNIVERSES[etf]["tickers"])


def get_all_tickers() -> list[str]:
    """All unique tickers across every ETF universe, sorted."""
    seen: set[str] = set()
    for meta in ETF_UNIVERSES.values():
        seen.update(meta["tickers"])
    return sorted(seen)


def get_universe_summary() -> pd.DataFrame:
    """One row per ETF: symbol, sector, train/test role, and ticker count."""
    rows: list[dict[str, Any]] = []
    for etf, meta in sorted(ETF_UNIVERSES.items()):
        tickers = meta["tickers"]
        rows.append(
            {
                "etf": etf,
                "sector": meta["sector"],
                "role": meta["role"],
                "n_tickers": len(tickers),
            }
        )
    return pd.DataFrame(rows, columns=["etf", "sector", "role", "n_tickers"])
