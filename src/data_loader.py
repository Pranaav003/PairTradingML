"""Download and persist daily adjusted close prices via yfinance."""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd
import yfinance as yf

from src.config import END_DATE, START_DATE
from src.universe import get_all_tickers

RAW_DATA_PATH = Path("data/raw/prices_raw.csv")
PROCESSED_DATA_PATH = Path("data/processed/adj_close_prices.csv")

_BATCH_CHUNK_SIZE = 45


def _ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _wide_adj_close_from_yf(df: pd.DataFrame) -> pd.DataFrame:
    """Extract a wide (dates x tickers) table of adjusted or auto-adjusted closes."""
    if df is None or df.empty:
        return pd.DataFrame()
    cols = df.columns
    if isinstance(cols, pd.MultiIndex):
        level0 = cols.get_level_values(0)
        if "Adj Close" in level0:
            return df["Adj Close"].copy()
        if "Close" in level0:
            return df["Close"].copy()
        return pd.DataFrame()
    if "Adj Close" in df.columns:
        return df[["Adj Close"]].copy()
    if "Close" in df.columns:
        return df[["Close"]].copy()
    return pd.DataFrame()


def _series_for_ticker_from_wide(wide: pd.DataFrame, logical_name: str) -> pd.Series:
    """Pick the correct column when yfinance uses a different symbol (e.g. BRK.B)."""
    if wide.empty:
        return pd.Series(dtype=float, name=logical_name)
    if logical_name in wide.columns:
        return wide[logical_name].rename(logical_name)
    if wide.shape[1] == 1:
        return wide.iloc[:, 0].rename(logical_name)
    return pd.Series(dtype=float, name=logical_name)


def _download_single_ticker(
    symbol: str,
    start_date: str,
    end_date: str,
    logical_name: str | None = None,
) -> pd.Series:
    """Download one ticker; return empty series on failure. ``logical_name`` renames the series."""
    name = logical_name or symbol
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=FutureWarning)
            raw = yf.download(
                symbol,
                start=start_date,
                end=end_date,
                auto_adjust=True,
                progress=False,
                threads=False,
            )
    except Exception as exc:  # pragma: no cover - network / vendor specific
        print(f"  {symbol}: download raised {type(exc).__name__}: {exc}")
        return pd.Series(dtype=float, name=name)

    wide = _wide_adj_close_from_yf(raw)
    series = _series_for_ticker_from_wide(wide, name)

    if (series.empty or series.isna().all()) and symbol == "BRK-B":
        alt = _download_single_ticker("BRK.B", start_date, end_date, logical_name="BRK-B")
        if not alt.empty and alt.notna().any():
            print("  BRK-B: no data; substituted BRK.B and renamed column to BRK-B.")
            return alt.rename("BRK-B")

    return series


def _batch_download_chunked(
    tickers: list[str],
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Download in chunks so Yahoo / yfinance does not drop the whole panel."""
    parts: list[pd.DataFrame] = []
    for i in range(0, len(tickers), _BATCH_CHUNK_SIZE):
        chunk = tickers[i : i + _BATCH_CHUNK_SIZE]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=FutureWarning)
                batch = yf.download(
                    chunk,
                    start=start_date,
                    end=end_date,
                    auto_adjust=True,
                    progress=False,
                    threads=False,
                )
        except Exception as exc:  # pragma: no cover - network
            print(f"yfinance batch chunk error ({type(exc).__name__}): {exc}")
            continue
        wide = _wide_adj_close_from_yf(batch)
        if not wide.empty:
            parts.append(wide)
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, axis=1)
    out = out.loc[:, ~out.columns.duplicated()]
    return out.sort_index()


def download_price_data(
    tickers: list[str] | None = None,
    start_date: str = START_DATE,
    end_date: str = END_DATE,
    save: bool = True,
) -> pd.DataFrame:
    """Download daily adjusted closes for ``tickers`` (default: full ETF universe).

    Uses ``auto_adjust=True`` so ``Close`` reflects split/dividend adjustment when
    ``Adj Close`` is absent. Saves wide matrices to ``RAW_DATA_PATH`` and
    ``PROCESSED_DATA_PATH`` when ``save`` is True (same snapshot; downstream code
    may overwrite processed with cleaned data).

    Tickers that return no usable data are reported; per-ticker retries reduce
    batch-drop issues. ``BRK-B`` falls back to ``BRK.B`` automatically.
    """
    tickers = sorted(set(get_all_tickers() if tickers is None else list(tickers)))

    prices = _batch_download_chunked(tickers, start_date, end_date)
    prices = prices.dropna(axis=1, how="all")

    missing_or_bad: list[str] = []
    for t in tickers:
        if t not in prices.columns:
            missing_or_bad.append(t)
            continue
        if prices[t].isna().all():
            missing_or_bad.append(t)

    if missing_or_bad:
        print("Tickers missing or all-NaN after batch download; retrying individually:")
        recovered: dict[str, pd.Series] = {}
        failed: list[str] = []
        for t in missing_or_bad:
            series = _download_single_ticker(t, start_date, end_date)
            if series.empty or series.isna().all():
                failed.append(t)
                print(f"  FAILED: {t} (no data after retry)")
            else:
                recovered[t] = series
                print(f"  recovered: {t}")
        if recovered:
            prices = pd.concat([prices, pd.DataFrame(recovered)], axis=1)
        if failed:
            prices = prices.drop(columns=[c for c in failed if c in prices.columns], errors="ignore")

    prices = prices.sort_index()
    prices = prices.dropna(axis=1, how="all")

    failed_final = [
        t
        for t in tickers
        if t not in prices.columns or prices[t].isna().all()
    ]
    if failed_final:
        print("Tickers with no usable price data after all retries:")
        for t in failed_final:
            print(f"  - {t}")
        prices = prices.drop(
            columns=[c for c in prices.columns if c in failed_final],
            errors="ignore",
        )

    if not prices.empty:
        prices = prices[sorted(prices.columns)]

    if save and not prices.empty:
        _ensure_parent_dir(RAW_DATA_PATH)
        _ensure_parent_dir(PROCESSED_DATA_PATH)
        prices.to_csv(RAW_DATA_PATH, index_label="Date")
        prices.to_csv(PROCESSED_DATA_PATH, index_label="Date")

    return prices


def load_price_data(path: Path = PROCESSED_DATA_PATH) -> pd.DataFrame:
    """Load processed prices from disk, or download if the file is missing."""
    if path.exists():
        out = pd.read_csv(path, index_col=0, parse_dates=True)
        out.index.name = "Date"
        return out.sort_index()
    return download_price_data(save=True)


def clean_price_data(
    prices: pd.DataFrame,
    min_non_null_ratio: float = 0.90,
) -> pd.DataFrame:
    """Drop thin columns, forward- and back-fill gaps, drop any all-null columns."""
    if prices.empty:
        return prices
    out = prices.sort_index().copy()
    n_rows = len(out)
    if n_rows == 0:
        return out

    keep_cols: list[str] = []
    for col in out.columns:
        ratio = out[col].notna().sum() / n_rows
        if ratio >= min_non_null_ratio:
            keep_cols.append(str(col))
    out = out[keep_cols]
    out = out.ffill().bfill()
    out = out.dropna(axis=1, how="all")
    return out
