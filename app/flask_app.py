"""Flask strategy lab: saved results tables + interactive Pair Explorer (Plotly + backtest)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import yfinance as yf
from flask import Flask, redirect, render_template, request, url_for

from src.backtest import backtest_pair, compute_spread_and_zscore
from src.data_loader import PROCESSED_DATA_PATH, load_price_data

# Project root = parent of ``app/``
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = PROJECT_ROOT / "results" / "tables"

REQUIRED_CSV_NAMES = (
    "final_method_comparison.csv",
    "final_etf_method_comparison.csv",
    "top_15_oos_pairs_by_sharpe.csv",
    "top_15_unique_oos_pairs_by_sharpe.csv",
    "ml_selected_pairs.csv",
    "oos_results_all_methods.csv",
)

app = Flask(
    __name__,
    template_folder=str(Path(__file__).resolve().parent / "templates"),
    static_folder=str(Path(__file__).resolve().parent / "static"),
)


def format_metric(value, digits: int = 3, pct: bool = False) -> str:
    """Format a scalar for UI; NaN/missing → ``N/A``."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "N/A"
    try:
        x = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if math.isnan(x) or math.isinf(x):
        return "N/A"
    if pct:
        return f"{100.0 * x:.{digits}f}%"
    return f"{x:.{digits}f}"


def load_prices_safe() -> tuple[pd.DataFrame, str]:
    """Load cleaned prices from disk only (no download in the web app)."""
    if not PROCESSED_DATA_PATH.is_file():
        return pd.DataFrame(), (
            "Processed prices not found at data/processed/adj_close_prices.csv. "
            "Run python main.py first."
        )
    try:
        df = load_price_data(PROCESSED_DATA_PATH)
        if df.empty:
            return pd.DataFrame(), "Price data file is empty."
        return df, ""
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        return pd.DataFrame(), f"Could not load prices: {exc}"


def get_available_pairs() -> pd.DataFrame:
    """Pairs for the explorer dropdown: unique OOS list, else ML selections."""
    want = ["pair_id", "method", "etf", "ticker_1", "ticker_2", "sharpe", "total_return"]
    path = TABLES_DIR / "top_15_unique_oos_pairs_by_sharpe.csv"
    df = load_csv_safe(path)
    if df.empty:
        df = load_csv_safe(TABLES_DIR / "ml_selected_pairs.csv")
    if df.empty:
        return pd.DataFrame(columns=want)
    for c in want:
        if c not in df.columns:
            df[c] = np.nan
    out = df[want].copy()
    if "sharpe" in out.columns and out["sharpe"].notna().any():
        out = out.sort_values("sharpe", ascending=False, na_position="last")
    return out


def get_live_monitor_pairs() -> pd.DataFrame:
    """Pairs for live monitor: prefer unique OOS list, fallback ML list."""
    want = ["pair_id", "method", "etf", "ticker_1", "ticker_2", "ml_score", "sharpe"]
    u = load_csv_safe(TABLES_DIR / "top_15_unique_oos_pairs_by_sharpe.csv")
    m = load_csv_safe(TABLES_DIR / "ml_selected_pairs.csv")

    if u.empty and m.empty:
        return pd.DataFrame(columns=want)

    frames: list[pd.DataFrame] = []
    if not m.empty:
        mm = m.copy()
        if "method" not in mm.columns:
            mm["method"] = "ml"
        frames.append(mm)
    if not u.empty:
        uu = u.copy()
        frames.append(uu)

    df = pd.concat(frames, axis=0, ignore_index=True)
    for c in want:
        if c not in df.columns:
            df[c] = np.nan
    df = df[want].copy()
    df = df.dropna(subset=["pair_id", "ticker_1", "ticker_2"]).drop_duplicates(subset=["pair_id"], keep="first")
    return df


def load_csv_safe(path: Path) -> pd.DataFrame:
    """Return a DataFrame if ``path`` exists; otherwise an empty frame."""
    try:
        if path.is_file():
            return pd.read_csv(path)
    except (OSError, ValueError, pd.errors.EmptyDataError):
        pass
    return pd.DataFrame()


def df_to_records(df: pd.DataFrame, max_rows: int | None = None) -> list[dict]:
    """Convert ``df`` to row dicts; NaN → empty string; optional row cap."""
    if df.empty:
        return []
    out = df.copy()
    if max_rows is not None:
        out = out.head(max(0, max_rows))
    out = out.astype(object).where(pd.notnull(out), "")
    return out.to_dict(orient="records")


def apply_dark_chart_layout(
    fig: go.Figure,
    height: int = 440,
    showlegend: bool = True,
    left_margin: int = 90,
    bottom_margin: int = 80,
) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        height=height,
        autosize=True,
        margin=dict(l=left_margin, r=40, t=80, b=bottom_margin),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#080b12",
        font=dict(color="#e5e7eb", size=13),
        legend=(
            dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="center",
                x=0.5,
                bgcolor="rgba(0,0,0,0)",
            )
            if showlegend
            else None
        ),
    )
    fig.update_xaxes(gridcolor="#243044", zerolinecolor="#243044")
    fig.update_yaxes(gridcolor="#243044", zerolinecolor="#243044")
    return fig


def _pio_html(fig: go.Figure) -> str:
    return pio.to_html(
        fig,
        full_html=False,
        include_plotlyjs=False,
        config={"responsive": True, "displayModeBar": False},
    )


def make_method_sharpe_chart(method_df: pd.DataFrame) -> str:
    if method_df.empty or "method" not in method_df.columns or "avg_sharpe" not in method_df.columns:
        return ""
    d = method_df.sort_values("avg_sharpe", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=d["avg_sharpe"],
            y=d["method"].astype(str),
            orientation="h",
            marker=dict(color="#38bdf8", line=dict(color="#0ea5e9", width=1)),
        )
    )
    apply_dark_chart_layout(fig, height=460, showlegend=False, left_margin=160)
    fig.update_layout(
        title=dict(text="Average Sharpe by Method"),
    )
    return _pio_html(fig)


def make_method_return_drawdown_chart(method_df: pd.DataFrame) -> str:
    if (
        method_df.empty
        or "method" not in method_df.columns
        or "avg_max_drawdown" not in method_df.columns
        or "avg_total_return" not in method_df.columns
    ):
        return ""
    d = method_df.copy()
    sizes = d["n_pairs"].astype(float) if "n_pairs" in d.columns else pd.Series([20.0] * len(d))
    sizes = sizes.fillna(10.0).clip(lower=8, upper=60)
    fig = go.Figure(
        go.Scatter(
            x=d["avg_max_drawdown"],
            y=d["avg_total_return"],
            mode="markers+text",
            text=d["method"].astype(str),
            textposition="top center",
            marker=dict(size=sizes, color="#22c55e", line=dict(color="#e5e7eb", width=0.5), opacity=0.85),
            hovertemplate=(
                "<b>%{text}</b><br>Drawdown: %{x:.2%}<br>Return: %{y:.2%}<extra></extra>"
            ),
        )
    )
    apply_dark_chart_layout(fig, height=500, showlegend=True)
    fig.update_layout(title=dict(text="Return vs Drawdown"))
    fig.update_xaxes(title="Avg max drawdown")
    fig.update_yaxes(title="Avg total return")
    return _pio_html(fig)


def make_method_total_return_bar(method_df: pd.DataFrame) -> str:
    if method_df.empty or "method" not in method_df.columns or "avg_total_return" not in method_df.columns:
        return ""
    d = method_df.sort_values("avg_total_return", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=d["avg_total_return"],
            y=d["method"].astype(str),
            orientation="h",
            marker=dict(color="#a78bfa", line=dict(color="#7c3aed", width=1)),
        )
    )
    apply_dark_chart_layout(fig, height=460, showlegend=False, left_margin=160)
    fig.update_layout(
        title=dict(text="Average Total Return by Method (OOS)"),
    )
    return _pio_html(fig)


def make_hit_rate_chart(method_df: pd.DataFrame) -> str:
    if method_df.empty or "method" not in method_df.columns or "avg_hit_rate" not in method_df.columns:
        return ""
    d = method_df.sort_values("avg_hit_rate", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=d["avg_hit_rate"],
            y=d["method"].astype(str),
            orientation="h",
            marker=dict(color="#34d399", line=dict(color="#059669", width=1)),
        )
    )
    apply_dark_chart_layout(fig, height=460, showlegend=False, left_margin=160)
    fig.update_layout(
        title=dict(text="Average Hit Rate by Method"),
    )
    fig.update_xaxes(tickformat=".0%")
    return _pio_html(fig)


def make_ml_score_distribution_chart(ml_df: pd.DataFrame) -> str:
    if ml_df.empty or "ml_score" not in ml_df.columns:
        return ""
    s = pd.to_numeric(ml_df["ml_score"], errors="coerce").dropna()
    if s.empty:
        return ""
    fig = go.Figure(go.Histogram(x=s, nbinsx=35, marker=dict(color="#38bdf8", line=dict(color="#0f172a", width=0.5))))
    apply_dark_chart_layout(fig, height=460, showlegend=False)
    fig.update_layout(title=dict(text="ML Score Distribution"))
    fig.update_xaxes(title="ml_score (predicted probability)")
    fig.update_yaxes(title="Count")
    return _pio_html(fig)


def make_ml_top_scores_bar(ml_df: pd.DataFrame, top_n: int = 12) -> str:
    if ml_df.empty or "ml_score" not in ml_df.columns:
        return ""
    lab = (
        ml_df["pair_id"].astype(str)
        if "pair_id" in ml_df.columns
        else ml_df.index.astype(str)
    )
    d = ml_df.assign(_lab=lab).sort_values("ml_score", ascending=True).tail(top_n)
    fig = go.Figure(
        go.Bar(
            x=d["ml_score"],
            y=d["_lab"],
            orientation="h",
            marker=dict(color="#fbbf24", line=dict(color="#b45309", width=1)),
        )
    )
    apply_dark_chart_layout(fig, height=460, showlegend=False, left_margin=160)
    fig.update_layout(
        title=dict(text="Top ML-Selected Pairs by Score"),
    )
    return _pio_html(fig)


def make_etf_heatmap(etf_method_df: pd.DataFrame) -> str:
    if etf_method_df.empty or "etf" not in etf_method_df.columns or "method" not in etf_method_df.columns:
        return ""
    if "avg_sharpe" not in etf_method_df.columns:
        return ""
    p = etf_method_df.pivot_table(index="etf", columns="method", values="avg_sharpe", aggfunc="mean")
    if p.empty:
        return ""
    fig = go.Figure(
        go.Heatmap(
            z=p.values,
            x=list(p.columns),
            y=list(p.index),
            colorscale="Blues",
            hovertemplate="ETF %{y}<br>%{x}<br>Sharpe: %{z:.3f}<extra></extra>",
        )
    )
    apply_dark_chart_layout(fig, height=520, showlegend=False)
    fig.update_layout(title=dict(text="ETF × Method Sharpe Heatmap"))
    fig.update_xaxes(side="bottom")
    return _pio_html(fig)


def make_top_pairs_scatter(oos_results: pd.DataFrame) -> str:
    if oos_results.empty or "sharpe" not in oos_results.columns or "max_drawdown" not in oos_results.columns:
        return ""
    d = oos_results.dropna(subset=["sharpe", "max_drawdown"]).copy()
    if d.empty:
        return ""
    if "method" not in d.columns:
        d["method"] = ""
    fig = go.Figure()
    for method, sub in d.groupby("method"):
        pid = sub["pair_id"].astype(str).tolist() if "pair_id" in sub.columns else [""] * len(sub)
        etf = sub["etf"].astype(str).tolist() if "etf" in sub.columns else [""] * len(sub)
        ret = sub["total_return"].tolist() if "total_return" in sub.columns else [float("nan")] * len(sub)
        ntr = sub["n_trades"].tolist() if "n_trades" in sub.columns else [float("nan")] * len(sub)
        cd = list(zip(pid, etf, ret, ntr))
        fig.add_trace(
            go.Scatter(
                x=sub["max_drawdown"],
                y=sub["sharpe"],
                mode="markers",
                name=str(method),
                marker=dict(size=9, opacity=0.75),
                customdata=cd,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>ETF %{customdata[1]}<br>"
                    "Sharpe %{y:.2f}<br>Max DD %{x:.2%}<br>"
                    "Return %{customdata[2]:.2%}<br>Trades %{customdata[3]}<extra></extra>"
                ),
            )
        )
    apply_dark_chart_layout(fig, height=500, showlegend=True)
    fig.update_layout(
        title=dict(text="Sharpe vs Drawdown by Pair"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    fig.update_xaxes(title="Max drawdown")
    fig.update_yaxes(title="Sharpe")
    return _pio_html(fig)


def make_trade_count_chart(oos_results: pd.DataFrame) -> str:
    if oos_results.empty or "n_trades" not in oos_results.columns:
        return ""
    nt = pd.to_numeric(oos_results["n_trades"], errors="coerce").dropna()
    if nt.empty:
        return ""
    fig = go.Figure(go.Histogram(x=nt, nbinsx=25, marker=dict(color="#64748b", line=dict(color="#0f172a", width=0.5))))
    apply_dark_chart_layout(fig, height=460, showlegend=False)
    fig.update_layout(title=dict(text="Number of Trades per Pair"))
    fig.update_xaxes(title="n_trades")
    fig.update_yaxes(title="Pairs (count)")
    return _pio_html(fig)


def make_top_unique_sharpe_bar(unique_df: pd.DataFrame, top_n: int = 15) -> str:
    if unique_df.empty or "sharpe" not in unique_df.columns:
        return ""
    d = unique_df.sort_values("sharpe", ascending=True).tail(top_n)
    lab = d["pair_id"].astype(str) if "pair_id" in d.columns else d.index.astype(str)
    fig = go.Figure(
        go.Bar(
            x=d["sharpe"],
            y=lab,
            orientation="h",
            marker=dict(color="#22d3ee", line=dict(color="#0891b2", width=1)),
        )
    )
    apply_dark_chart_layout(fig, height=460, showlegend=False, left_margin=160)
    fig.update_layout(
        title=dict(text="Top Unique Pairs"),
    )
    return _pio_html(fig)


def format_table_cell(column: str, value) -> str:
    """Format a single table cell for HTML display."""
    if value is None or value == "":
        return "—"
    if isinstance(value, str) and value.strip() == "":
        return "—"
    if isinstance(value, str):
        try:
            x = float(value)
        except ValueError:
            return value
    else:
        try:
            x = float(value)
        except (TypeError, ValueError):
            return str(value)
    if not np.isfinite(x):
        return "—"
    c = column.lower()
    if c in ("n_pairs", "n_trades", "total_trades") or c.endswith("_trades"):
        return str(int(round(x)))
    if "sharpe" in c or c.endswith("_sharpe"):
        return f"{x:.2f}"
    if "hit_rate" in c:
        return f"{100.0 * x:.2f}%"
    if "drawdown" in c:
        return f"{100.0 * x:.2f}%"
    if (c.endswith("_return") or c == "total_return") and "corr" not in c:
        return f"{100.0 * x:.2f}%"
    if "ml_score" in c or (c.endswith("_score") and "pair" not in c):
        return f"{x:.4f}"
    if abs(x) < 0.01 or abs(x) > 1000:
        return f"{x:.4g}"
    return f"{x:.4f}"


def dataframe_to_display_records(
    df: pd.DataFrame,
    max_rows: int = 25,
) -> tuple[list[dict], list[str], bool]:
    """String-formatted rows for tables; truncate to ``max_rows``."""
    if df.empty:
        return [], [], False
    truncated = len(df) > max_rows
    sub = df.head(max_rows)
    cols = list(sub.columns)
    rows: list[dict] = []
    for _, r in sub.iterrows():
        rows.append({c: format_table_cell(c, r[c]) for c in cols})
    return rows, cols, truncated


def sharpe_interpretation(sharpe_str: str) -> str:
    """Human-readable line from formatted Sharpe or raw."""
    try:
        s = float(str(sharpe_str).replace("%", "").strip())
    except (TypeError, ValueError):
        return "Sharpe could not be interpreted for this pair."
    if s > 1.0:
        return "This pair showed strong risk-adjusted performance under the tested rules."
    if s > 0.0:
        return "This pair showed positive but moderate risk-adjusted performance."
    return "This pair did not perform well under the tested rules."


def make_pair_charts(
    prices: pd.DataFrame,
    ticker_1: str,
    ticker_2: str,
    bt: dict | None = None,
) -> tuple[str, str, str]:
    """Build three Plotly figures; return HTML divs (no ``plotly.js``).

    If ``bt`` is provided (output of ``backtest_pair``), it is reused so the
    z-score and equity panels match the same simulation.
    """
    empty = ("", "", "")
    if prices.empty or ticker_1 not in prices.columns or ticker_2 not in prices.columns:
        return empty

    p1 = prices[ticker_1].astype(float)
    p2 = prices[ticker_2].astype(float)
    aligned = pd.concat([p1.rename("a"), p2.rename("b")], axis=1).dropna(how="any")
    if len(aligned) < 5:
        return empty

    # A — normalized prices
    a0, b0 = float(aligned["a"].iloc[0]), float(aligned["b"].iloc[0])
    if not (np.isfinite(a0) and np.isfinite(b0) and a0 != 0 and b0 != 0):
        return empty
    n1 = aligned["a"] / a0 * 100.0
    n2 = aligned["b"] / b0 * 100.0
    fig_a = go.Figure()
    fig_a.add_trace(
        go.Scatter(x=aligned.index, y=n1, name=ticker_1, line=dict(color="#38bdf8", width=2))
    )
    fig_a.add_trace(
        go.Scatter(x=aligned.index, y=n2, name=ticker_2, line=dict(color="#22c55e", width=2))
    )
    apply_dark_chart_layout(fig_a, height=500, showlegend=True)
    fig_a.update_layout(title=dict(text="Normalized Price Movement"))
    html_a = _pio_html(fig_a)

    if bt is None:
        bt = backtest_pair(prices, ticker_1, ticker_2)
    trades = bt.get("trades") or pd.DataFrame()
    eq = bt.get("equity_curve") or pd.DataFrame()

    # B — z-score (prefer backtest panel index / zscore if present)
    fig_b = go.Figure()
    z_series = pd.Series(dtype=float)
    z_index = None
    if not eq.empty and "zscore" in eq.columns:
        z_series = eq["zscore"].replace([np.inf, -np.inf], np.nan)
        z_index = eq.index
    else:
        panel = compute_spread_and_zscore(prices, ticker_1, ticker_2)
        if not panel.empty and "zscore" in panel.columns:
            z_series = panel["zscore"].replace([np.inf, -np.inf], np.nan)
            z_index = panel.index

    if z_index is not None and len(z_series):
        fig_b.add_trace(
            go.Scatter(
                x=z_index,
                y=z_series,
                name="Z-score",
                line=dict(color="#a78bfa", width=1.5),
                connectgaps=False,
            )
        )
        for yv, name, dash in [(2.0, "+2", "dot"), (-2.0, "-2", "dot"), (0.0, "0", "dash")]:
            fig_b.add_hline(
                y=yv,
                line=dict(color="#64748b", width=1, dash=dash),
                annotation_text=name,
                annotation_position="right",
            )
        if not trades.empty and "entry_date" in trades.columns:
            entry_ix = pd.to_datetime(trades["entry_date"], errors="coerce")
            zs = z_series.sort_index()
            z_mark: list[float] = []
            for d in entry_ix:
                if pd.isna(d) or zs.empty:
                    z_mark.append(float("nan"))
                    continue
                pos = int(zs.index.searchsorted(d))
                if pos >= len(zs):
                    pos = len(zs) - 1
                elif pos > 0:
                    dt_a = abs(zs.index[pos] - d)
                    dt_b = abs(zs.index[pos - 1] - d)
                    if dt_b < dt_a:
                        pos = pos - 1
                z_mark.append(float(zs.iloc[pos]))
            fig_b.add_trace(
                go.Scatter(
                    x=entry_ix,
                    y=z_mark,
                    mode="markers",
                    name="Trade entry",
                    marker=dict(
                        size=10,
                        color="#fbbf24",
                        symbol="diamond",
                        line=dict(width=1, color="#0f172a"),
                    ),
                )
            )
    apply_dark_chart_layout(fig_b, height=500, showlegend=True)
    fig_b.update_layout(title=dict(text="Spread Z-Score and Trading Thresholds"))
    html_b = _pio_html(fig_b)

    # C — equity
    fig_c = go.Figure()
    if not eq.empty and "equity" in eq.columns:
        fig_c.add_trace(
            go.Scatter(
                x=eq.index,
                y=eq["equity"].astype(float),
                name="Equity",
                line=dict(color="#38bdf8", width=2),
                fill="tozeroy",
                fillcolor="rgba(56,189,248,0.12)",
            )
        )
    apply_dark_chart_layout(fig_c, height=500, showlegend=True)
    fig_c.update_layout(title=dict(text="Strategy Equity Curve"))
    html_c = _pio_html(fig_c)

    return html_a, html_b, html_c


def _extract_two_close_series(raw: pd.DataFrame, t1: str, t2: str) -> tuple[pd.Series, pd.Series]:
    """Extract close series from yfinance download output."""
    if raw.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float)

    if isinstance(raw.columns, pd.MultiIndex):
        if ("Close", t1) in raw.columns and ("Close", t2) in raw.columns:
            a = pd.to_numeric(raw[("Close", t1)], errors="coerce")
            b = pd.to_numeric(raw[("Close", t2)], errors="coerce")
        elif (t1, "Close") in raw.columns and (t2, "Close") in raw.columns:
            a = pd.to_numeric(raw[(t1, "Close")], errors="coerce")
            b = pd.to_numeric(raw[(t2, "Close")], errors="coerce")
        else:
            return pd.Series(dtype=float), pd.Series(dtype=float)
    else:
        a = pd.to_numeric(raw.get("Close", pd.Series(dtype=float)), errors="coerce")
        b = pd.Series(dtype=float)

    if a.empty or b.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    return a.rename(t1), b.rename(t2)


def compute_live_signal_from_prices(
    px1: pd.Series,
    px2: pd.Series,
    lookback: int = 252,
) -> tuple[dict[str, float | str], pd.DataFrame]:
    """Compute spread/zscore signal from latest daily prices."""
    aligned = pd.concat([px1.rename("a"), px2.rename("b")], axis=1).dropna()
    if len(aligned) < 60:
        raise ValueError("Not enough overlapping history to compute a stable live signal.")

    lb = int(max(60, min(lookback, len(aligned) - 1)))
    tail = aligned.tail(lb)
    var_b = float(np.var(tail["b"].values))
    beta = float(np.cov(tail["a"].values, tail["b"].values)[0, 1] / var_b) if var_b > 0 else 1.0

    spread = aligned["a"] - beta * aligned["b"]
    roll_mean = spread.rolling(lb, min_periods=max(30, lb // 2)).mean()
    roll_std = spread.rolling(lb, min_periods=max(30, lb // 2)).std(ddof=0)
    z = (spread - roll_mean) / roll_std.replace(0, np.nan)

    latest_z = float(z.dropna().iloc[-1]) if z.notna().any() else float("nan")
    latest_spread = float(spread.iloc[-1])

    if not np.isfinite(latest_z):
        signal = "HOLD / WAIT"
        signal_type = "wait"
    elif abs(latest_z) > 3:
        signal = "STOP / EXTREME DIVERGENCE"
        signal_type = "stop"
    elif latest_z > 2:
        signal = "ENTER SHORT SPREAD: short ticker_1, long hedge leg ticker_2"
        signal_type = "enter"
    elif latest_z < -2:
        signal = "ENTER LONG SPREAD: long ticker_1, short hedge leg ticker_2"
        signal_type = "enter"
    elif abs(latest_z) < 0.25:
        signal = "EXIT / NO POSITION"
        signal_type = "exit"
    else:
        signal = "HOLD / WAIT"
        signal_type = "wait"

    panel = pd.DataFrame(
        {
            "px1": aligned["a"],
            "px2": aligned["b"],
            "spread": spread,
            "zscore": z,
        }
    )
    out = {
        "beta": beta,
        "latest_zscore": latest_z,
        "latest_spread": latest_spread,
        "signal": signal,
        "signal_type": signal_type,
        "latest_date": aligned.index[-1],
        "latest_px1": float(aligned["a"].iloc[-1]),
        "latest_px2": float(aligned["b"].iloc[-1]),
    }
    return out, panel


def make_live_monitor_charts(panel: pd.DataFrame, ticker_1: str, ticker_2: str, lookback: int) -> tuple[str, str]:
    """Build normalized price and z-score charts for live monitor."""
    if panel.empty:
        return "", ""
    p = panel.tail(max(60, int(lookback))).copy()
    if p.empty:
        return "", ""

    # normalized prices
    a0 = float(p["px1"].iloc[0])
    b0 = float(p["px2"].iloc[0])
    if a0 == 0 or b0 == 0:
        return "", ""
    n1 = p["px1"] / a0 * 100.0
    n2 = p["px2"] / b0 * 100.0
    fig_a = go.Figure()
    fig_a.add_trace(go.Scatter(x=p.index, y=n1, name=ticker_1, line=dict(color="#38bdf8", width=2)))
    fig_a.add_trace(go.Scatter(x=p.index, y=n2, name=ticker_2, line=dict(color="#22c55e", width=2)))
    apply_dark_chart_layout(fig_a, height=500, showlegend=True)
    fig_a.update_layout(title=dict(text="Recent Normalized Prices"))

    # z-score chart
    fig_b = go.Figure()
    fig_b.add_trace(
        go.Scatter(
            x=p.index,
            y=p["zscore"],
            name="Z-score",
            line=dict(color="#a78bfa", width=1.8),
            connectgaps=False,
        )
    )
    for yv, nm, dash in [(2.0, "+2", "dot"), (-2.0, "-2", "dot"), (0.0, "0", "dash"), (3.0, "+3", "dot"), (-3.0, "-3", "dot")]:
        fig_b.add_hline(y=yv, line=dict(color="#64748b", width=1, dash=dash), annotation_text=nm, annotation_position="right")
    z_valid = p["zscore"].dropna()
    if not z_valid.empty:
        fig_b.add_trace(
            go.Scatter(
                x=[z_valid.index[-1]],
                y=[float(z_valid.iloc[-1])],
                mode="markers",
                marker=dict(size=12, color="#fbbf24", line=dict(color="#0f172a", width=1)),
                name="Latest signal",
            )
        )
    apply_dark_chart_layout(fig_b, height=500, showlegend=True)
    fig_b.update_layout(title=dict(text="Recent Spread Z-Score"))

    return _pio_html(fig_a), _pio_html(fig_b)


def _tables_dir() -> Path:
    return TABLES_DIR


def _any_required_missing() -> bool:
    return not all((_tables_dir() / name).is_file() for name in REQUIRED_CSV_NAMES)


@app.context_processor
def inject_globals() -> dict:
    return {
        "oos_period_label": "2024-01-01 to 2026-04-01",
        "results_missing": _any_required_missing(),
        "missing_message": "Results file not found. Run python main.py first.",
    }


@app.route("/")
def index():
    methods_df = load_csv_safe(_tables_dir() / "final_method_comparison.csv")
    oos_df = load_csv_safe(_tables_dir() / "oos_results_all_methods.csv")

    best_method = ""
    ml_sharpe = None
    best_baseline_sharpe = None
    best_baseline_name = ""
    n_methods = 0
    ml_vs_baseline = None

    if not methods_df.empty and "avg_sharpe" in methods_df.columns:
        n_methods = int(methods_df["method"].nunique())
        sorted_m = methods_df.sort_values("avg_sharpe", ascending=False, na_position="last")
        if not sorted_m.empty:
            best_method = str(sorted_m.iloc[0]["method"])
        ml_rows = methods_df[methods_df["method"].astype(str) == "ml"]
        if not ml_rows.empty:
            ml_sharpe = float(ml_rows["avg_sharpe"].iloc[0])
        bl = methods_df[methods_df["method"].astype(str) != "ml"]
        if not bl.empty and "avg_sharpe" in bl.columns:
            i = bl["avg_sharpe"].idxmax()
            best_baseline_name = str(bl.loc[i, "method"])
            best_baseline_sharpe = float(bl.loc[i, "avg_sharpe"])
        if ml_sharpe is not None and best_baseline_sharpe is not None:
            ml_vs_baseline = ml_sharpe - best_baseline_sharpe

    n_oos_rows = int(len(oos_df)) if not oos_df.empty else 0

    chart_method_sharpe = make_method_sharpe_chart(methods_df)
    chart_return_dd = make_method_return_drawdown_chart(methods_df)

    return render_template(
        "index.html",
        best_method=best_method,
        ml_sharpe=ml_sharpe,
        best_baseline_name=best_baseline_name,
        best_baseline_sharpe=best_baseline_sharpe,
        ml_vs_baseline=ml_vs_baseline,
        n_methods=n_methods,
        n_oos_rows=n_oos_rows,
        chart_method_sharpe=chart_method_sharpe,
        chart_return_dd=chart_return_dd,
    )


@app.route("/methods")
def methods():
    df = load_csv_safe(_tables_dir() / "final_method_comparison.csv")
    if not df.empty and "avg_sharpe" in df.columns:
        df = df.sort_values("avg_sharpe", ascending=False, na_position="last")
    best_name = ""
    if not df.empty and "method" in df.columns and "avg_sharpe" in df.columns:
        try:
            best_name = str(df.loc[df["avg_sharpe"].idxmax(), "method"])
        except (TypeError, ValueError, KeyError):
            best_name = ""
    rows, cols, table_truncated = dataframe_to_display_records(df, max_rows=25)
    return render_template(
        "methods.html",
        columns=cols,
        rows=rows,
        best_method_name=best_name,
        table_truncated=table_truncated,
        chart_method_sharpe=make_method_sharpe_chart(df),
        chart_total_return=make_method_total_return_bar(df),
        chart_hit_rate=make_hit_rate_chart(df),
        chart_return_dd=make_method_return_drawdown_chart(df),
    )


@app.route("/pairs")
def pairs():
    cols_keep = [
        "method",
        "pair_id",
        "etf",
        "sharpe",
        "total_return",
        "max_drawdown",
        "hit_rate",
        "n_trades",
    ]
    top15 = load_csv_safe(_tables_dir() / "top_15_oos_pairs_by_sharpe.csv")
    top15u = load_csv_safe(_tables_dir() / "top_15_unique_oos_pairs_by_sharpe.csv")
    oos_full = load_csv_safe(_tables_dir() / "oos_results_all_methods.csv")
    if not top15.empty:
        for c in cols_keep:
            if c not in top15.columns:
                top15[c] = ""
    if not top15u.empty:
        for c in cols_keep:
            if c not in top15u.columns:
                top15u[c] = ""
    c1 = [c for c in cols_keep if c in top15.columns] if not top15.empty else cols_keep
    c2 = [c for c in cols_keep if c in top15u.columns] if not top15u.empty else cols_keep
    sub_m = top15[c1] if c1 and not top15.empty else pd.DataFrame()
    sub_u = top15u[c2] if c2 and not top15u.empty else pd.DataFrame()
    rows_method, cols_method, trunc_m = dataframe_to_display_records(sub_m, max_rows=25)
    rows_unique, cols_unique, trunc_u = dataframe_to_display_records(sub_u, max_rows=25)
    return render_template(
        "pairs.html",
        cols_method=cols_method,
        rows_method=rows_method,
        cols_unique=cols_unique,
        rows_unique=rows_unique,
        trunc_method=trunc_m,
        trunc_unique=trunc_u,
        chart_top_unique=make_top_unique_sharpe_bar(top15u if not top15u.empty else pd.DataFrame()),
        chart_pair_scatter=make_top_pairs_scatter(oos_full),
        chart_trade_count=make_trade_count_chart(oos_full),
    )


@app.route("/etfs")
def etfs():
    df_all = load_csv_safe(_tables_dir() / "final_etf_method_comparison.csv")
    df = df_all.copy()
    etf_filter = request.args.get("etf", type=str)
    etf_filter = etf_filter.strip().upper() if etf_filter else None
    etf_list: list[str] = []
    if not df.empty and "etf" in df.columns:
        etf_list = sorted(df["etf"].dropna().astype(str).unique().tolist())
        if etf_filter:
            df = df[df["etf"].astype(str).str.upper() == etf_filter]
    if not df.empty and "avg_sharpe" in df.columns:
        df = df.sort_values(["etf", "avg_sharpe"], ascending=[True, False], na_position="last")
    rows, cols, table_truncated = dataframe_to_display_records(df, max_rows=25)
    return render_template(
        "etfs.html",
        columns=cols,
        rows=rows,
        etf_list=etf_list,
        active_etf=etf_filter,
        table_truncated=table_truncated,
        chart_etf_heatmap=make_etf_heatmap(df_all),
    )


@app.route("/ml")
def ml_page():
    df = load_csv_safe(_tables_dir() / "ml_selected_pairs.csv")
    scored_path = _tables_dir() / "ml_scored_pairs.csv"
    scored_df = load_csv_safe(scored_path)
    ml_hist_df = scored_df if not scored_df.empty else df
    top_by_score = pd.DataFrame()
    if not df.empty and "ml_score" in df.columns:
        top_by_score = df.sort_values("ml_score", ascending=False, na_position="last").head(20)
    cols_all = list(df.columns) if not df.empty else []
    cols_top = list(top_by_score.columns) if not top_by_score.empty else cols_all
    rows_all, cols_all_fmt, trunc_all = dataframe_to_display_records(df, max_rows=25)
    rows_top, cols_top_fmt, _ = dataframe_to_display_records(top_by_score, max_rows=25)

    oos = load_csv_safe(_tables_dir() / "oos_results_all_methods.csv")
    ml_oos = pd.DataFrame()
    if not oos.empty and not df.empty and "pair_id" in oos.columns and "pair_id" in df.columns:
        sel = set(df["pair_id"].astype(str).unique())
        ml_oos = oos[oos["pair_id"].astype(str).isin(sel) & (oos["method"].astype(str) == "ml")].copy()
        if not ml_oos.empty and "sharpe" in ml_oos.columns:
            ml_oos = ml_oos.sort_values("sharpe", ascending=False, na_position="last")
    rows_ml_oos, cols_ml_oos, trunc_oos = dataframe_to_display_records(ml_oos, max_rows=25)

    return render_template(
        "ml.html",
        columns=cols_all_fmt or cols_all,
        rows_all=rows_all,
        columns_top=cols_top_fmt or cols_top,
        rows_top=rows_top,
        table_truncated_all=trunc_all,
        columns_ml_oos=cols_ml_oos,
        rows_ml_oos=rows_ml_oos,
        table_truncated_ml_oos=trunc_oos,
        chart_ml_hist=make_ml_score_distribution_chart(ml_hist_df),
        chart_ml_top_scores=make_ml_top_scores_bar(df),
    )


@app.route("/results")
def results_raw():
    df = load_csv_safe(_tables_dir() / "oos_results_all_methods.csv")
    total_rows = int(len(df))
    if not df.empty and "sharpe" in df.columns:
        df = df.sort_values("sharpe", ascending=False, na_position="last")
    rows, cols, truncated = dataframe_to_display_records(df, max_rows=25)
    return render_template(
        "results.html",
        columns=cols,
        rows=rows,
        table_truncated=truncated,
        total_rows=total_rows,
    )


@app.route("/pair-explorer")
def pair_explorer():
    pairs_df = get_available_pairs()
    prices, price_err = load_prices_safe()

    pair_id = request.args.get("pair_id", type=str)
    pair_id = pair_id.strip() if pair_id else None

    if not pairs_df.empty:
        if not pair_id or pair_id not in pairs_df["pair_id"].astype(str).values:
            pair_id = str(pairs_df.iloc[0]["pair_id"])

    row = pd.Series(dtype=object)
    if pair_id and not pairs_df.empty:
        m = pairs_df["pair_id"].astype(str) == str(pair_id)
        if m.any():
            row = pairs_df.loc[m].iloc[0]

    t1 = str(row["ticker_1"]) if not row.empty and "ticker_1" in row.index else ""
    t2 = str(row["ticker_2"]) if not row.empty and "ticker_2" in row.index else ""

    chart_prices = chart_z = chart_eq = ""
    sharpe_raw: float | None = None
    sharpe_interpret = ""
    metrics: dict[str, str] = {
        "sharpe": "N/A",
        "total_return": "N/A",
        "max_drawdown": "N/A",
        "n_trades": "N/A",
        "hit_rate": "N/A",
        "avg_holding_days": "N/A",
    }
    trade_rows: list[dict] = []
    trade_columns: list[str] = []
    explorer_error = ""

    if pairs_df.empty:
        explorer_error = "Run python main.py first to generate results (pair lists)."
    elif price_err:
        explorer_error = price_err
    elif not t1 or not t2:
        explorer_error = "Invalid pair selection."
    else:
        try:
            bt = backtest_pair(prices, t1, t2)
            m = bt.get("metrics") or {}
            try:
                sharpe_raw = float(m.get("sharpe"))
                if not np.isfinite(sharpe_raw):
                    sharpe_raw = None
            except (TypeError, ValueError):
                sharpe_raw = None
            metrics["sharpe"] = format_metric(m.get("sharpe"), 2, False)
            metrics["total_return"] = format_metric(m.get("total_return"), 4, True)
            metrics["max_drawdown"] = format_metric(m.get("max_drawdown"), 4, True)
            metrics["n_trades"] = str(int(m.get("n_trades", 0) or 0))
            metrics["hit_rate"] = format_metric(m.get("hit_rate"), 2, True)
            metrics["avg_holding_days"] = format_metric(m.get("avg_holding_days"), 2, False)
            tr_df = bt.get("trades")
            if isinstance(tr_df, pd.DataFrame) and not tr_df.empty:
                if "exit_date" in tr_df.columns:
                    tr_df["exit_date"] = pd.to_datetime(tr_df["exit_date"], errors="coerce")
                if "entry_date" in tr_df.columns:
                    tr_df["entry_date"] = pd.to_datetime(tr_df["entry_date"], errors="coerce")
                sort_cols = [c for c in ["exit_date", "entry_date"] if c in tr_df.columns]
                if sort_cols:
                    tr_df = tr_df.sort_values(sort_cols, ascending=[False] * len(sort_cols), na_position="last")
                trade_columns = list(tr_df.columns)
                trade_rows = df_to_records(tr_df)
            chart_prices, chart_z, chart_eq = make_pair_charts(prices, t1, t2, bt=bt)
            if not chart_prices:
                explorer_error = "Could not build charts (insufficient overlapping price history)."
        except Exception as exc:  # noqa: BLE001
            explorer_error = f"Backtest or chart error: {exc}"

    if sharpe_raw is not None:
        sharpe_interpret = sharpe_interpretation(str(sharpe_raw))
    elif metrics["sharpe"] != "N/A":
        sharpe_interpret = sharpe_interpretation(metrics["sharpe"])

    options = df_to_records(pairs_df)
    meta = {
        "pair_id": str(pair_id) if pair_id else "",
        "method": str(row.get("method", "")) if not row.empty else "",
        "etf": str(row.get("etf", "")) if not row.empty else "",
        "ticker_1": t1,
        "ticker_2": t2,
        "sharpe_csv": format_metric(row.get("sharpe"), 4, False) if not row.empty else "N/A",
        "total_return_csv": format_metric(row.get("total_return"), 4, True) if not row.empty else "N/A",
    }

    if trade_rows and trade_columns:
        tr_df = pd.DataFrame(trade_rows).reindex(columns=trade_columns, fill_value=np.nan)
        trade_rows_disp, trade_columns_disp, _ = dataframe_to_display_records(tr_df, max_rows=100)
    else:
        trade_rows_disp, trade_columns_disp = [], []

    return render_template(
        "pair_explorer.html",
        pair_options=options,
        selected_pair_id=str(pair_id) if pair_id else "",
        meta=meta,
        metrics=metrics,
        sharpe_interpret=sharpe_interpret,
        chart_prices_html=chart_prices,
        chart_zscore_html=chart_z,
        chart_equity_html=chart_eq,
        trade_columns=trade_columns_disp,
        trade_rows=trade_rows_disp,
        explorer_error=explorer_error,
    )


@app.route("/live")
def live_monitor():
    pairs_df = get_live_monitor_pairs()
    lookback = request.args.get("lookback", default=252, type=int) or 252
    lookback = int(max(60, min(lookback, 504)))
    pair_id = request.args.get("pair_id", type=str)
    pair_id = pair_id.strip() if pair_id else None

    # Default selection: top ML pair if present, otherwise top unique OOS pair.
    if pair_id is None and not pairs_df.empty:
        ml = pairs_df[pairs_df["method"].astype(str).str.lower() == "ml"].copy()
        if not ml.empty:
            if "ml_score" in ml.columns:
                ml = ml.sort_values("ml_score", ascending=False, na_position="last")
            pair_id = str(ml.iloc[0]["pair_id"])
        else:
            pair_id = str(pairs_df.iloc[0]["pair_id"])
    if pair_id and not pairs_df.empty and pair_id not in pairs_df["pair_id"].astype(str).values:
        pair_id = str(pairs_df.iloc[0]["pair_id"])

    selected = pd.Series(dtype=object)
    if pair_id and not pairs_df.empty:
        m = pairs_df["pair_id"].astype(str) == str(pair_id)
        if m.any():
            selected = pairs_df.loc[m].iloc[0]

    t1 = str(selected.get("ticker_1", "")) if not selected.empty else ""
    t2 = str(selected.get("ticker_2", "")) if not selected.empty else ""
    live_error = ""
    chart_prices_html = ""
    chart_zscore_html = ""
    live = {
        "latest_date": "N/A",
        "latest_px1": "N/A",
        "latest_px2": "N/A",
        "beta": "N/A",
        "latest_spread": "N/A",
        "latest_zscore": "N/A",
        "signal": "HOLD / WAIT",
        "signal_type": "wait",
    }

    if pairs_df.empty:
        live_error = "Run python main.py first to generate pair lists."
    elif not t1 or not t2:
        live_error = "Invalid pair selection."
    else:
        try:
            raw = yf.download(
                [t1, t2],
                period="2y",
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=False,
            )
            px1, px2 = _extract_two_close_series(raw, t1, t2)
            if px1.empty or px2.empty:
                raise ValueError("No usable close prices returned.")
            out, panel = compute_live_signal_from_prices(px1, px2, lookback=lookback)
            chart_prices_html, chart_zscore_html = make_live_monitor_charts(panel, t1, t2, lookback=lookback)
            live = {
                "latest_date": pd.to_datetime(out["latest_date"]).strftime("%Y-%m-%d"),
                "latest_px1": format_table_cell("latest_px1", out["latest_px1"]),
                "latest_px2": format_table_cell("latest_px2", out["latest_px2"]),
                "beta": format_table_cell("beta", out["beta"]),
                "latest_spread": format_table_cell("spread", out["latest_spread"]),
                "latest_zscore": format_table_cell("zscore", out["latest_zscore"]),
                "signal": str(out["signal"]),
                "signal_type": str(out["signal_type"]),
            }
        except Exception:  # noqa: BLE001
            live_error = "Could not fetch latest data. Check internet connection or ticker availability."

    return render_template(
        "live_monitor.html",
        pair_options=df_to_records(pairs_df),
        selected_pair_id=str(pair_id) if pair_id else "",
        ticker_1=t1,
        ticker_2=t2,
        lookback=lookback,
        live=live,
        live_error=live_error,
        chart_prices_html=chart_prices_html,
        chart_zscore_html=chart_zscore_html,
    )


@app.route("/explorer")
def explorer_alias():
    """Alias for Pair Explorer (same query string)."""
    dest = url_for("pair_explorer")
    if request.query_string:
        dest = f"{dest}?{request.query_string.decode()}"
    return redirect(dest, code=307)
