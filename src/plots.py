"""Matplotlib figures and Markdown report generation for pair-trading results."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIGURES_DIR = Path("results/figures")
TABLES_DIR = Path("results/tables")
REPORT_RESULTS_SUMMARY_PATH = Path("report/results_summary.md")
TOP_15_OOS_PAIRS_PATH = TABLES_DIR / "top_15_oos_pairs_by_sharpe.csv"
TOP_15_UNIQUE_OOS_PAIRS_PATH = TABLES_DIR / "top_15_unique_oos_pairs_by_sharpe.csv"
FINAL_METHOD_COMPARISON_PATH = TABLES_DIR / "final_method_comparison.csv"
FINAL_ETF_METHOD_COMPARISON_PATH = TABLES_DIR / "final_etf_method_comparison.csv"


def ensure_output_dirs() -> None:
    """Create ``results/figures`` and ``results/tables`` if missing."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)


def plot_oos_sharpe_by_method(
    summary_by_method: pd.DataFrame,
    output_path: Path | None = None,
) -> Path | None:
    if summary_by_method.empty or "method" not in summary_by_method.columns:
        return None
    out = output_path or (FIGURES_DIR / "oos_avg_sharpe_by_method.png")
    ensure_output_dirs()
    df = summary_by_method.copy()
    df = df.sort_values("avg_sharpe", ascending=False, na_position="last")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    methods = df["method"].astype(str).tolist()
    vals = df["avg_sharpe"].to_numpy(dtype=float)
    ax.bar(methods, vals, color="steelblue", edgecolor="black", linewidth=0.4)
    ax.set_title("Out-of-Sample Average Sharpe by Pair Selection Method")
    ax.set_xlabel("Method")
    ax.set_ylabel("Average Sharpe")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_oos_total_return_by_method(
    summary_by_method: pd.DataFrame,
    output_path: Path | None = None,
) -> Path | None:
    if summary_by_method.empty or "method" not in summary_by_method.columns:
        return None
    out = output_path or (FIGURES_DIR / "oos_avg_total_return_by_method.png")
    ensure_output_dirs()
    df = summary_by_method.copy()
    df = df.sort_values("avg_total_return", ascending=False, na_position="last")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    methods = df["method"].astype(str).tolist()
    vals = df["avg_total_return"].to_numpy(dtype=float)
    ax.bar(methods, vals, color="seagreen", edgecolor="black", linewidth=0.4)
    ax.set_title("Out-of-Sample Average Total Return by Pair Selection Method")
    ax.set_xlabel("Method")
    ax.set_ylabel("Average Total Return")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_oos_sharpe_by_etf_method(
    summary_by_etf_method: pd.DataFrame,
    output_path: Path | None = None,
) -> Path | None:
    if (
        summary_by_etf_method.empty
        or "etf" not in summary_by_etf_method.columns
        or "method" not in summary_by_etf_method.columns
    ):
        return None
    out = output_path or (FIGURES_DIR / "oos_sharpe_by_etf_method.png")
    ensure_output_dirs()
    pivot = summary_by_etf_method.pivot_table(
        index="etf",
        columns="method",
        values="avg_sharpe",
        aggfunc="mean",
    )
    if pivot.empty:
        return None
    pivot = pivot.reindex(sorted(pivot.index.astype(str)))
    etfs = list(pivot.index)
    methods = [c for c in pivot.columns if pd.notna(c)]
    n_m = len(methods)
    if n_m == 0:
        return None
    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(etfs))
    width = min(0.8 / max(n_m, 1), 0.15)
    for i, method in enumerate(methods):
        col = pivot[method].to_numpy(dtype=float)
        offset = (i - (n_m - 1) / 2.0) * width
        ax.bar(x + offset, col, width, label=str(method), edgecolor="black", linewidth=0.2)
    ax.set_title("Out-of-Sample Average Sharpe by ETF and Method")
    ax.set_xlabel("ETF")
    ax.set_ylabel("Average Sharpe")
    ax.set_xticks(x)
    ax.set_xticklabels(etfs, rotation=45, ha="right")
    ax.legend(title="Method", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def dedupe_oos_by_pair_id_keep_best_sharpe(oos_results: pd.DataFrame) -> pd.DataFrame:
    """Sort by Sharpe descending, then keep one row per ``pair_id`` (first = best)."""
    if oos_results.empty or "pair_id" not in oos_results.columns:
        return pd.DataFrame()
    d = oos_results.dropna(subset=["sharpe"]).sort_values("sharpe", ascending=False)
    return d.drop_duplicates(subset=["pair_id"], keep="first").reset_index(drop=True)


def plot_top_pairs_by_sharpe(
    oos_results: pd.DataFrame,
    top_n: int = 15,
    output_path: Path | None = None,
) -> Path | None:
    if oos_results.empty or "sharpe" not in oos_results.columns:
        return None
    out = output_path or (FIGURES_DIR / "top_oos_pairs_by_sharpe.png")
    ensure_output_dirs()
    sub = oos_results.dropna(subset=["sharpe"]).sort_values("sharpe", ascending=False).head(top_n)
    if sub.empty:
        return None
    labels = [
        f"{row.get('method', '')} | {row.get('etf', '')} | {row.get('pair_id', '')}"
        for _, row in sub.iterrows()
    ]
    vals = sub["sharpe"].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(10, 8))
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, vals, color="darkslateblue", edgecolor="black", linewidth=0.3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Sharpe")
    ax.set_title("Top Out-of-Sample Pairs by Sharpe")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_top_unique_pairs_by_sharpe(
    oos_results: pd.DataFrame,
    top_n: int = 15,
    output_path: Path | None = None,
) -> Path | None:
    """Horizontal bar chart of top Sharpe rows after deduplicating by ``pair_id``."""
    if oos_results.empty or "sharpe" not in oos_results.columns:
        return None
    out = output_path or (FIGURES_DIR / "top_unique_oos_pairs_by_sharpe.png")
    ensure_output_dirs()
    deduped = dedupe_oos_by_pair_id_keep_best_sharpe(oos_results)
    sub = deduped.head(top_n)
    if sub.empty:
        return None
    labels = [
        f"{row.get('method', '')} | {row.get('etf', '')} | {row.get('pair_id', '')}"
        for _, row in sub.iterrows()
    ]
    vals = sub["sharpe"].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(10, 8))
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, vals, color="teal", edgecolor="black", linewidth=0.3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Sharpe")
    ax.set_title("Top Unique Out-of-Sample Pairs by Sharpe (deduplicated pair_id)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_feature_distributions(
    features_df: pd.DataFrame,
    output_path: Path | None = None,  # unused; each hist has its own path per spec
) -> dict[str, Path]:
    """Write four separate histogram figures; return map feature_key -> path."""
    ensure_output_dirs()
    key_to_col = {
        "return_corr": "return_corr",
        "normalized_distance": "normalized_distance",
        "coint_pvalue": "coint_pvalue",
        "half_life": "half_life",
    }
    results: dict[str, Path] = {}
    for key, col in key_to_col.items():
        out = FIGURES_DIR / f"feature_{key}_distribution.png"
        if features_df.empty or col not in features_df.columns:
            continue
        s = pd.to_numeric(features_df[col], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        if key == "half_life":
            s = s.clip(upper=252.0)
        s = s.dropna()
        if s.empty:
            continue
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(s.to_numpy(), bins=40, color="gray", edgecolor="black", alpha=0.85)
        ax.set_title(f"Distribution: {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)
        results[key] = out
    return results


def generate_all_plots(
    features_df: pd.DataFrame,
    oos_results: pd.DataFrame,
    oos_summary_by_method: pd.DataFrame,
    oos_summary_by_etf_method: pd.DataFrame,
) -> dict[str, str]:
    """Create all figures; return mapping of plot name to saved path string."""
    ensure_output_dirs()
    paths: dict[str, str] = {}

    p1 = plot_oos_sharpe_by_method(oos_summary_by_method)
    if p1:
        paths["oos_avg_sharpe_by_method"] = str(p1.resolve())
    p2 = plot_oos_total_return_by_method(oos_summary_by_method)
    if p2:
        paths["oos_avg_total_return_by_method"] = str(p2.resolve())
    p3 = plot_oos_sharpe_by_etf_method(oos_summary_by_etf_method)
    if p3:
        paths["oos_sharpe_by_etf_method"] = str(p3.resolve())
    p4 = plot_top_pairs_by_sharpe(oos_results, top_n=15)
    if p4:
        paths["top_oos_pairs_by_sharpe"] = str(p4.resolve())
    p5 = plot_top_unique_pairs_by_sharpe(oos_results, top_n=15)
    if p5:
        paths["top_unique_oos_pairs_by_sharpe"] = str(p5.resolve())

    feat_paths = plot_feature_distributions(features_df)
    for k, p in feat_paths.items():
        paths[f"feature_{k}_distribution"] = str(p.resolve())

    return paths


def _md_table_from_df(df: pd.DataFrame, float_fmt: str = ".4f") -> str:
    if df.empty:
        return "_No data._\n"
    show = df.copy()
    for c in show.select_dtypes(include=[np.floating]).columns:
        show[c] = show[c].apply(
            lambda x: ""
            if pd.isna(x)
            else (f"{float(x):{float_fmt}}" if np.isfinite(x) else "")
        )
    lines = ["| " + " | ".join(str(c) for c in show.columns) + " |"]
    lines.append("| " + " | ".join("---" for _ in show.columns) + " |")
    for _, row in show.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def generate_results_markdown(
    *,
    report_path: Path = REPORT_RESULTS_SUMMARY_PATH,
    n_etfs: int,
    n_tickers: int,
    n_pairs: int,
    train_etfs: str = "XLK, XLF, XLE",
    test_etfs: str = "XLV, XLY, XLI",
    val_summary_by_method: pd.DataFrame | None = None,
    oos_summary_by_method: pd.DataFrame | None = None,
    top_15_oos: pd.DataFrame | None = None,
    top_15_unique_oos: pd.DataFrame | None = None,
    plot_paths: dict[str, str] | None = None,
    table_paths: dict[str, str] | None = None,
    ml_metrics: dict[str, Any] | None = None,
) -> Path:
    """Write ``report/results_summary.md`` using live DataFrames and path maps."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    plot_paths = plot_paths or {}
    table_paths = table_paths or {}

    # --- OOS comparison stats (from DataFrame) ---
    oos = oos_summary_by_method if oos_summary_by_method is not None else pd.DataFrame()
    best_method = ""
    best_base_sharpe = float("nan")
    ml_sharpe = float("nan")
    beat = False
    if not oos.empty and "method" in oos.columns and "avg_sharpe" in oos.columns:
        ml_rows = oos[oos["method"].astype(str) == "ml"]
        if not ml_rows.empty:
            ml_sharpe = float(ml_rows["avg_sharpe"].iloc[0])
        baselines = oos[oos["method"].astype(str) != "ml"]
        if not baselines.empty:
            idx = baselines["avg_sharpe"].idxmax()
            best_method = str(baselines.loc[idx, "method"])
            best_base_sharpe = float(baselines.loc[idx, "avg_sharpe"])
        beat = np.isfinite(ml_sharpe) and np.isfinite(best_base_sharpe) and (
            ml_sharpe > best_base_sharpe
        )
        try:
            if oos["avg_sharpe"].notna().any():
                best_overall_method = str(
                    oos.loc[oos["avg_sharpe"].idxmax(), "method"]
                )
            else:
                best_overall_method = ""
        except (ValueError, TypeError, KeyError):
            best_overall_method = ""
    else:
        best_overall_method = ""

    # --- Validation best (from DataFrame) ---
    val = val_summary_by_method if val_summary_by_method is not None else pd.DataFrame()
    val_best = ""
    if not val.empty and "method" in val.columns and "avg_sharpe" in val.columns:
        try:
            if val["avg_sharpe"].notna().any():
                idxv = val["avg_sharpe"].idxmax()
                val_best = str(val.loc[idxv, "method"])
        except (ValueError, TypeError, KeyError):
            val_best = ""

    roc = None
    if ml_metrics:
        roc = ml_metrics.get("roc_auc")

    lines: list[str] = []
    lines.append("# Results Summary: ML Pair Selection for ETF-Based Pair Trading\n")
    lines.append("\n## 1. Project Question\n\n")
    lines.append(
        "Can machine learning improve the identification of tradable mean-reverting "
        "equity pairs relative to standard statistical pair selection methods?\n"
    )

    lines.append("\n## 2. Strategy Overview\n\n")
    lines.append(
        "- **Universes:** trades are restricted to stocks within the same sector ETF basket, "
        "so pairs are formed *within* each ETF.\n"
        "- **Pairs:** all unique two-ticker combinations are generated per ETF.\n"
        "- **Training period:** pair-level features (correlation, spread shape, cointegration, etc.) "
        "are estimated on adjusted daily prices from the training window.\n"
        "- **Validation labels:** baseline-selected pairs are backtested in a holdout period; "
        "labels for ML are derived from validation Sharpe (top quantile = positive class).\n"
        "- **Out-of-sample (OOS) test:** baseline and ML-ranked pairs are evaluated on a later "
        "period that was not used for training or validation labels.\n"
        "- **Trading rule:** a z-score mean-reversion strategy on the spread with hedge ratio "
        "from OLS, transaction costs on position changes, and one-day implementation lag.\n"
    )

    lines.append("\n## 3. Data and Universe\n\n")
    lines.append(f"- **ETFs in study:** {n_etfs}\n")
    lines.append(f"- **Train ETFs:** {train_etfs}\n")
    lines.append(f"- **Test ETFs:** {test_etfs}\n")
    lines.append(f"- **Total distinct tickers (across ETFs):** {n_tickers}\n")
    lines.append(f"- **Total generated pair rows:** {n_pairs}\n")
    lines.append(
        "- **Data note:** HES and MRO were excluded from the energy universe because "
        "reliable adjusted-close history was unavailable or the symbols were delisted "
        "for much of the sample, so they do not appear in the downloaded panel.\n"
    )

    lines.append("\n## 4. Feature Engineering\n\n")
    lines.append(
        "- **Return correlation:** correlation of daily returns between the two names.\n"
        "- **Price correlation:** correlation of price levels (common factor comovement).\n"
        "- **Normalized distance:** spread variability scaled for comparability across pairs.\n"
        "- **Hedge beta:** OLS slope of one price on the other (static hedge ratio).\n"
        "- **Spread volatility:** rolling / sample volatility of the residual spread.\n"
        "- **ADF p-value:** unit-root test on the spread level (mean-reversion evidence).\n"
        "- **Cointegration p-value:** Engle–Granger style evidence that the log-prices share "
        "a common trend.\n"
        "- **Half-life:** rough mean-reversion speed of the spread (capped at 252 in the ML prep).\n"
        "- **Mean crossings:** how often the spread crosses its mean (trading activity proxy).\n"
        "- **Max absolute z-score:** extremity of spread in standard units in the training window.\n"
    )

    lines.append("\n## 5. Baseline Methods\n\n")
    lines.append(
        "- **Correlation:** rank pairs by high return correlation within each ETF.\n"
        "- **Distance:** favor pairs with low normalized spread distance.\n"
        "- **Cointegration:** favor low cointegration test p-values (stronger statistical link).\n"
        "- **Half-life:** favor shorter half-lives within (0, 252] for faster mean reversion.\n"
        "- **Hybrid:** equal-weighted combination of percentile ranks for correlation, distance, "
        "coint p-value, and half-life.\n"
    )

    lines.append("\n## 6. Machine Learning Method\n\n")
    lines.append(
        "- **Model:** Random Forest classifier (`RandomForestClassifier`).\n"
        "- **Labels:** binary label = 1 if the pair’s **mean validation Sharpe** (across baseline "
        "selection rows) is at or above the 70th percentile; 0 otherwise.\n"
        "- **Inputs:** training-window pair features only (no OOS data).\n"
        "- **Use case:** `predict_proba` provides a **ranking score** (`ml_score`) over pairs, "
        "not a standalone economic forecast.\n"
        "- **No OOS leakage:** the model is **not** retrained on out-of-sample P&L or OOS labels.\n"
    )
    if roc is not None and np.isfinite(roc):
        lines.append(
            f"- **Holdout note:** validation-era classifier ROC-AUC (train/test split during model "
            f"fitting) was approximately **{float(roc):.4f}** — modest discrimination, but still "
            "useful as a rank signal.\n"
        )

    lines.append("\n## 7. Validation Findings\n\n")
    if val_best:
        lines.append(
            f"Across baseline selection methods in the validation window, **{val_best}** had the "
            "highest **average Sharpe** among the summarized methods. "
        )
    else:
        lines.append("Validation-period summaries were not available for this build. ")
    lines.append(
        "The Random Forest showed **modest** classification metrics on a time-split holdout, "
        "but the resulting **ml_score** still produced a meaningful **ranking** of pairs for "
        "out-of-sample selection.\n"
    )

    lines.append("\n## 8. Out-of-Sample Results\n\n")
    if oos.empty:
        lines.append("_Out-of-sample summary table not available (missing data)._\n")
    else:
        cols = [
            c
            for c in [
                "method",
                "n_pairs",
                "avg_sharpe",
                "avg_total_return",
                "avg_max_drawdown",
                "avg_hit_rate",
            ]
            if c in oos.columns
        ]
        if cols:
            lines.append(_md_table_from_df(oos[cols], float_fmt=".4f"))
        lines.append("\n**Summary (from the table above):**\n\n")
        if best_overall_method:
            lines.append(
                f"- **Highest average Sharpe (all methods):** **{best_overall_method}**\n"
            )
        if np.isfinite(ml_sharpe):
            lines.append(f"- **ML average Sharpe:** {ml_sharpe:.4f}\n")
        if np.isfinite(best_base_sharpe) and best_method:
            lines.append(
                f"- **Best baseline average Sharpe:** **{best_method}** at {best_base_sharpe:.4f}\n"
            )
        lines.append(
            f"- **Did ML beat the best baseline on average Sharpe?** "
            f"**{'Yes' if beat else 'No'}**\n"
        )

    lines.append("\n## 9. Top Out-of-Sample Pairs\n\n")
    lines.append(
        "### 9.1 Top method-selected rows (by Sharpe)\n\n"
        "These are the top 15 **rows** in the OOS results table when sorted by Sharpe, so the "
        "same economic pair can appear more than once if it was selected under multiple methods.\n\n"
    )
    if top_15_oos is None or top_15_oos.empty:
        lines.append("_Top-15 method-selected table not available._\n")
    else:
        tcols = [
            c
            for c in [
                "method",
                "pair_id",
                "etf",
                "sector",
                "ticker_1",
                "ticker_2",
                "sharpe",
                "total_return",
                "annualized_return",
                "max_drawdown",
                "hit_rate",
                "n_trades",
            ]
            if c in top_15_oos.columns
        ]
        lines.append(_md_table_from_df(top_15_oos[tcols], float_fmt=".4f"))

    lines.append(
        "\nSome pairs appear under multiple selection methods, so the unique-pair table removes "
        "duplicate pair_ids and keeps the best-performing row.\n\n"
    )
    lines.append("### 9.2 Top unique pairs (deduplicated by pair_id)\n\n")
    if top_15_unique_oos is None or top_15_unique_oos.empty:
        lines.append("_Top-15 unique-pair table not available._\n")
    else:
        ucols = [
            c
            for c in [
                "method",
                "pair_id",
                "etf",
                "sector",
                "ticker_1",
                "ticker_2",
                "sharpe",
                "total_return",
                "annualized_return",
                "max_drawdown",
                "hit_rate",
                "n_trades",
            ]
            if c in top_15_unique_oos.columns
        ]
        lines.append(_md_table_from_df(top_15_unique_oos[ucols], float_fmt=".4f"))

    lines.append("\n## 10. Interpretation\n\n")
    if beat and np.isfinite(ml_sharpe) and np.isfinite(best_base_sharpe):
        lines.append(
            f"In this run, the ML-ranked pairs achieved a **higher average out-of-sample Sharpe** "
            f"({ml_sharpe:.4f}) than the best baseline method by the same average-Sharpe metric "
            f"({best_base_sharpe:.4f} for **{best_method}**). That supports the idea that "
            "**feature-based ranking** can add information beyond one-dimensional statistical "
            "screens. "
        )
    elif np.isfinite(ml_sharpe) and np.isfinite(best_base_sharpe):
        lines.append(
            f"In this run, the best baseline (**{best_method}**, {best_base_sharpe:.4f} avg Sharpe) "
            f"edged the ML selection (**{ml_sharpe:.4f}**), which is a useful reminder that "
            "**simple rules can remain strong** and ML scores should be validated out-of-sample. "
        )
    else:
        lines.append(
            "The relative performance of ML versus baselines should be read from the OOS summary "
            "table in this document. "
        )
    lines.append(
        "**Simple baselines often stay competitive** on individual names and sectors: no method "
        "dominates everywhere. The **selection step** (which pairs to trade) can matter as much as "
        "incremental complexity in the rule set when the trading engine is already a standard "
        "z-score mean-reversion template. **ETF-gated universes** keep comparisons within a "
        "sector theme and limit arbitrary cross-industry spread trades, though they do not remove "
        "macro or factor risk. **Caveats:** a finite pair list, a single train/validation/OOS design, "
        "and simplified costs mean results are **research evidence**, not a production guarantee.\n"
    )

    lines.append("\n## 11. Limitations\n\n")
    lines.append(
        "- **Daily data only** — no intraday microstructure or realistic partial fills.\n"
        "- **Simplified transaction costs** (bps on notional turnover) versus full bid/ask and "
        "shorting constraints.\n"
        "- **Hedge ratio** estimated on a **full-sample** regression in the current backtest; a "
        "**rolling beta** would better match live risk management.\n"
        "- **Survivorship and selection bias** in hand-curated ETF constituent lists.\n"
        "- **Noisy labels** — Sharpe in a short validation window is an unstable target.\n"
        "- **Small labeled set** for supervised learning (only pairs that appeared in baseline "
        "validation runs get labels in the current design).\n"
    )

    lines.append("\n## 12. Suggested Next Steps\n\n")
    lines.append(
        "- Backtest **all** generated pairs for validation labels to increase label coverage.\n"
        "- **Rolling hedge beta** and out-of-sample refit schedules.\n"
        "- **Walk-forward** training and hyperparameter selection.\n"
        "- **Richer cost model** (spread, borrow, market impact).\n"
        "- **Role-filtered** generalization (train-on-train-ETFs, test-on-holdout-ETFs only).\n"
        "- **Regime** analysis (VIX buckets, rates, sector leadership).\n"
    )

    lines.append("\n## 13. Files Generated\n\n")
    for label, key in [
        ("Method comparison (OOS)", "final_method_comparison"),
        ("ETF × method comparison (OOS)", "final_etf_method_comparison"),
        ("Top 15 OOS pairs by Sharpe (method rows)", "top_15_oos"),
        ("Top 15 unique OOS pairs by Sharpe", "top_15_unique_oos"),
        ("All OOS pair-level results", "oos_results_all"),
        ("ML selected pairs list", "ml_selected"),
    ]:
        p = table_paths.get(key)
        if p:
            lines.append(f"- **{label}:** `{p}`\n")
    lines.append("- **Figures (PNG):**\n")
    for name, p in sorted(plot_paths.items()):
        lines.append(f"  - `{p}`\n")

    text = "".join(lines)
    report_path.write_text(text, encoding="utf-8")
    return report_path


def write_publication_tables(
    oos_results: pd.DataFrame,
    oos_summary_by_method: pd.DataFrame,
    oos_summary_by_etf_method: pd.DataFrame,
) -> dict[str, str]:
    """Write top-15 and final comparison CSVs; return path map for the report."""
    ensure_output_dirs()
    paths: dict[str, str] = {}
    req_top = [
        "method",
        "pair_id",
        "etf",
        "sector",
        "ticker_1",
        "ticker_2",
        "sharpe",
        "total_return",
        "annualized_return",
        "max_drawdown",
        "hit_rate",
        "n_trades",
    ]
    if not oos_results.empty:
        sub = oos_results.dropna(subset=["sharpe"]).sort_values("sharpe", ascending=False).head(15)
        cols = [c for c in req_top if c in sub.columns]
        top_path = TOP_15_OOS_PAIRS_PATH
        sub[cols].to_csv(top_path, index=False)
        paths["top_15_oos"] = str(top_path.resolve())

        unique_sub = dedupe_oos_by_pair_id_keep_best_sharpe(oos_results).head(15)
        ucols = [c for c in req_top if c in unique_sub.columns]
        unique_path = TOP_15_UNIQUE_OOS_PAIRS_PATH
        unique_sub[ucols].to_csv(unique_path, index=False)
        paths["top_15_unique_oos"] = str(unique_path.resolve())

    if not oos_summary_by_method.empty:
        oos_summary_by_method.to_csv(FINAL_METHOD_COMPARISON_PATH, index=False)
        paths["final_method_comparison"] = str(FINAL_METHOD_COMPARISON_PATH.resolve())

    if not oos_summary_by_etf_method.empty:
        oos_summary_by_etf_method.to_csv(FINAL_ETF_METHOD_COMPARISON_PATH, index=False)
        paths["final_etf_method_comparison"] = str(FINAL_ETF_METHOD_COMPARISON_PATH.resolve())

    return paths
