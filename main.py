"""Entry point: data, pairs, features, baselines, validation backtest, example run."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src import baselines
from src import backtest
from src import config
from src import data_loader
from src import evaluation
from src import features
from src import models
from src import pairs
from src import plots
from src import universe
from src.backtest import backtest_pair
from src.config import END_DATE, START_DATE, TRAIN_END_DATE, VALIDATION_END_DATE
from src.data_loader import PROCESSED_DATA_PATH, clean_price_data, load_price_data
from src.features import PAIR_FEATURES_TRAIN_PATH, compute_features_for_pairs
from src.pairs import PAIRS_CSV_PATH, generate_all_pairs
from src.universe import get_all_tickers, get_universe_summary


def main() -> None:
    _ = (config, universe, data_loader, pairs, features, backtest, baselines, models, evaluation, plots)

    print("Pair trading ML pipeline")
    print("=" * 60)

    summary = get_universe_summary()
    tickers = get_all_tickers()
    oos_results = pd.DataFrame()
    oos_by_method = pd.DataFrame()
    oos_by_etf_m = pd.DataFrame()
    ml_metrics_run: dict | None = None
    print(f"Universe: {len(summary)} ETFs, {len(tickers)} unique tickers.")
    print()

    prices = load_price_data()
    prices = clean_price_data(prices)
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(PROCESSED_DATA_PATH, index_label="Date")
    print(
        f"Prices: shape {prices.shape}, "
        f"{prices.index.min()} → {prices.index.max()} → {PROCESSED_DATA_PATH}"
    )
    print()

    if PAIRS_CSV_PATH.exists():
        pairs_df = pd.read_csv(PAIRS_CSV_PATH)
    else:
        pairs_df = generate_all_pairs(available_tickers=prices.columns)
        PAIRS_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
        pairs_df.to_csv(PAIRS_CSV_PATH, index=False)
    print(f"Pairs: {len(pairs_df)} rows → {PAIRS_CSV_PATH}")
    print()

    if PAIR_FEATURES_TRAIN_PATH.exists():
        feat_train = pd.read_csv(PAIR_FEATURES_TRAIN_PATH)
    else:
        feat_train = compute_features_for_pairs(
            prices,
            pairs_df,
            start_date=START_DATE,
            end_date=TRAIN_END_DATE,
        )
        PAIR_FEATURES_TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
        feat_train.to_csv(PAIR_FEATURES_TRAIN_PATH, index=False)
    print(f"Train-window features: {feat_train.shape} → {PAIR_FEATURES_TRAIN_PATH}")
    print()

    baseline_methods = [
        "correlation",
        "distance",
        "cointegration",
        "half_life",
        "hybrid",
    ]
    selected_chunks: list[pd.DataFrame] = []
    for method in baseline_methods:
        chunk = baselines.select_pairs_by_etf(feat_train, method, top_n_per_etf=5)
        if not chunk.empty:
            selected_chunks.append(chunk)
    baseline_selected = (
        pd.concat(selected_chunks, ignore_index=True)
        if selected_chunks
        else pd.DataFrame()
    )
    baselines.BASELINE_SELECTED_PAIRS_PATH.parent.mkdir(parents=True, exist_ok=True)
    baseline_selected.to_csv(baselines.BASELINE_SELECTED_PAIRS_PATH, index=False)
    print(
        f"Baseline selection: {len(baseline_selected)} rows → "
        f"{baselines.BASELINE_SELECTED_PAIRS_PATH}"
    )
    if not baseline_selected.empty:
        print("Counts by method:")
        print(baseline_selected["method"].value_counts().sort_index().to_string())
    print()

    # --- Feature 8: validation backtest for all baseline-selected pairs ---
    val_start = "2021-01-01"
    val_end = VALIDATION_END_DATE
    if baseline_selected.empty:
        val_results = pd.DataFrame()
        print("Validation backtest: skipped (no baseline-selected pairs).")
    else:
        print(
            f"Validation backtest: {len(baseline_selected)} pairs, "
            f"{val_start} → {val_end}"
        )
        val_results = evaluation.backtest_selected_pairs(
            prices,
            baseline_selected,
            start_date=val_start,
            end_date=val_end,
        )

    evaluation.BASELINE_VALIDATION_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    val_results.to_csv(evaluation.BASELINE_VALIDATION_RESULTS_PATH, index=False)
    print(f"Pair-level results shape: {val_results.shape}")
    print(f"Saved → {evaluation.BASELINE_VALIDATION_RESULTS_PATH.resolve()}")
    print()

    if not val_results.empty:
        by_method = evaluation.summarize_performance(val_results, ["method"])
        by_etf_method = evaluation.summarize_performance(
            val_results, ["etf", "method"]
        )
        by_method.to_csv(
            evaluation.BASELINE_VALIDATION_SUMMARY_BY_METHOD_PATH, index=False
        )
        by_etf_method.to_csv(
            evaluation.BASELINE_VALIDATION_SUMMARY_BY_ETF_METHOD_PATH, index=False
        )
        print("Validation summary by method (avg_sharpe):")
        print(by_method[["method", "n_pairs", "avg_sharpe"]].to_string(index=False))
        print(f"Saved validation summaries → {evaluation.BASELINE_VALIDATION_SUMMARY_BY_METHOD_PATH.parent}")
        err_n = (val_results["error"].astype(str).str.len() > 0).sum()
        print(f"Validation backtest errors: {int(err_n)}")
    print()

    # --- Feature 9: ML pair selector (train features + validation labels) ---
    print("ML pair selector (train features → validation Sharpe labels)")
    print("-" * 60)
    if (
        not PAIR_FEATURES_TRAIN_PATH.exists()
        or not evaluation.BASELINE_VALIDATION_RESULTS_PATH.exists()
    ):
        print("Skipped: missing pair_features_train.csv or baseline_validation_results.csv")
    else:
        features_ml = pd.read_csv(PAIR_FEATURES_TRAIN_PATH)
        validation_ml = pd.read_csv(evaluation.BASELINE_VALIDATION_RESULTS_PATH)
        labels_df = models.create_training_labels(validation_ml)
        print("Label distribution (aggregated by pair_id):")
        if labels_df.empty:
            print("  (no labels)")
        else:
            print(labels_df["label"].value_counts().sort_index().to_string())
        print()

        X, y, _meta, feature_cols = models.prepare_ml_dataset(features_ml, labels_df)
        print(f"ML dataset: X shape {X.shape}, positives in y: {int(y.sum())}/{len(y)}")
        ml_model, ml_metrics, test_pred = models.train_pair_selector(
            X, y, model_type="random_forest"
        )
        if ml_model is not None:
            ml_metrics_run = ml_metrics
            models.save_model(ml_model, models.MODEL_PATH)
            models.ML_TEST_PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
            test_pred.to_csv(models.ML_TEST_PREDICTIONS_PATH, index=False)
            scored = models.score_pairs(features_ml, ml_model, feature_cols)
            scored.to_csv(models.ML_SCORED_PAIRS_PATH, index=False)
            print(f"Saved model → {models.MODEL_PATH.resolve()}")
            print(f"Saved test predictions → {models.ML_TEST_PREDICTIONS_PATH.resolve()}")
            print(f"Saved scored pairs → {models.ML_SCORED_PAIRS_PATH.resolve()}")
            print()
            print("ML metrics:")
            print(f"  train_size: {ml_metrics.get('train_size')}")
            print(f"  test_size: {ml_metrics.get('test_size')}")
            print(f"  positive_rate (full y): {ml_metrics.get('positive_rate')}")
            print(f"  roc_auc (holdout): {ml_metrics.get('roc_auc')}")
            print("  classification_report (holdout):")
            for line in str(ml_metrics.get("classification_report", "")).splitlines():
                print(f"    {line}")
            print()
            top_ml_preview = scored.nlargest(8, "ml_score", keep="all")
            disp = [c for c in ["pair_id", "etf", "ticker_1", "ticker_2", "ml_score"] if c in top_ml_preview.columns]
            print("Top pairs by ml_score (preview):")
            print(top_ml_preview[disp].to_string(index=False))
        else:
            print("ML training skipped:", ml_metrics.get("classification_report", ""))
    print()

    # --- Feature 10: OOS — baseline + ML selections (no retraining) ---
    print("Out-of-sample backtest (baseline + ML)")
    print("-" * 60)
    if not baselines.BASELINE_SELECTED_PAIRS_PATH.exists():
        print("Skipped: baseline_selected_pairs.csv not found.")
    elif not models.ML_SCORED_PAIRS_PATH.exists():
        print("Skipped: ml_scored_pairs.csv not found.")
    else:
        baseline_oos = pd.read_csv(baselines.BASELINE_SELECTED_PAIRS_PATH)
        scored_oos = pd.read_csv(models.ML_SCORED_PAIRS_PATH)
        ml_selected = evaluation.select_top_ml_pairs(
            scored_oos, top_n_per_etf=5, role_filter=None
        )
        evaluation.ML_SELECTED_PAIRS_PATH.parent.mkdir(parents=True, exist_ok=True)
        ml_selected.to_csv(evaluation.ML_SELECTED_PAIRS_PATH, index=False)
        print(f"ML-selected pairs: {len(ml_selected)} → {evaluation.ML_SELECTED_PAIRS_PATH}")
        combined_oos = pd.concat([baseline_oos, ml_selected], ignore_index=True)
        oos_start = "2024-01-01"
        oos_end = END_DATE
        print(
            f"OOS backtest window: {oos_start} → {oos_end} "
            f"({len(combined_oos)} rows: baseline + ML)"
        )
        oos_results = evaluation.backtest_selected_pairs(
            prices,
            combined_oos,
            start_date=oos_start,
            end_date=oos_end,
        )
        evaluation.OOS_RESULTS_ALL_METHODS_PATH.parent.mkdir(parents=True, exist_ok=True)
        oos_results.to_csv(evaluation.OOS_RESULTS_ALL_METHODS_PATH, index=False)
        print(f"OOS result shape: {oos_results.shape} → {evaluation.OOS_RESULTS_ALL_METHODS_PATH}")
        oos_by_method = evaluation.summarize_performance(oos_results, ["method"])
        oos_by_etf_m = evaluation.summarize_performance(
            oos_results, ["etf", "method"]
        )
        oos_by_method.to_csv(
            evaluation.OOS_SUMMARY_BY_METHOD_PATH, index=False
        )
        oos_by_etf_m.to_csv(
            evaluation.OOS_SUMMARY_BY_ETF_METHOD_PATH, index=False
        )
        print("OOS summary by method (sorted by avg_sharpe):")
        if oos_by_method.empty:
            print("  (empty)")
        else:
            print(
                oos_by_method[
                    ["method", "n_pairs", "avg_sharpe", "avg_total_return"]
                ].to_string(index=False)
            )
        top15_oos = evaluation.find_best_pairs(
            oos_results, top_n=15, sort_by="sharpe"
        )
        show = [c for c in ["method", "pair_id", "etf", "sharpe", "total_return"] if c in top15_oos.columns]
        print()
        print("Top 15 OOS pairs by Sharpe:")
        print(top15_oos[show].to_string(index=False) if show else "  (none)")
        # ML vs best baseline (by avg_sharpe in OOS summary)
        if not oos_by_method.empty and "ml" in oos_by_method["method"].values:
            ml_avg = float(
                oos_by_method.loc[
                    oos_by_method["method"] == "ml", "avg_sharpe"
                ].iloc[0]
            )
            baselines_only = oos_by_method[
                oos_by_method["method"] != "ml"
            ]
            best_base = (
                float(baselines_only["avg_sharpe"].max())
                if not baselines_only.empty
                else float("nan")
            )
            best_name = None
            if not baselines_only.empty and np.isfinite(best_base):
                best_name = baselines_only.loc[
                    baselines_only["avg_sharpe"].idxmax(), "method"
                ]
            print()
            print("OOS comparison (avg_sharpe):")
            print(f"  ML method: {ml_avg:.4f}")
            print(
                f"  Best baseline method: {best_name!r} at {best_base:.4f}"
                if best_name is not None
                else f"  Best baseline: {best_base}"
            )
            beat = np.isfinite(ml_avg) and np.isfinite(best_base) and ml_avg > best_base
            print(f"  ML beat best baseline by avg Sharpe: {beat}")
        else:
            print()
            print("OOS comparison: insufficient data for ML vs baseline line.")
        print(f"Saved OOS tables → {evaluation.OOS_RESULTS_ALL_METHODS_PATH.parent}")
    print()

    # --- Feature 11: figures, publication tables, Markdown report ---
    print("Report assets (figures, tables, results_summary.md)")
    print("-" * 60)
    if oos_results.empty and evaluation.OOS_RESULTS_ALL_METHODS_PATH.exists():
        oos_results = pd.read_csv(evaluation.OOS_RESULTS_ALL_METHODS_PATH)
    if oos_by_method.empty and evaluation.OOS_SUMMARY_BY_METHOD_PATH.exists():
        oos_by_method = pd.read_csv(evaluation.OOS_SUMMARY_BY_METHOD_PATH)
    if oos_by_etf_m.empty and evaluation.OOS_SUMMARY_BY_ETF_METHOD_PATH.exists():
        oos_by_etf_m = pd.read_csv(evaluation.OOS_SUMMARY_BY_ETF_METHOD_PATH)

    val_for_report = pd.DataFrame()
    if evaluation.BASELINE_VALIDATION_SUMMARY_BY_METHOD_PATH.exists():
        val_for_report = pd.read_csv(
            evaluation.BASELINE_VALIDATION_SUMMARY_BY_METHOD_PATH
        )

    if oos_results.empty:
        print("Skipped: no OOS results (run Feature 10 first or provide CSVs).")
    else:
        plots.ensure_output_dirs()
        table_paths = plots.write_publication_tables(
            oos_results, oos_by_method, oos_by_etf_m
        )
        plot_paths = plots.generate_all_plots(
            feat_train,
            oos_results,
            oos_by_method,
            oos_by_etf_m,
        )
        top15_df = (
            pd.read_csv(plots.TOP_15_OOS_PAIRS_PATH)
            if plots.TOP_15_OOS_PAIRS_PATH.exists()
            else pd.DataFrame()
        )
        top15_unique_df = (
            pd.read_csv(plots.TOP_15_UNIQUE_OOS_PAIRS_PATH)
            if plots.TOP_15_UNIQUE_OOS_PAIRS_PATH.exists()
            else pd.DataFrame()
        )
        table_paths["oos_results_all"] = str(
            evaluation.OOS_RESULTS_ALL_METHODS_PATH.resolve()
        )
        if evaluation.ML_SELECTED_PAIRS_PATH.exists():
            table_paths["ml_selected"] = str(
                evaluation.ML_SELECTED_PAIRS_PATH.resolve()
            )
        report_p = plots.generate_results_markdown(
            n_etfs=len(summary),
            n_tickers=len(tickers),
            n_pairs=len(pairs_df),
            train_etfs="XLK, XLF, XLE",
            test_etfs="XLV, XLY, XLI",
            val_summary_by_method=(
                val_for_report if not val_for_report.empty else None
            ),
            oos_summary_by_method=oos_by_method,
            top_15_oos=top15_df if not top15_df.empty else None,
            top_15_unique_oos=top15_unique_df if not top15_unique_df.empty else None,
            plot_paths=plot_paths,
            table_paths=table_paths,
            ml_metrics=ml_metrics_run,
        )
        print("Figures saved:")
        for k, p in sorted(plot_paths.items()):
            print(f"  [{k}] {p}")
        print("Tables saved:")
        for k, p in sorted(table_paths.items()):
            print(f"  [{k}] {p}")
        if plots.TOP_15_UNIQUE_OOS_PAIRS_PATH.exists():
            print(
                "  top_15_unique_oos_pairs_by_sharpe.csv → "
                f"{plots.TOP_15_UNIQUE_OOS_PAIRS_PATH.resolve()}"
            )
        if "top_unique_oos_pairs_by_sharpe" in plot_paths:
            print(
                "  top_unique_oos_pairs_by_sharpe.png → "
                f"{plot_paths['top_unique_oos_pairs_by_sharpe']}"
            )
        print(f"Markdown: {report_p.resolve()}")
        if not oos_by_method.empty and "ml" in oos_by_method["method"].values:
            ml_s = float(
                oos_by_method.loc[
                    oos_by_method["method"] == "ml", "avg_sharpe"
                ].iloc[0]
            )
            bl = oos_by_method[oos_by_method["method"] != "ml"]
            bb = float(bl["avg_sharpe"].max()) if not bl.empty else float("nan")
            print(
                f"Key OOS finding: ML avg Sharpe={ml_s:.4f} vs best baseline avg={bb:.4f}."
            )
    print()

    # --- Single example backtest (full history) ---
    example_row = pairs_df.iloc[0]
    ex_t1 = str(example_row["ticker_1"])
    ex_t2 = str(example_row["ticker_2"])
    ex_id = str(example_row.get("pair_id", f"{ex_t1}-{ex_t2}"))
    bt = backtest_pair(prices, ex_t1, ex_t2)
    m = bt["metrics"]
    eq = bt["equity_curve"]
    tr = bt["trades"]
    out_eq = Path("results/tables/example_equity_curve.csv")
    out_tr = Path("results/tables/example_trades.csv")
    out_eq.parent.mkdir(parents=True, exist_ok=True)
    if not eq.empty:
        eq.to_csv(out_eq, index_label="Date")
    if not tr.empty:
        tr.to_csv(out_tr, index=False)
    print(
        f"Example backtest {ex_id} ({ex_t1}/{ex_t2}): "
        f"Sharpe={m.get('sharpe')}, total_return={m.get('total_return')}, "
        f"n_trades={m.get('n_trades')} → {out_eq}, {out_tr}"
    )


if __name__ == "__main__":
    main()
