# Results Summary: ML Pair Selection for ETF-Based Pair Trading

## 1. Project Question

Can machine learning improve the identification of tradable mean-reverting equity pairs relative to standard statistical pair selection methods?

## 2. Strategy Overview

- **Universes:** trades are restricted to stocks within the same sector ETF basket, so pairs are formed *within* each ETF.
- **Pairs:** all unique two-ticker combinations are generated per ETF.
- **Training period:** pair-level features (correlation, spread shape, cointegration, etc.) are estimated on adjusted daily prices from the training window.
- **Validation labels:** baseline-selected pairs are backtested in a holdout period; labels for ML are derived from validation Sharpe (top quantile = positive class).
- **Out-of-sample (OOS) test:** baseline and ML-ranked pairs are evaluated on a later period that was not used for training or validation labels.
- **Trading rule:** a z-score mean-reversion strategy on the spread with hedge ratio from OLS, transaction costs on position changes, and one-day implementation lag.

## 3. Data and Universe

- **ETFs in study:** 6
- **Train ETFs:** XLK, XLF, XLE
- **Test ETFs:** XLV, XLY, XLI
- **Total distinct tickers (across ETFs):** 120
- **Total generated pair rows:** 1103
- **Data note:** HES and MRO were excluded from the energy universe because reliable adjusted-close history was unavailable or the symbols were delisted for much of the sample, so they do not appear in the downloaded panel.

## 4. Feature Engineering

- **Return correlation:** correlation of daily returns between the two names.
- **Price correlation:** correlation of price levels (common factor comovement).
- **Normalized distance:** spread variability scaled for comparability across pairs.
- **Hedge beta:** OLS slope of one price on the other (static hedge ratio).
- **Spread volatility:** rolling / sample volatility of the residual spread.
- **ADF p-value:** unit-root test on the spread level (mean-reversion evidence).
- **Cointegration p-value:** Engle–Granger style evidence that the log-prices share a common trend.
- **Half-life:** rough mean-reversion speed of the spread (capped at 252 in the ML prep).
- **Mean crossings:** how often the spread crosses its mean (trading activity proxy).
- **Max absolute z-score:** extremity of spread in standard units in the training window.

## 5. Baseline Methods

- **Correlation:** rank pairs by high return correlation within each ETF.
- **Distance:** favor pairs with low normalized spread distance.
- **Cointegration:** favor low cointegration test p-values (stronger statistical link).
- **Half-life:** favor shorter half-lives within (0, 252] for faster mean reversion.
- **Hybrid:** equal-weighted combination of percentile ranks for correlation, distance, coint p-value, and half-life.

## 6. Machine Learning Method

- **Model:** Random Forest classifier (`RandomForestClassifier`).
- **Labels:** binary label = 1 if the pair’s **mean validation Sharpe** (across baseline selection rows) is at or above the 70th percentile; 0 otherwise.
- **Inputs:** training-window pair features only (no OOS data).
- **Use case:** `predict_proba` provides a **ranking score** (`ml_score`) over pairs, not a standalone economic forecast.
- **No OOS leakage:** the model is **not** retrained on out-of-sample P&L or OOS labels.
- **Holdout note:** validation-era classifier ROC-AUC (train/test split during model fitting) was approximately **0.6528** — modest discrimination, but still useful as a rank signal.

## 7. Validation Findings

Across baseline selection methods in the validation window, **distance** had the highest **average Sharpe** among the summarized methods. The Random Forest showed **modest** classification metrics on a time-split holdout, but the resulting **ml_score** still produced a meaningful **ranking** of pairs for out-of-sample selection.

## 8. Out-of-Sample Results

| method | n_pairs | avg_sharpe | avg_total_return | avg_max_drawdown | avg_hit_rate |
| --- | --- | --- | --- | --- | --- |
| ml | 30 | 0.6809 | 0.0895 | -0.0906 | 0.6473 |
| half_life | 30 | 0.4931 | 0.0798 | -0.1332 | 0.6421 |
| distance | 30 | 0.4797 | 0.0559 | -0.1484 | 0.5889 |
| correlation | 30 | 0.4001 | 0.0446 | -0.1197 | 0.5712 |
| hybrid | 30 | 0.2085 | 0.0443 | -0.1480 | 0.6059 |
| cointegration | 30 | 0.1219 | 0.0237 | -0.1688 | 0.5357 |

**Summary (from the table above):**

- **Highest average Sharpe (all methods):** **ml**
- **ML average Sharpe:** 0.6809
- **Best baseline average Sharpe:** **half_life** at 0.4931
- **Did ML beat the best baseline on average Sharpe?** **Yes**

## 9. Top Out-of-Sample Pairs

### 9.1 Top method-selected rows (by Sharpe)

These are the top 15 **rows** in the OOS results table when sorted by Sharpe, so the same economic pair can appear more than once if it was selected under multiple methods.

| method | pair_id | etf | sector | ticker_1 | ticker_2 | sharpe | total_return | annualized_return | max_drawdown | hit_rate | n_trades |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| distance | XLY:HD-MCD | XLY | Consumer Discretionary | HD | MCD | 2.0507 | 0.1672 | 0.1335 | -0.0319 | 1.0000 | 3 |
| ml | XLV:CVS-MDT | XLV | Healthcare | CVS | MDT | 2.0297 | 0.1948 | 0.1551 | -0.0409 | 1.0000 | 3 |
| ml | XLI:ITW-PH | XLI | Industrials | ITW | PH | 1.8790 | 0.2834 | 0.2240 | -0.0434 | 0.5000 | 8 |
| correlation | XLI:ITW-PH | XLI | Industrials | ITW | PH | 1.8790 | 0.2834 | 0.2240 | -0.0434 | 0.5000 | 8 |
| distance | XLY:HLT-TJX | XLY | Consumer Discretionary | HLT | TJX | 1.8776 | 0.1488 | 0.1190 | -0.0498 | 0.5714 | 7 |
| half_life | XLY:AMZN-LOW | XLY | Consumer Discretionary | AMZN | LOW | 1.7962 | 0.3045 | 0.2404 | -0.0578 | 0.8000 | 5 |
| cointegration | XLY:AMZN-LOW | XLY | Consumer Discretionary | AMZN | LOW | 1.7962 | 0.3045 | 0.2404 | -0.0578 | 0.8000 | 5 |
| hybrid | XLE:PSX-VLO | XLE | Energy | PSX | VLO | 1.7899 | 0.1767 | 0.1409 | -0.0228 | 0.7143 | 7 |
| half_life | XLE:PSX-VLO | XLE | Energy | PSX | VLO | 1.7899 | 0.1767 | 0.1409 | -0.0228 | 0.7143 | 7 |
| correlation | XLE:PSX-VLO | XLE | Energy | PSX | VLO | 1.7899 | 0.1767 | 0.1409 | -0.0228 | 0.7143 | 7 |
| ml | XLI:HON-PH | XLI | Industrials | HON | PH | 1.7133 | 0.3413 | 0.2686 | -0.0884 | 1.0000 | 3 |
| correlation | XLV:CI-UNH | XLV | Healthcare | CI | UNH | 1.6789 | 0.3177 | 0.2505 | -0.0657 | 1.0000 | 2 |
| hybrid | XLK:CRM-INTU | XLK | Technology | CRM | INTU | 1.5458 | 0.1440 | 0.1152 | -0.0332 | 1.0000 | 1 |
| distance | XLK:CRM-INTU | XLK | Technology | CRM | INTU | 1.5458 | 0.1440 | 0.1152 | -0.0332 | 1.0000 | 1 |
| distance | XLI:EMR-RTX | XLI | Industrials | EMR | RTX | 1.5066 | 0.2430 | 0.1927 | -0.0505 | 1.0000 | 3 |

Some pairs appear under multiple selection methods, so the unique-pair table removes duplicate pair_ids and keeps the best-performing row.

### 9.2 Top unique pairs (deduplicated by pair_id)

| method | pair_id | etf | sector | ticker_1 | ticker_2 | sharpe | total_return | annualized_return | max_drawdown | hit_rate | n_trades |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| distance | XLY:HD-MCD | XLY | Consumer Discretionary | HD | MCD | 2.0507 | 0.1672 | 0.1335 | -0.0319 | 1.0000 | 3 |
| ml | XLV:CVS-MDT | XLV | Healthcare | CVS | MDT | 2.0297 | 0.1948 | 0.1551 | -0.0409 | 1.0000 | 3 |
| ml | XLI:ITW-PH | XLI | Industrials | ITW | PH | 1.8790 | 0.2834 | 0.2240 | -0.0434 | 0.5000 | 8 |
| distance | XLY:HLT-TJX | XLY | Consumer Discretionary | HLT | TJX | 1.8776 | 0.1488 | 0.1190 | -0.0498 | 0.5714 | 7 |
| half_life | XLY:AMZN-LOW | XLY | Consumer Discretionary | AMZN | LOW | 1.7962 | 0.3045 | 0.2404 | -0.0578 | 0.8000 | 5 |
| hybrid | XLE:PSX-VLO | XLE | Energy | PSX | VLO | 1.7899 | 0.1767 | 0.1409 | -0.0228 | 0.7143 | 7 |
| ml | XLI:HON-PH | XLI | Industrials | HON | PH | 1.7133 | 0.3413 | 0.2686 | -0.0884 | 1.0000 | 3 |
| correlation | XLV:CI-UNH | XLV | Healthcare | CI | UNH | 1.6789 | 0.3177 | 0.2505 | -0.0657 | 1.0000 | 2 |
| hybrid | XLK:CRM-INTU | XLK | Technology | CRM | INTU | 1.5458 | 0.1440 | 0.1152 | -0.0332 | 1.0000 | 1 |
| distance | XLI:EMR-RTX | XLI | Industrials | EMR | RTX | 1.5066 | 0.2430 | 0.1927 | -0.0505 | 1.0000 | 3 |
| cointegration | XLY:LOW-NKE | XLY | Consumer Discretionary | LOW | NKE | 1.5017 | 0.3427 | 0.2697 | -0.0863 | 1.0000 | 2 |
| correlation | XLF:BAC-C | XLF | Financials | BAC | C | 1.4953 | 0.1563 | 0.1248 | -0.1089 | 0.8000 | 5 |
| half_life | XLK:AAPL-AMD | XLK | Technology | AAPL | AMD | 1.4631 | 0.1092 | 0.0876 | -0.0056 | 1.0000 | 1 |
| half_life | XLF:AXP-CME | XLF | Financials | AXP | CME | 1.4529 | 0.2604 | 0.2063 | -0.0678 | 0.8000 | 5 |
| cointegration | XLV:ISRG-UNH | XLV | Healthcare | ISRG | UNH | 1.4259 | 0.3531 | 0.2777 | -0.0780 | 1.0000 | 2 |

## 10. Interpretation

In this run, the ML-ranked pairs achieved a **higher average out-of-sample Sharpe** (0.6809) than the best baseline method by the same average-Sharpe metric (0.4931 for **half_life**). That supports the idea that **feature-based ranking** can add information beyond one-dimensional statistical screens. **Simple baselines often stay competitive** on individual names and sectors: no method dominates everywhere. The **selection step** (which pairs to trade) can matter as much as incremental complexity in the rule set when the trading engine is already a standard z-score mean-reversion template. **ETF-gated universes** keep comparisons within a sector theme and limit arbitrary cross-industry spread trades, though they do not remove macro or factor risk. **Caveats:** a finite pair list, a single train/validation/OOS design, and simplified costs mean results are **research evidence**, not a production guarantee.

## 11. Limitations

- **Daily data only** — no intraday microstructure or realistic partial fills.
- **Simplified transaction costs** (bps on notional turnover) versus full bid/ask and shorting constraints.
- **Hedge ratio** estimated on a **full-sample** regression in the current backtest; a **rolling beta** would better match live risk management.
- **Survivorship and selection bias** in hand-curated ETF constituent lists.
- **Noisy labels** — Sharpe in a short validation window is an unstable target.
- **Small labeled set** for supervised learning (only pairs that appeared in baseline validation runs get labels in the current design).

## 12. Suggested Next Steps

- Backtest **all** generated pairs for validation labels to increase label coverage.
- **Rolling hedge beta** and out-of-sample refit schedules.
- **Walk-forward** training and hyperparameter selection.
- **Richer cost model** (spread, borrow, market impact).
- **Role-filtered** generalization (train-on-train-ETFs, test-on-holdout-ETFs only).
- **Regime** analysis (VIX buckets, rates, sector leadership).

## 13. Files Generated

- **Method comparison (OOS):** `/Users/irfamily/Documents/ComputerScience/HW/Grad/SystematicInvesting/PairSelection/results/tables/final_method_comparison.csv`
- **ETF × method comparison (OOS):** `/Users/irfamily/Documents/ComputerScience/HW/Grad/SystematicInvesting/PairSelection/results/tables/final_etf_method_comparison.csv`
- **Top 15 OOS pairs by Sharpe (method rows):** `/Users/irfamily/Documents/ComputerScience/HW/Grad/SystematicInvesting/PairSelection/results/tables/top_15_oos_pairs_by_sharpe.csv`
- **Top 15 unique OOS pairs by Sharpe:** `/Users/irfamily/Documents/ComputerScience/HW/Grad/SystematicInvesting/PairSelection/results/tables/top_15_unique_oos_pairs_by_sharpe.csv`
- **All OOS pair-level results:** `/Users/irfamily/Documents/ComputerScience/HW/Grad/SystematicInvesting/PairSelection/results/tables/oos_results_all_methods.csv`
- **ML selected pairs list:** `/Users/irfamily/Documents/ComputerScience/HW/Grad/SystematicInvesting/PairSelection/results/tables/ml_selected_pairs.csv`
- **Figures (PNG):**
  - `/Users/irfamily/Documents/ComputerScience/HW/Grad/SystematicInvesting/PairSelection/results/figures/feature_coint_pvalue_distribution.png`
  - `/Users/irfamily/Documents/ComputerScience/HW/Grad/SystematicInvesting/PairSelection/results/figures/feature_half_life_distribution.png`
  - `/Users/irfamily/Documents/ComputerScience/HW/Grad/SystematicInvesting/PairSelection/results/figures/feature_normalized_distance_distribution.png`
  - `/Users/irfamily/Documents/ComputerScience/HW/Grad/SystematicInvesting/PairSelection/results/figures/feature_return_corr_distribution.png`
  - `/Users/irfamily/Documents/ComputerScience/HW/Grad/SystematicInvesting/PairSelection/results/figures/oos_avg_sharpe_by_method.png`
  - `/Users/irfamily/Documents/ComputerScience/HW/Grad/SystematicInvesting/PairSelection/results/figures/oos_avg_total_return_by_method.png`
  - `/Users/irfamily/Documents/ComputerScience/HW/Grad/SystematicInvesting/PairSelection/results/figures/oos_sharpe_by_etf_method.png`
  - `/Users/irfamily/Documents/ComputerScience/HW/Grad/SystematicInvesting/PairSelection/results/figures/top_oos_pairs_by_sharpe.png`
  - `/Users/irfamily/Documents/ComputerScience/HW/Grad/SystematicInvesting/PairSelection/results/figures/top_unique_oos_pairs_by_sharpe.png`
