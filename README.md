# Can Machine Learning Improve Pair Selection for Spread-Based Trading Across ETF Universes?

## Research question

Do machine-learning-driven pair-selection rules outperform traditional statistical pair discovery (for example correlation, distance, or cointegration-based screening) when applied to ETF constituent stocks in a reproducible spread-trading framework?

## Methodology overview

1. **Universe**: define one or more ETF baskets and map to tradable equities (constituents as of formation dates).
2. **Data**: daily adjusted prices from Yahoo Finance (`yfinance`) over `START_DATE`–`END_DATE`, with splits/dividends handled via adjusted closes.
3. **Pair discovery**: baseline methods (`src/baselines.py`, `src/pairs.py`) vs ML-ranked candidates (`src/models.py`) using rolling windows aligned to `TRAIN_END_DATE` and `VALIDATION_END_DATE`.
4. **Features**: spreads, z-scores, half-life proxies, liquidity, and other inputs in `src/features.py`.
5. **Backtest**: spread rules with configurable entry/exit/stop z-scores and transaction costs (`src/backtest.py`, `src/config.py`).
6. **Evaluation**: comparative metrics and robustness checks in `src/evaluation.py`; figures in `src/plots.py` and `results/figures`.

## Folder structure

| Path | Purpose |
|------|---------|
| `data/raw/` | Downloaded vendor-style inputs |
| `data/processed/` | Cleaned panels, parquet/csv caches |
| `notebooks/` | Exploratory analysis and drafts |
| `src/` | Reusable library code (universe, loaders, pairs, ML, backtest, evaluation, plots) |
| `app/` | Streamlit and Flask apps for summarized results |
| `results/figures/` | Exported charts |
| `results/tables/` | Exported metrics CSVs / LaTeX |
| `report/` | Final write-up figures and text drafts |
| `main.py` | CLI entrypoint for the batch pipeline |

## Install dependencies

From the project root:

```bash
pip install -r requirements.txt
```

Use a virtual environment (`python -m venv .venv` then activate) recommended for reproducibility.

## Run the pipeline

```bash
python main.py
```

Future stages will extend `main.py` to fetch data, build pairs, backtest, and write `results/`.

## Interactive Flask dashboard

From the project root (after `python main.py` has produced `data/processed/adj_close_prices.csv` and CSVs under `results/tables/`):

```bash
python -m flask --app app.flask_app run --debug --port 5001
```

Then open **http://127.0.0.1:5001**.

### Deploy on Render (production-style)

Commit `Procfile`, `runtime.txt`, and ensure `requirements.txt` includes **`gunicorn`**.

Create a Render **Web Service** from this repo and set:

- **Build Command**: `pip install -r requirements.txt`
- **Start Command**: `gunicorn --bind 0.0.0.0:${PORT:-5000} app.flask_app:app`  
  (or rely on Render’s auto-detection of the `Procfile`.)

Ensure `results/tables/` and `data/processed/adj_close_prices.csv` are present in the deployment (typically committed after running `python main.py`). Otherwise the dashboard will warn that results are missing until you add them.

**Note**: Render assigns the listening port via the **`PORT`** environment variable. Do not hard-code `5001` in production—`gunicorn` binds using `${PORT}`.

**Routes**

| Path | Description |
|------|-------------|
| `/` | Dashboard (hero, metrics, CTAs) |
| `/methods` | OOS method comparison table |
| `/pairs` | Top 15 OOS pairs (method rows + unique) |
| `/etfs` | ETF × method breakdown (`?etf=XLK` filter) |
| `/ml` | ML-selected pairs and scores |
| `/pair-explorer` | **Pair Explorer** — dropdown of pairs; recomputes **Plotly** charts and metrics from saved prices + `src.backtest` (same z-score rules as the project). Alias: `/explorer` |
| `/live` | **Live Monitor** — computes current research signals from recent Yahoo Finance prices (paper-trading only; no order execution) |
| `/results` | Raw OOS rows (top 100 by Sharpe) |

Static report pages read **only** `results/tables/*.csv`. **Pair Explorer** additionally loads **`data/processed/adj_close_prices.csv`** and runs **`backtest_pair`** / **`compute_spread_and_zscore`** in the Flask process to render normalized prices, z-score with thresholds and trade-entry markers, equity curve, and a trades table. It does **not** use live broker data or place trades.

### Live Monitor (research-only signal view)

Run the Flask app:

```bash
python -m flask --app app.flask_app run --debug
```

Open:

**http://127.0.0.1:5000/live**

The Live Monitor computes current pair signals from recent public prices (`yfinance`) using the same spread/z-score logic style. It **does not place trades**, connect to brokers, or execute live orders.

## Run the Streamlit app

From the project root:

```bash
streamlit run app/streamlit_app.py
```

The browser opens locally; figures and tables produced by the pipeline can be surfaced here once implemented.
