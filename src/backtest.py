"""Z-score mean-reversion backtest for a single stock pair.

Assumptions (simplified institutional-style toy model):
- Signals use close prices; ``target.shift(1)`` is the executed position, so P&L
  for day ``t`` uses the return from ``t-1`` to ``t`` with the position chosen
  from information available at ``t-1`` close (no same-bar lookahead).
- Dollar exposure is scaled by ``1 + abs(hedge_beta)`` so leg weights sum to
  that gross notion in the linear return approximation ``r1 - beta * r2``.
- Transaction costs apply to discrete position changes in {-1, 0, +1} as
  ``(bps/10000) * abs(Delta position)`` on the rebalance day (paid from that
  day's net return).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.config import (
    ENTRY_Z,
    EXIT_Z,
    STOP_Z,
    TRANSACTION_COST_BPS,
)


def estimate_hedge_beta(y: pd.Series, x: pd.Series) -> float:
    """OLS ``y ~ const + x``; return slope. ``nan`` if the regression fails."""
    df = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()
    if len(df) < 10:
        return float(np.nan)
    try:
        X = sm.add_constant(df["x"].to_numpy(dtype=float))
        yy = df["y"].to_numpy(dtype=float)
        res = sm.OLS(yy, X).fit()
        beta = float(res.params[1])
        return beta if np.isfinite(beta) else float(np.nan)
    except Exception:
        return float(np.nan)


def compute_spread_and_zscore(
    prices: pd.DataFrame,
    ticker_1: str,
    ticker_2: str,
    lookback: int = 252,
) -> pd.DataFrame:
    """Hedge ratio from full sample OLS, spread, and rolling z-score."""
    if ticker_1 not in prices.columns or ticker_2 not in prices.columns:
        return pd.DataFrame()

    p1 = prices[ticker_1].astype(float)
    p2 = prices[ticker_2].astype(float)
    aligned = pd.concat([p1.rename("price_1"), p2.rename("price_2")], axis=1).dropna(
        how="any"
    )
    if len(aligned) < lookback + 5:
        return pd.DataFrame()

    beta = estimate_hedge_beta(aligned["price_1"], aligned["price_2"])
    if not np.isfinite(beta):
        return pd.DataFrame()

    spread = aligned["price_1"] - beta * aligned["price_2"]
    rolling_mean = spread.rolling(lookback, min_periods=lookback).mean()
    rolling_std = spread.rolling(lookback, min_periods=lookback).std()
    rolling_std = rolling_std.replace(0, np.nan)
    zscore = (spread - rolling_mean) / rolling_std

    out = pd.DataFrame(
        {
            "price_1": aligned["price_1"],
            "price_2": aligned["price_2"],
            "spread": spread,
            "zscore": zscore,
            "hedge_beta": beta,
        },
        index=aligned.index,
    )
    return out


def _simulate_target_positions(
    z: pd.Series,
    entry_z: float,
    exit_z: float,
    stop_z: float,
) -> pd.Series:
    """Desired position in {-1, 0, +1} from z-score rules (close-of-day logic)."""
    target = np.zeros(len(z), dtype=np.int8)
    current = 0
    vals = z.to_numpy(dtype=float)
    for i, zi in enumerate(vals):
        if not np.isfinite(zi):
            target[i] = current
            continue
        if current != 0:
            if abs(zi) > stop_z or abs(zi) < exit_z:
                current = 0
        else:
            if zi > entry_z:
                current = -1
            elif zi < -entry_z:
                current = 1
        target[i] = current
    return pd.Series(target, index=z.index, name="target_position")


def calculate_max_drawdown(equity_series: pd.Series) -> float:
    """Max peak-to-trough decline of an equity level series."""
    s = equity_series.dropna()
    if s.empty:
        return float(np.nan)
    peak = s.cummax()
    dd = s / peak - 1.0
    return float(dd.min())


def calculate_performance_metrics(
    equity_curve: pd.DataFrame,
    trades: pd.DataFrame,
) -> dict[str, Any]:
    """Aggregate performance and trade statistics."""
    metrics: dict[str, Any] = {
        "total_return": float(np.nan),
        "annualized_return": float(np.nan),
        "annualized_volatility": float(np.nan),
        "sharpe": float(np.nan),
        "max_drawdown": float(np.nan),
        "hit_rate": float(np.nan),
        "n_trades": 0,
        "avg_trade_return": float(np.nan),
        "avg_holding_days": float(np.nan),
    }

    if equity_curve.empty or "pair_return" not in equity_curve.columns:
        return metrics

    pr = equity_curve["pair_return"].replace([np.inf, -np.inf], np.nan).dropna()
    eq = equity_curve["equity"].replace([np.inf, -np.inf], np.nan).dropna()
    n = len(pr)
    if n == 0:
        return metrics

    metrics["total_return"] = float(eq.iloc[-1] / eq.iloc[0] - 1.0) if len(eq) else float(
        np.nan
    )
    ann_factor = 252.0 / max(n, 1)
    metrics["annualized_return"] = float(
        (1.0 + metrics["total_return"]) ** ann_factor - 1.0
    )
    vol = float(pr.std(ddof=1)) if n > 1 else float(np.nan)
    metrics["annualized_volatility"] = float(vol * np.sqrt(252.0)) if np.isfinite(vol) else float(
        np.nan
    )
    mu = float(pr.mean())
    if np.isfinite(vol) and vol > 0:
        metrics["sharpe"] = float((mu / vol) * np.sqrt(252.0))
    metrics["max_drawdown"] = calculate_max_drawdown(equity_curve["equity"])

    if trades is not None and not trades.empty and "trade_return" in trades.columns:
        metrics["n_trades"] = int(len(trades))
        metrics["avg_trade_return"] = float(trades["trade_return"].mean())
        if "holding_days" in trades.columns:
            metrics["avg_holding_days"] = float(trades["holding_days"].mean())
        wins = (trades["trade_return"] > 0).sum()
        metrics["hit_rate"] = float(wins / len(trades)) if len(trades) else float(np.nan)
    else:
        metrics["n_trades"] = 0

    return metrics


def _extract_trades(
    z: pd.Series,
    executed: pd.Series,
    pair_ret_net: pd.Series,
    exit_z: float,
    stop_z: float,
) -> pd.DataFrame:
    """Build a trade list from executed positions and per-day net returns."""
    rows: list[dict[str, Any]] = []
    idx = z.index
    n = len(executed)
    i = 0
    while i < n:
        while i < n and int(executed.iloc[i]) == 0:
            i += 1
        if i >= n:
            break
        entry_i = i
        direction = int(executed.iloc[entry_i])
        entry_z = float(z.iloc[entry_i - 1]) if entry_i > 0 else float(np.nan)
        i += 1
        while i < n and int(executed.iloc[i]) != 0:
            i += 1
        exit_i = i  # first flat index, or n if still open at last bar
        last_hold = exit_i - 1
        z_last = float(z.iloc[last_hold])
        exit_z_val = z_last
        if exit_i >= n and int(executed.iloc[last_hold]) != 0:
            reason = "sample_end"
        elif abs(z_last) > stop_z:
            reason = "stop"
        else:
            reason = "exit"

        ret_slice = pair_ret_net.iloc[entry_i:exit_i].replace([np.inf, -np.inf], np.nan)
        trade_ret = float((1.0 + ret_slice).prod() - 1.0) if len(ret_slice) else 0.0
        rows.append(
            {
                "entry_date": idx[entry_i],
                "exit_date": idx[last_hold],
                "direction": direction,
                "entry_z": entry_z,
                "exit_z": exit_z_val,
                "holding_days": int(exit_i - entry_i),
                "trade_return": trade_ret,
                "exit_reason": reason,
            }
        )
    return pd.DataFrame(rows)


def backtest_pair(
    prices: pd.DataFrame,
    ticker_1: str,
    ticker_2: str,
    entry_z: float = ENTRY_Z,
    exit_z: float = EXIT_Z,
    stop_z: float = STOP_Z,
    transaction_cost_bps: float = TRANSACTION_COST_BPS,
    lookback: int = 252,
) -> dict[str, Any]:
    """Z-score mean reversion with one-day implementation lag on signals."""
    empty_equity = pd.DataFrame(
        columns=["pair_return", "equity", "position", "zscore", "spread"]
    )
    empty_trades = pd.DataFrame(
        columns=[
            "entry_date",
            "exit_date",
            "direction",
            "entry_z",
            "exit_z",
            "holding_days",
            "trade_return",
            "exit_reason",
        ]
    )
    nan_metrics = calculate_performance_metrics(empty_equity, empty_trades)

    panel = compute_spread_and_zscore(prices, ticker_1, ticker_2, lookback=lookback)
    if panel.empty:
        return {"equity_curve": empty_equity, "trades": empty_trades, "metrics": nan_metrics}

    panel = panel[np.isfinite(panel["zscore"])].copy()
    if len(panel) < lookback + 5:
        return {"equity_curve": empty_equity, "trades": empty_trades, "metrics": nan_metrics}

    beta = float(panel["hedge_beta"].iloc[0])
    gross = 1.0 + abs(beta)
    if gross <= 0 or not np.isfinite(gross):
        return {"equity_curve": empty_equity, "trades": empty_trades, "metrics": nan_metrics}

    z = panel["zscore"]
    target = _simulate_target_positions(z, entry_z, exit_z, stop_z)
    # Execute at next close: position for interval (t-1, t) is target decided at t-1.
    executed = target.shift(1).fillna(0).astype(int)

    r1 = panel["price_1"].pct_change()
    r2 = panel["price_2"].pct_change()
    spread_r = (r1 - beta * r2) / gross
    pair_ret_gross = executed * spread_r

    prev_exec = executed.shift(1).fillna(0).astype(int)
    turnover = (executed - prev_exec).abs()
    cost = (transaction_cost_bps / 10000.0) * turnover
    pair_ret_net = (pair_ret_gross - cost).replace([np.inf, -np.inf], np.nan)

    equity = (1.0 + pair_ret_net.fillna(0.0)).cumprod()
    equity_curve = pd.DataFrame(
        {
            "pair_return": pair_ret_net,
            "equity": equity,
            "position": executed,
            "zscore": z,
            "spread": panel["spread"],
        },
        index=panel.index,
    )

    trades = _extract_trades(z, executed, pair_ret_net, exit_z, stop_z)
    metrics = calculate_performance_metrics(equity_curve, trades)

    return {"equity_curve": equity_curve, "trades": trades, "metrics": metrics}
