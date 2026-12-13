"""Vectorized/causal backtesting engine, trade ledger, and dashboard payload serializer."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from gold_taa.config import (
    DASHBOARD_PAYLOAD_PATH,
    DEFAULT_RECIPIENT_EMAIL,
    DEFAULT_TIMEZONE,
    HISTORY_CHART_BARS,
    INITIAL_CAPITAL,
    PILLAR_ORDER,
    RECENT_TRADES_LIMIT,
    SIGNAL_SPECS,
    TRADING_DAYS_PER_YEAR,
    TX_COST_ONE_WAY,
    WARMUP_TRADING_DAYS,
)
from gold_taa.data_loader import MarketDataset
from gold_taa.signals import CompositeOutput, SignalOutput

MONTH_KEYS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")


@dataclass
class BacktestResult:
    """Complete backtest time series, trades, and summary statistics for one strategy."""

    strategy_id: str
    name: str
    daily: pd.DataFrame  # columns: weight, regime, action, r_gross, turnover, cost, r_net, equity, drawdown_pct
    metrics: Dict[str, Any]
    completed_trades: List[Dict[str, Any]]
    open_trade: Optional[Dict[str, Any]]
    monthly_returns: Dict[str, Dict[str, Optional[float]]]


def _clean_float(val: Any, ndigits: Optional[int] = None) -> Optional[float]:
    if val is None:
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fval):
        return None
    return round(fval, ndigits) if ndigits is not None else fval


def _series_to_clean_list(series: pd.Series, ndigits: int = 4) -> List[Optional[float]]:
    out: List[Optional[float]] = []
    for val in series.to_numpy():
        fval = float(val)
        out.append(round(fval, ndigits) if math.isfinite(fval) else None)
    return out


def sanitize_json(obj: Any) -> Any:
    """Recursively ensure all values are JSON-safe native Python types with no NaN/Inf."""
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        fval = float(obj)
        return fval if math.isfinite(fval) else None
    return obj


def compute_monthly_returns(r_net: pd.Series) -> Dict[str, Dict[str, Optional[float]]]:
    """Compute calendar-year monthly compounded returns (%) and YTD return (%)."""
    if r_net.empty:
        return {}

    # Compound daily returns within each (year, month)
    grouped = r_net.groupby([r_net.index.year, r_net.index.month]).apply(
        lambda s: float((1.0 + s).prod() - 1.0)
    )
    years = sorted({int(y) for y, _ in grouped.index})
    table: Dict[str, Dict[str, Optional[float]]] = {}

    for year in years:
        row: Dict[str, Optional[float]] = {}
        ytd_factor = 1.0
        has_any = False
        for m_idx, m_key in enumerate(MONTH_KEYS, start=1):
            if (year, m_idx) in grouped.index:
                m_ret = float(grouped.loc[(year, m_idx)])
                row[m_key] = round(m_ret * 100.0, 2)
                ytd_factor *= 1.0 + m_ret
                has_any = True
            else:
                row[m_key] = None
        row["ytd"] = round((ytd_factor - 1.0) * 100.0, 2) if has_any else None
        table[str(year)] = row

    return table


def _extract_trades(
    dates: pd.DatetimeIndex,
    gld_close: np.ndarray,
    r_gld: np.ndarray,
    weights: np.ndarray,
    regimes: np.ndarray,
    tx_cost: float,
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Extract completed trades and any currently open trade with exact daily-reconciled net returns."""
    completed: List[Dict[str, Any]] = []
    n = len(dates)
    if n == 0:
        return completed, None

    active = False
    entry_idx = 0
    active_sign = 0
    trade_net_eq = 1.0
    trade_gross_eq = 1.0

    for t in range(n):
        reg = int(regimes[t])
        w_curr = float(weights[t])

        if not active:
            if reg != 0:
                active = True
                entry_idx = t
                active_sign = 1 if reg > 0 else -1
                trade_net_eq = 1.0 - tx_cost * abs(w_curr)
                trade_gross_eq = 1.0
        else:
            w_prev = float(weights[t - 1])
            rg = float(r_gld[t]) if math.isfinite(float(r_gld[t])) else 0.0
            if reg == active_sign:
                rebal_cost = tx_cost * abs(w_curr - w_prev)
                trade_net_eq *= 1.0 + w_prev * rg - rebal_cost
                trade_gross_eq *= 1.0 + w_prev * rg
            else:
                # Close current trade on bar t (pays exit leg cost only)
                exit_cost = tx_cost * abs(w_prev)
                trade_net_eq *= 1.0 + w_prev * rg - exit_cost
                trade_gross_eq *= 1.0 + w_prev * rg

                net_ret_pct = (trade_net_eq - 1.0) * 100.0
                gross_ret_pct = (trade_gross_eq - 1.0) * 100.0
                completed.append(
                    {
                        "entry_date": dates[entry_idx].strftime("%Y-%m-%d"),
                        "exit_date": dates[t].strftime("%Y-%m-%d"),
                        "direction": "LONG" if active_sign > 0 else "SHORT",
                        "entry_price": round(float(gld_close[entry_idx]), 2),
                        "exit_price": round(float(gld_close[t]), 2),
                        "holding_days": int(t - entry_idx),
                        "gross_return_pct": round(gross_ret_pct, 2),
                        "net_return_pct": round(net_ret_pct, 2),
                        "outcome": "WIN" if net_ret_pct > 0.0 else "LOSS",
                    }
                )

                if reg != 0:
                    # Direct flip to opposite side on the same close
                    active = True
                    entry_idx = t
                    active_sign = 1 if reg > 0 else -1
                    trade_net_eq = 1.0 - tx_cost * abs(w_curr)
                    trade_gross_eq = 1.0
                else:
                    active = False
                    active_sign = 0

    open_trade: Optional[Dict[str, Any]] = None
    if active:
        last_idx = n - 1
        open_trade = {
            "entry_date": dates[entry_idx].strftime("%Y-%m-%d"),
            "current_date": dates[last_idx].strftime("%Y-%m-%d"),
            "direction": "LONG" if active_sign > 0 else "SHORT",
            "entry_price": round(float(gld_close[entry_idx]), 2),
            "current_price": round(float(gld_close[last_idx]), 2),
            "holding_days": int(last_idx - entry_idx),
            "current_weight": round(float(weights[last_idx]), 2),
            "unrealized_return_pct": round((trade_net_eq - 1.0) * 100.0, 2),
        }

    return completed, open_trade


def run_strategy_backtest(
    strategy_id: str,
    name: str,
    eval_market: pd.DataFrame,
    weights: pd.Series,
    regimes: pd.Series,
    actions: pd.Series,
    stance_labels: pd.Series,
    full_actions: Optional[pd.Series] = None,
    tx_cost: float = TX_COST_ONE_WAY,
    initial_capital: float = INITIAL_CAPITAL,
    is_benchmark: bool = False,
) -> BacktestResult:
    """Run strictly causal daily backtest on the shared evaluation window.

    Daily return convention (zero look-ahead):
      - w_prev[0] = 0.0; w_prev[t] = w[t-1] for t >= 1
      - turnover[t] = abs(w[t] - w_prev[t])
      - cost[t] = tx_cost * turnover[t]  (0 for pure Buy & Hold benchmark)
      - r_gross[t] = w_prev[t] * r_gld[t]
      - r_net[t] = r_gross[t] - cost[t]
    """
    dates = eval_market.index
    n = len(dates)
    if n < 2:
        raise ValueError("Evaluation window must contain at least 2 trading days")

    gld_close = eval_market["gld_close"].to_numpy(dtype="float64")
    r_gld = eval_market["gld_return"].fillna(0.0).to_numpy(dtype="float64")
    w_arr = weights.reindex(dates).to_numpy(dtype="float64")
    reg_arr = regimes.reindex(dates).to_numpy(dtype="int64")
    act_arr = actions.reindex(dates).to_numpy()
    stance_arr = stance_labels.reindex(dates).to_numpy()

    w_prev = np.zeros(n, dtype="float64")
    w_prev[1:] = w_arr[:-1]

    if is_benchmark:
        turnover = np.zeros(n, dtype="float64")
        cost = np.zeros(n, dtype="float64")
        r_gross = np.zeros(n, dtype="float64")
        r_gross[1:] = r_gld[1:]
        r_net = r_gross.copy()
    else:
        turnover = np.abs(w_arr - w_prev)
        cost = tx_cost * turnover
        r_gross = w_prev * r_gld
        r_net = r_gross - cost

    equity = initial_capital * np.cumprod(1.0 + r_net)
    running_peak = np.maximum.accumulate(equity)
    drawdown_pct = (equity / running_peak - 1.0) * 100.0

    daily_df = pd.DataFrame(
        {
            "weight": w_arr,
            "regime": reg_arr,
            "action": act_arr,
            "r_gross": r_gross,
            "turnover": turnover,
            "cost": cost,
            "r_net": r_net,
            "equity": equity,
            "drawdown_pct": drawdown_pct,
        },
        index=dates,
    )

    completed_trades, open_trade = (
        ([], None)
        if is_benchmark
        else _extract_trades(dates, gld_close, r_gld, w_arr, reg_arr, tx_cost)
    )

    # Return statistics computed on return intervals [1:] (and bar 0 entry cost included in equity)
    # Use full r_net for equity/total_return/CAGR and r_net[1:] for daily vol/Sharpe/Sortino
    ret_series = r_net[1:]
    n_return_days = len(ret_series)

    total_return_pct = (equity[-1] / initial_capital - 1.0) * 100.0
    if equity[-1] > 0 and n_return_days > 0:
        cagr_pct = ((equity[-1] / initial_capital) ** (TRADING_DAYS_PER_YEAR / n_return_days) - 1.0) * 100.0
    else:
        cagr_pct = -100.0

    vol_daily = float(np.std(ret_series, ddof=1)) if n_return_days > 1 else 0.0
    ann_vol_pct = vol_daily * math.sqrt(TRADING_DAYS_PER_YEAR) * 100.0
    mean_daily = float(np.mean(ret_series)) if n_return_days > 0 else 0.0
    sharpe_ratio = (mean_daily / vol_daily) * math.sqrt(TRADING_DAYS_PER_YEAR) if vol_daily > 0 else 0.0

    downside_sq = np.minimum(ret_series, 0.0) ** 2
    downside_dev = math.sqrt(float(np.mean(downside_sq))) if n_return_days > 0 else 0.0
    sortino_ratio = (
        (mean_daily * TRADING_DAYS_PER_YEAR) / (downside_dev * math.sqrt(TRADING_DAYS_PER_YEAR))
        if downside_dev > 0
        else 0.0
    )

    max_drawdown_pct = float(np.min(drawdown_pct))
    calmar_ratio = (cagr_pct / abs(max_drawdown_pct)) if max_drawdown_pct < 0 else 0.0

    # Directional accuracy across days holding a non-zero position
    active_days_mask = w_prev[1:] != 0.0
    n_active_days = int(np.sum(active_days_mask))
    if n_active_days > 0:
        dir_hits = np.sum(np.sign(w_prev[1:][active_days_mask]) * r_gld[1:][active_days_mask] > 0.0)
        directional_accuracy_pct = float(dir_hits) / n_active_days * 100.0
    else:
        directional_accuracy_pct = 0.0

    # Trade-level statistics
    total_trades = len(completed_trades)
    wins = [tr["net_return_pct"] for tr in completed_trades if tr["net_return_pct"] > 0.0]
    losses = [tr["net_return_pct"] for tr in completed_trades if tr["net_return_pct"] <= 0.0]
    winning_trades = len(wins)
    losing_trades = len(losses)
    hit_rate_pct = (winning_trades / total_trades * 100.0) if total_trades > 0 else 0.0
    avg_win_pct = float(np.mean(wins)) if wins else 0.0
    avg_loss_pct = float(np.mean(losses)) if losses else 0.0
    avg_holding_days = (
        float(np.mean([tr["holding_days"] for tr in completed_trades])) if total_trades > 0 else 0.0
    )

    gross_profit = float(sum(wins))
    gross_loss = abs(float(sum(losses)))
    if gross_loss > 0:
        profit_factor: Optional[float] = round(gross_profit / gross_loss, 2)
    elif gross_profit > 0:
        profit_factor = None
    else:
        profit_factor = 0.0

    time_in_market_pct = float(np.mean(w_arr != 0.0) * 100.0)

    # Last non-HOLD signal date (check full_actions if provided, else eval actions)
    action_lookup = full_actions if full_actions is not None else actions.reindex(dates)
    non_hold = action_lookup[action_lookup != "HOLD"]
    if not non_hold.empty:
        last_sig_ts = non_hold.index[-1]
        last_signal_date: Optional[str] = last_sig_ts.strftime("%Y-%m-%d")
        last_signal_action: Optional[str] = str(non_hold.iloc[-1])
        # Trading days elapsed since last signal
        if last_sig_ts in dates:
            last_pos = int(dates.get_loc(last_sig_ts))
            days_since_last_signal: Optional[int] = int((n - 1) - last_pos)
        else:
            days_since_last_signal = int((action_lookup.index[-1] - last_sig_ts).days)
    else:
        last_signal_date = None
        last_signal_action = None
        days_since_last_signal = None

    metrics: Dict[str, Any] = {
        "hit_rate_pct": round(hit_rate_pct, 2),
        "directional_accuracy_pct": round(directional_accuracy_pct, 2),
        "total_return_pct": round(total_return_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "ann_vol_pct": round(ann_vol_pct, 2),
        "sharpe_ratio": round(sharpe_ratio, 2),
        "sortino_ratio": round(sortino_ratio, 2),
        "max_drawdown_pct": round(max_drawdown_pct, 2),
        "calmar_ratio": round(calmar_ratio, 2),
        "profit_factor": profit_factor,
        "avg_win_pct": round(avg_win_pct, 2),
        "avg_loss_pct": round(avg_loss_pct, 2),
        "avg_holding_days": round(avg_holding_days, 1),
        "total_completed_trades": int(total_trades),
        "winning_trades": int(winning_trades),
        "losing_trades": int(losing_trades),
        "time_in_market_pct": round(time_in_market_pct, 2),
        "current_state": int(reg_arr[-1]),
        "current_weight": round(float(w_arr[-1]), 2),
        "current_stance_label": str(stance_arr[-1]),
        "current_action": str(act_arr[-1]),
        "last_signal_date": last_signal_date,
        "last_signal_action": last_signal_action,
        "days_since_last_signal": days_since_last_signal,
    }

    monthly_returns = compute_monthly_returns(daily_df["r_net"])
    return BacktestResult(
        strategy_id=strategy_id,
        name=name,
        daily=daily_df,
        metrics=metrics,
        completed_trades=completed_trades,
        open_trade=open_trade,
        monthly_returns=monthly_returns,
    )


def _build_indicator_history(
    eval_market: pd.DataFrame,
    sig_out: SignalOutput,
    bars: int = HISTORY_CHART_BARS,
) -> Dict[str, Any]:
    """Slice last ~5Y of indicator series, secondary overlays, thresholds, and trade markers."""
    eval_idx = eval_market.index
    hist_idx = eval_idx[-bars:] if len(eval_idx) > bars else eval_idx
    sig_slice = sig_out.df.reindex(hist_idx)
    gld_slice = eval_market["gld_close"].reindex(hist_idx)

    secondary_payload: Dict[str, List[Optional[float]]] = {}
    for key, series in sig_out.secondary.items():
        ndigits = 2 if key in ("sma50", "sma200", "sma200_95", "sma20", "upper_2s", "lower_2s", "h55", "l20", "gld_sma50", "dxy", "vix_sma20") else 4
        secondary_payload[key] = _series_to_clean_list(series.reindex(hist_idx), ndigits=ndigits)

    markers: List[Dict[str, Any]] = []
    for ts, row in sig_slice.iterrows():
        act = str(row["action"])
        if act != "HOLD":
            markers.append(
                {
                    "date": ts.strftime("%Y-%m-%d"),
                    "action": act,
                    "state": int(row["state"]),
                    "price": _clean_float(gld_slice.loc[ts], 2),
                    "indicator": _clean_float(row["indicator_value"], 4),
                }
            )

    return {
        "dates": [ts.strftime("%Y-%m-%d") for ts in hist_idx],
        "gld_close": _series_to_clean_list(gld_slice, ndigits=2),
        "indicator": _series_to_clean_list(sig_slice["indicator_value"], ndigits=4),
        "state": [int(v) for v in sig_slice["state"].to_numpy()],
        "secondary": secondary_payload,
        "thresholds": {k: float(v) for k, v in sig_out.thresholds.items()},
        "markers": markers,
    }


def _build_market_snapshot(full_df: pd.DataFrame) -> Dict[str, Any]:
    """Build latest cross-asset market snapshot for dashboard header & email brief."""
    last = full_df.iloc[-1]
    prev = full_df.iloc[-2]
    as_of_ts = full_df.index[-1]

    def _pct_change_n(col: str, lag: int) -> Optional[float]:
        if len(full_df) <= lag:
            return None
        v0 = float(full_df[col].iloc[-1 - lag])
        v1 = float(full_df[col].iloc[-1])
        if not (math.isfinite(v0) and math.isfinite(v1)) or v0 == 0:
            return None
        return round((v1 / v0 - 1.0) * 100.0, 2)

    # YTD return from last trading day of prior year
    prior_year_df = full_df[full_df.index.year < as_of_ts.year]
    if not prior_year_df.empty:
        gld_ytd_pct = round((float(last["gld_close"]) / float(prior_year_df["gld_close"].iloc[-1]) - 1.0) * 100.0, 2)
    else:
        gld_ytd_pct = None

    gsr_now = float(last["gld_close"]) / float(last["slv_close"])
    tip_ief_now = float(last["tip_close"]) / float(last["ief_close"])
    gld_spy_now = float(last["gld_close"]) / float(last["spy_close"])

    return {
        "as_of_date": as_of_ts.strftime("%Y-%m-%d"),
        "gld_close": _clean_float(last["gld_close"], 2),
        "gld_1d_pct": _pct_change_n("gld_close", 1),
        "gld_5d_pct": _pct_change_n("gld_close", 5),
        "gld_1m_pct": _pct_change_n("gld_close", 21),
        "gld_ytd_pct": gld_ytd_pct,
        "gc_f_close": _clean_float(last["gc_f_close"], 2),
        "gc_f_1d_pct": _pct_change_n("gc_f_close", 1),
        "dxy_close": _clean_float(last["dxy_close"], 2),
        "dxy_1d_pct": _pct_change_n("dxy_close", 1),
        "tnx_close": _clean_float(last["tnx_close"], 3),
        "tnx_1d_chg_bps": _clean_float((float(last["tnx_close"]) - float(prev["tnx_close"])) * 100.0, 1),
        "vix_close": _clean_float(last["vix_close"], 2),
        "vix_1d_chg": _clean_float(float(last["vix_close"]) - float(prev["vix_close"]), 2),
        "gsr_close": _clean_float(gsr_now, 2),
        "tip_ief_close": _clean_float(tip_ief_now, 4),
        "gld_spy_close": _clean_float(gld_spy_now, 4),
    }


def run_full_backtest_pipeline(
    dataset: MarketDataset,
    signal_outputs: Dict[str, SignalOutput],
    composite: CompositeOutput,
    warmup_days: int = WARMUP_TRADING_DAYS,
    tx_cost: float = TX_COST_ONE_WAY,
    output_path: Optional[Path] = DASHBOARD_PAYLOAD_PATH,
) -> Tuple[Dict[str, Any], Dict[str, BacktestResult]]:
    """Run backtests for all 8 signals, Composite, and GLD Buy & Hold, and build dashboard payload."""
    full_df = dataset.frame
    if len(full_df) <= warmup_days + 2:
        raise ValueError(
            f"Dataset has {len(full_df)} bars, insufficient for {warmup_days}-day warm-up"
        )

    eval_market = full_df.iloc[warmup_days:].copy()
    eval_dates = eval_market.index
    eval_date_strs = [ts.strftime("%Y-%m-%d") for ts in eval_dates]

    # Audit nulls inside evaluation window
    core_cols = [
        "gld_high", "gld_low", "gld_close", "dxy_close",
        "tnx_close", "tip_close", "ief_close", "spy_close", "slv_close", "vix_close",
    ]
    eval_nulls = int(eval_market[core_cols].isna().sum().sum())

    results: Dict[str, BacktestResult] = {}

    # 1. Backtest each of the 8 signals
    signals_payload: List[Dict[str, Any]] = []
    signal_return_cols: Dict[str, pd.Series] = {}

    for spec in SIGNAL_SPECS:
        sig_out = signal_outputs[spec.id]
        sig_eval = sig_out.df.reindex(eval_dates)
        bt = run_strategy_backtest(
            strategy_id=spec.id,
            name=spec.name,
            eval_market=eval_market,
            weights=sig_eval["state"].astype("float64"),
            regimes=sig_eval["state"],
            actions=sig_eval["action"],
            stance_labels=sig_eval["stance_label"],
            full_actions=sig_out.df["action"],
            tx_cost=tx_cost,
            is_benchmark=False,
        )
        results[spec.id] = bt
        signal_return_cols[spec.id] = bt.daily["r_net"].iloc[1:]

        current_indicator = _clean_float(sig_eval["indicator_value"].iloc[-1], 4)
        bt.metrics["current_indicator_value"] = current_indicator

        signals_payload.append(
            {
                "id": spec.id,
                "name": spec.name,
                "pillar": spec.pillar,
                "mandate": spec.mandate,
                "description": spec.description,
                "formula_summary": spec.formula_summary,
                "indicator_label": spec.indicator_label,
                "indicator_unit": spec.indicator_unit,
                "metrics": bt.metrics,
                "monthly_returns": bt.monthly_returns,
                "equity_curve": _series_to_clean_list(bt.daily["equity"], ndigits=2),
                "drawdown_curve": _series_to_clean_list(bt.daily["drawdown_pct"], ndigits=2),
                "indicator_history": _build_indicator_history(eval_market, sig_out),
                "recent_trades": list(reversed(bt.completed_trades[-RECENT_TRADES_LIMIT:])),
                "open_trade": bt.open_trade,
            }
        )

    # 2. Backtest Composite Gold TAA Score
    comp_eval = composite.df.reindex(eval_dates)
    comp_bt = run_strategy_backtest(
        strategy_id="COMPOSITE",
        name="Composite Gold TAA Score",
        eval_market=eval_market,
        weights=comp_eval["weight"],
        regimes=comp_eval["regime"],
        actions=comp_eval["action"],
        stance_labels=comp_eval["stance_label"],
        full_actions=composite.df["action"],
        tx_cost=tx_cost,
        is_benchmark=False,
    )
    results["COMPOSITE"] = comp_bt

    # 3. Backtest GLD Buy & Hold Benchmark
    bh_weights = pd.Series(1.0, index=eval_dates, dtype="float64")
    bh_regimes = pd.Series(1, index=eval_dates, dtype="int64")
    bh_actions = pd.Series("HOLD", index=eval_dates, dtype="object")
    bh_stances = pd.Series("LONG", index=eval_dates, dtype="object")
    bh_bt = run_strategy_backtest(
        strategy_id="GLD_BH",
        name="GLD Buy & Hold",
        eval_market=eval_market,
        weights=bh_weights,
        regimes=bh_regimes,
        actions=bh_actions,
        stance_labels=bh_stances,
        full_actions=bh_actions,
        tx_cost=0.0,
        is_benchmark=True,
    )
    results["GLD_BH"] = bh_bt

    # 4. Composite 5Y score history & pillar breakdown
    hist_idx = eval_dates[-HISTORY_CHART_BARS:] if len(eval_dates) > HISTORY_CHART_BARS else eval_dates
    comp_hist = composite.df.reindex(hist_idx)
    gld_hist = eval_market["gld_close"].reindex(hist_idx)
    comp_markers = [
        {
            "date": ts.strftime("%Y-%m-%d"),
            "action": str(row["action"]),
            "regime": int(row["regime"]),
            "score": round(float(row["score"]), 3),
            "weight": round(float(row["weight"]), 2),
            "price": _clean_float(gld_hist.loc[ts], 2),
        }
        for ts, row in comp_hist.iterrows()
        if str(row["action"]) != "HOLD"
    ]

    pillar_breakdown: Dict[str, Dict[str, Any]] = {}
    for pillar in PILLAR_ORDER:
        p_specs = [s for s in SIGNAL_SPECS if s.pillar == pillar]
        p_states = [int(signal_outputs[s.id].df["state"].iloc[-1]) for s in p_specs]
        pillar_breakdown[pillar] = {
            "score": round(float(np.mean(p_states)), 3),
            "bullish": int(sum(1 for st in p_states if st == 1)),
            "neutral": int(sum(1 for st in p_states if st == 0)),
            "bearish": int(sum(1 for st in p_states if st == -1)),
            "signal_ids": [s.id for s in p_specs],
        }

    # 5. Pairwise daily net return correlation matrix across 8 signals
    ret_df = pd.DataFrame(signal_return_cols)
    corr_df = ret_df.corr().fillna(0.0)
    corr_ids = list(corr_df.columns)
    corr_matrix = [[round(float(corr_df.iloc[i, j]), 3) for j in range(len(corr_ids))] for i in range(len(corr_ids))]

    # 6. Latest alert events (today + most recent 25 non-HOLD events across all signals & Composite)
    as_of_str = eval_date_strs[-1]
    active_actions_today: List[Dict[str, Any]] = []
    recent_events: List[Dict[str, Any]] = []

    comp_last = comp_eval.iloc[-1]
    if str(comp_last["action"]) != "HOLD":
        active_actions_today.append(
            {
                "id": "COMPOSITE",
                "name": "Composite Gold TAA Score",
                "pillar": "Composite",
                "action": str(comp_last["action"]),
                "stance_label": str(comp_last["stance_label"]),
                "weight": round(float(comp_last["weight"]), 2),
                "tier": str(comp_last["tier"]),
                "score": round(float(comp_last["score"]), 3),
                "date": as_of_str,
            }
        )

    for ts, row in comp_eval[comp_eval["action"] != "HOLD"].tail(15).iterrows():
        recent_events.append(
            {
                "date": ts.strftime("%Y-%m-%d"),
                "id": "COMPOSITE",
                "name": "Composite Gold TAA Score",
                "pillar": "Composite",
                "action": str(row["action"]),
                "stance_label": str(row["stance_label"]),
                "price": _clean_float(eval_market.loc[ts, "gld_close"], 2),
                "indicator": round(float(row["score"]), 3),
            }
        )

    for spec in SIGNAL_SPECS:
        s_eval = signal_outputs[spec.id].df.reindex(eval_dates)
        last_row = s_eval.iloc[-1]
        if str(last_row["action"]) != "HOLD":
            active_actions_today.append(
                {
                    "id": spec.id,
                    "name": spec.name,
                    "pillar": spec.pillar,
                    "mandate": spec.mandate,
                    "action": str(last_row["action"]),
                    "stance_label": str(last_row["stance_label"]),
                    "indicator": _clean_float(last_row["indicator_value"], 4),
                    "date": as_of_str,
                }
            )
        for ts, row in s_eval[s_eval["action"] != "HOLD"].tail(10).iterrows():
            recent_events.append(
                {
                    "date": ts.strftime("%Y-%m-%d"),
                    "id": spec.id,
                    "name": spec.name,
                    "pillar": spec.pillar,
                    "action": str(row["action"]),
                    "stance_label": str(row["stance_label"]),
                    "price": _clean_float(eval_market.loc[ts, "gld_close"], 2),
                    "indicator": _clean_float(row["indicator_value"], 4),
                }
            )

    recent_events.sort(key=lambda e: (e["date"], e["id"] == "COMPOSITE"), reverse=True)

    now_utc = datetime.now(timezone.utc)
    now_hkt = now_utc.astimezone(ZoneInfo(DEFAULT_TIMEZONE))

    payload: Dict[str, Any] = {
        "meta": {
            "generated_at_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "generated_at_hkt": now_hkt.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "timezone": DEFAULT_TIMEZONE,
            "as_of_date": as_of_str,
            "data_start_date": full_df.index[0].strftime("%Y-%m-%d"),
            "eval_start_date": eval_date_strs[0],
            "eval_end_date": as_of_str,
            "total_raw_bars": int(len(full_df)),
            "warmup_bars": int(warmup_days),
            "eval_bars": int(len(eval_market)),
            "tx_cost_bps_one_way": round(tx_cost * 10_000.0, 2),
            "initial_capital": INITIAL_CAPITAL,
            "risk_free_rate_pct": 0.0,
            "recipient_email": "Configured via ALERT_TO_EMAIL secret",
            "dashboard_url": "https://msmwong.github.io/gold-taa-signals/",
        },
        "market_snapshot": _build_market_snapshot(full_df),
        "dates": eval_date_strs,
        "gld_close_eval": _series_to_clean_list(eval_market["gld_close"], ndigits=2),
        "composite": {
            "id": "COMPOSITE",
            "name": "Composite Gold TAA Score",
            "score": round(float(comp_last["score"]), 3),
            "tier": str(comp_last["tier"]),
            "regime": int(comp_last["regime"]),
            "weight": round(float(comp_last["weight"]), 2),
            "stance_label": str(comp_last["stance_label"]),
            "action": str(comp_last["action"]),
            "bullish_count": int(comp_last["bullish_count"]),
            "neutral_count": int(comp_last["neutral_count"]),
            "bearish_count": int(comp_last["bearish_count"]),
            "pillar_breakdown": pillar_breakdown,
            "metrics": comp_bt.metrics,
            "monthly_returns": comp_bt.monthly_returns,
            "equity_curve": _series_to_clean_list(comp_bt.daily["equity"], ndigits=2),
            "drawdown_curve": _series_to_clean_list(comp_bt.daily["drawdown_pct"], ndigits=2),
            "score_history_5y": {
                "dates": [ts.strftime("%Y-%m-%d") for ts in hist_idx],
                "score": _series_to_clean_list(comp_hist["score"], ndigits=3),
                "weight": _series_to_clean_list(comp_hist["weight"], ndigits=2),
                "gld_close": _series_to_clean_list(gld_hist, ndigits=2),
                "markers": comp_markers,
            },
            "recent_trades": list(reversed(comp_bt.completed_trades[-RECENT_TRADES_LIMIT:])),
            "open_trade": comp_bt.open_trade,
        },
        "benchmark": {
            "id": "GLD_BH",
            "name": "GLD Buy & Hold",
            "metrics": bh_bt.metrics,
            "monthly_returns": bh_bt.monthly_returns,
            "equity_curve": _series_to_clean_list(bh_bt.daily["equity"], ndigits=2),
            "drawdown_curve": _series_to_clean_list(bh_bt.daily["drawdown_pct"], ndigits=2),
        },
        "signals": signals_payload,
        "signal_correlation_matrix": {
            "ids": corr_ids,
            "matrix": corr_matrix,
        },
        "latest_alerts": {
            "as_of_date": as_of_str,
            "any_action_today": len(active_actions_today) > 0,
            "active_actions": active_actions_today,
            "recent_signal_events": recent_events[:25],
        },
        "data_quality": {
            **dataset.quality,
            "eval_window_nulls": eval_nulls,
        },
    }

    clean_payload = sanitize_json(payload)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as fh:
            json.dump(clean_payload, fh, allow_nan=False, separators=(",", ":"))

    return clean_payload, results
