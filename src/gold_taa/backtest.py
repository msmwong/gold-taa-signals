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
    VALIDATION_IS_RATIO,
    WARMUP_TRADING_DAYS,
    WF_MIN_TRAIN_DAYS,
    WF_SHRINKAGE_EW,
    WF_WEIGHT_CAP,
    WF_WEIGHT_FLOOR,
)
from gold_taa.data_loader import MarketDataset
from gold_taa.signals import (
    CompositeOutput,
    SignalOutput,
    action_from_transition,
    map_composite_score,
)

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


@dataclass
class WalkForwardRun:
    """Full-precision walk-forward run artifacts plus serialized validation payload."""

    payload: Dict[str, Any]
    wf_result: Optional[BacktestResult]
    ew_result: Optional[BacktestResult]
    bh_result: Optional[BacktestResult]
    wf_daily_signal: Optional[pd.DataFrame]
    raw_annual_weights: Dict[int, np.ndarray]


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


def classify_oos_stability(is_sharpe: float, oos_sharpe: float) -> str:
    """Classify IS -> OOS Sharpe stability using strict top-down priority on unrounded floats."""
    delta = oos_sharpe - is_sharpe
    if oos_sharpe > 0.0 and delta >= 0.15:
        return "Improved OOS"
    if oos_sharpe <= 0.0 or (delta < -0.50 and oos_sharpe < 0.30):
        return "Regime Breakdown"
    if delta >= -0.15 or (is_sharpe > 0.0 and (oos_sharpe / is_sharpe) >= 0.75):
        return "Robust"
    return "Mild Decay"


def project_boxed_simplex(
    raw: np.ndarray | List[float],
    floor: float = WF_WEIGHT_FLOOR,
    cap: float = WF_WEIGHT_CAP,
) -> np.ndarray:
    """Euclidean projection onto the boxed simplex {w : sum(w) == 1, floor <= w_i <= cap}."""
    v = np.asarray(raw, dtype="float64")
    n = v.size
    if n == 0:
        raise ValueError("Input weight vector must be non-empty")
    if floor > cap:
        raise ValueError(f"Weight floor ({floor}) cannot exceed weight cap ({cap})")
    if n * floor > 1.0 + 1e-12 or n * cap < 1.0 - 1e-12:
        raise ValueError(
            f"Infeasible boxed simplex constraints for n={n}, floor={floor}, cap={cap}"
        )

    lo = float(np.min(v)) - cap
    hi = float(np.max(v)) - floor
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if float(np.sum(np.clip(v - mid, floor, cap))) > 1.0:
            lo = mid
        else:
            hi = mid
    return np.clip(v - 0.5 * (lo + hi), floor, cap)


def compute_is_oos_split_validation(
    eval_market: pd.DataFrame,
    results: Dict[str, BacktestResult],
    is_ratio: float = VALIDATION_IS_RATIO,
    initial_capital: float = INITIAL_CAPITAL,
) -> Dict[str, Any]:
    """Compute chronological 70/30 IS vs. OOS scorecard directly from full-window BacktestResults."""
    eval_dates = eval_market.index
    n = len(eval_dates)
    split_idx = int(is_ratio * n)
    if split_idx < 2 or split_idx >= n:
        raise ValueError(
            f"Invalid 70/30 split_idx={split_idx} for eval window length n={n} and is_ratio={is_ratio}"
        )

    is_start_date = eval_dates[0].strftime("%Y-%m-%d")
    is_end_date = eval_dates[split_idx - 1].strftime("%Y-%m-%d")
    oos_start_date = eval_dates[split_idx].strftime("%Y-%m-%d")
    oos_end_date = eval_dates[n - 1].strftime("%Y-%m-%d")
    r_gld = eval_market["gld_return"].fillna(0.0).to_numpy(dtype="float64")

    ordered_entries: List[Tuple[str, str, str, Optional[str], str, bool]] = [
        (spec.id, spec.name, "signal", spec.pillar, spec.mandate, False)
        for spec in SIGNAL_SPECS
    ] + [
        ("COMPOSITE", "Composite Gold TAA Score", "composite", None, "L/S", False),
        ("GLD_BH", "GLD Buy & Hold", "benchmark", None, "L/O", True),
    ]

    scorecard: List[Dict[str, Any]] = []
    signal_is_sharpes: List[float] = []
    signal_oos_sharpes: List[float] = []
    counts = {
        "Robust": 0,
        "Improved OOS": 0,
        "Mild Decay": 0,
        "Regime Breakdown": 0,
    }
    composite_stability = "Robust"

    for sid, name, category, pillar, mandate, is_benchmark in ordered_entries:
        bt = results[sid]
        r_net = bt.daily["r_net"].to_numpy(dtype="float64")
        w = bt.daily["weight"].to_numpy(dtype="float64")

        # In-Sample slice: [0 : split_idx]
        eq_is = initial_capital * np.cumprod(1.0 + r_net[:split_idx])
        dd_is = (eq_is / np.maximum.accumulate(eq_is) - 1.0) * 100.0
        ret_is = r_net[1:split_idx]
        n_days_is = len(ret_is)

        is_total_ret_pct = (eq_is[-1] / initial_capital - 1.0) * 100.0
        if eq_is[-1] > 0.0 and n_days_is > 0:
            is_cagr_pct = (
                (eq_is[-1] / initial_capital) ** (TRADING_DAYS_PER_YEAR / n_days_is) - 1.0
            ) * 100.0
        else:
            is_cagr_pct = -100.0

        is_vol_daily = float(np.std(ret_is, ddof=1)) if n_days_is > 1 else 0.0
        is_ann_vol_pct = is_vol_daily * math.sqrt(TRADING_DAYS_PER_YEAR) * 100.0
        is_mean_daily = float(np.mean(ret_is)) if n_days_is > 0 else 0.0
        s_is = (
            (is_mean_daily / is_vol_daily) * math.sqrt(TRADING_DAYS_PER_YEAR)
            if is_vol_daily > 1e-12
            else 0.0
        )
        is_max_dd_pct = float(np.min(dd_is))

        w_prev_is = w[: split_idx - 1]
        active_is = w_prev_is != 0.0
        n_active_is = int(np.sum(active_is))
        if n_active_is > 0:
            dir_hits_is = np.sum(
                np.sign(w_prev_is[active_is]) * r_gld[1:split_idx][active_is] > 0.0
            )
            is_dir_acc_pct = float(dir_hits_is) / n_active_is * 100.0
        else:
            is_dir_acc_pct = 0.0
        is_tim_pct = float(np.mean(w[:split_idx] != 0.0) * 100.0)

        # Out-of-Sample slice: [split_idx : n] (zero phantom boundary entry cost)
        eq_oos = initial_capital * np.cumprod(1.0 + r_net[split_idx:])
        peaks_oos = np.maximum.accumulate(
            np.concatenate(([initial_capital], eq_oos))
        )[1:]
        dd_oos = (eq_oos / peaks_oos - 1.0) * 100.0
        ret_oos = r_net[split_idx:]
        n_days_oos = len(ret_oos)

        oos_total_ret_pct = (eq_oos[-1] / initial_capital - 1.0) * 100.0
        if eq_oos[-1] > 0.0 and n_days_oos > 0:
            oos_cagr_pct = (
                (eq_oos[-1] / initial_capital) ** (TRADING_DAYS_PER_YEAR / n_days_oos) - 1.0
            ) * 100.0
        else:
            oos_cagr_pct = -100.0

        oos_vol_daily = float(np.std(ret_oos, ddof=1)) if n_days_oos > 1 else 0.0
        oos_ann_vol_pct = oos_vol_daily * math.sqrt(TRADING_DAYS_PER_YEAR) * 100.0
        oos_mean_daily = float(np.mean(ret_oos)) if n_days_oos > 0 else 0.0
        s_oos = (
            (oos_mean_daily / oos_vol_daily) * math.sqrt(TRADING_DAYS_PER_YEAR)
            if oos_vol_daily > 1e-12
            else 0.0
        )
        oos_max_dd_pct = float(np.min(dd_oos))

        w_prev_oos = w[split_idx - 1 : n - 1]
        active_oos = w_prev_oos != 0.0
        n_active_oos = int(np.sum(active_oos))
        if n_active_oos > 0:
            dir_hits_oos = np.sum(
                np.sign(w_prev_oos[active_oos]) * r_gld[split_idx:][active_oos] > 0.0
            )
            oos_dir_acc_pct = float(dir_hits_oos) / n_active_oos * 100.0
        else:
            oos_dir_acc_pct = 0.0
        oos_tim_pct = float(np.mean(w[split_idx:] != 0.0) * 100.0)

        # Partition completed trades by exit_date
        is_trades_list = [tr for tr in bt.completed_trades if tr["exit_date"] <= is_end_date]
        oos_trades_list = [tr for tr in bt.completed_trades if tr["exit_date"] >= oos_start_date]

        if is_benchmark or len(is_trades_list) == 0:
            is_hit_rate_pct: Optional[float] = None
        else:
            is_wins = sum(1 for tr in is_trades_list if tr["net_return_pct"] > 0.0)
            is_hit_rate_pct = round(is_wins / len(is_trades_list) * 100.0, 2)

        if is_benchmark or len(oos_trades_list) == 0:
            oos_hit_rate_pct: Optional[float] = None
        else:
            oos_wins = sum(1 for tr in oos_trades_list if tr["net_return_pct"] > 0.0)
            oos_hit_rate_pct = round(oos_wins / len(oos_trades_list) * 100.0, 2)

        stability = classify_oos_stability(s_is, s_oos)
        sharpe_delta = round(s_oos - s_is, 2)
        cagr_delta_pct = round(oos_cagr_pct - is_cagr_pct, 2)

        if category == "signal":
            signal_is_sharpes.append(s_is)
            signal_oos_sharpes.append(s_oos)
            counts[stability] += 1
        elif category == "composite":
            composite_stability = stability

        scorecard.append(
            {
                "id": sid,
                "name": name,
                "category": category,
                "pillar": pillar,
                "mandate": mandate,
                "is_total_return_pct": round(is_total_ret_pct, 2),
                "is_cagr_pct": round(is_cagr_pct, 2),
                "is_ann_vol_pct": round(is_ann_vol_pct, 2),
                "is_sharpe": round(s_is, 2),
                "is_max_dd_pct": round(is_max_dd_pct, 2),
                "is_hit_rate_pct": is_hit_rate_pct,
                "is_dir_acc_pct": round(is_dir_acc_pct, 2),
                "is_trades": int(len(is_trades_list)),
                "is_time_in_market_pct": round(is_tim_pct, 2),
                "oos_total_return_pct": round(oos_total_ret_pct, 2),
                "oos_cagr_pct": round(oos_cagr_pct, 2),
                "oos_ann_vol_pct": round(oos_ann_vol_pct, 2),
                "oos_sharpe": round(s_oos, 2),
                "oos_max_dd_pct": round(oos_max_dd_pct, 2),
                "oos_hit_rate_pct": oos_hit_rate_pct,
                "oos_dir_acc_pct": round(oos_dir_acc_pct, 2),
                "oos_trades": int(len(oos_trades_list)),
                "oos_time_in_market_pct": round(oos_tim_pct, 2),
                "sharpe_delta": sharpe_delta,
                "cagr_delta_pct": cagr_delta_pct,
                "stability": stability,
            }
        )

    is_arr = np.asarray(signal_is_sharpes, dtype="float64")
    oos_arr = np.asarray(signal_oos_sharpes, dtype="float64")
    summary = {
        "signal_count": int(len(signal_is_sharpes)),
        "robust_count": int(counts["Robust"]),
        "improved_oos_count": int(counts["Improved OOS"]),
        "mild_decay_count": int(counts["Mild Decay"]),
        "breakdown_count": int(counts["Regime Breakdown"]),
        "avg_is_sharpe": round(float(np.mean(is_arr)), 2) if len(is_arr) > 0 else 0.0,
        "avg_oos_sharpe": round(float(np.mean(oos_arr)), 2) if len(oos_arr) > 0 else 0.0,
        "avg_sharpe_delta": round(float(np.mean(oos_arr - is_arr)), 2) if len(is_arr) > 0 else 0.0,
        "composite_stability": composite_stability,
    }

    return {
        "is_ratio": round(float(is_ratio), 2),
        "oos_ratio": round(float(1.0 - is_ratio), 2),
        "split_idx": int(split_idx),
        "is_start_date": is_start_date,
        "is_end_date": is_end_date,
        "is_bars": int(split_idx),
        "oos_start_date": oos_start_date,
        "oos_end_date": oos_end_date,
        "oos_bars": int(n - split_idx),
        "summary": summary,
        "scorecard": scorecard,
    }


def _wf_comparison_metrics(bt: BacktestResult, is_benchmark: bool = False) -> Dict[str, Any]:
    """Extract compact apples-to-apples performance summary for walk-forward comparison."""
    m = bt.metrics
    return {
        "total_return_pct": m["total_return_pct"],
        "cagr_pct": m["cagr_pct"],
        "ann_vol_pct": m["ann_vol_pct"],
        "sharpe_ratio": m["sharpe_ratio"],
        "sortino_ratio": m["sortino_ratio"],
        "max_drawdown_pct": m["max_drawdown_pct"],
        "calmar_ratio": m["calmar_ratio"],
        "hit_rate_pct": None if is_benchmark else m["hit_rate_pct"],
        "directional_accuracy_pct": m["directional_accuracy_pct"],
        "total_completed_trades": 0 if is_benchmark else m["total_completed_trades"],
        "time_in_market_pct": m["time_in_market_pct"],
        "profit_factor": None if is_benchmark else m["profit_factor"],
    }


def run_walk_forward_backtest(
    eval_market: pd.DataFrame,
    signal_outputs: Dict[str, SignalOutput],
    composite: CompositeOutput,
    results: Dict[str, BacktestResult],
    min_train_days: int = WF_MIN_TRAIN_DAYS,
    shrinkage_ew: float = WF_SHRINKAGE_EW,
    weight_floor: float = WF_WEIGHT_FLOOR,
    weight_cap: float = WF_WEIGHT_CAP,
    tx_cost: float = TX_COST_ONE_WAY,
    initial_capital: float = INITIAL_CAPITAL,
) -> WalkForwardRun:
    """Run strictly causal regularized expanding walk-forward adaptive composite validation."""
    eval_dates = eval_market.index
    n = len(eval_dates)
    ordered_ids = [spec.id for spec in SIGNAL_SPECS]
    k_count = len(ordered_ids)
    ew = 1.0 / k_count

    wf_config = {
        "min_train_days": int(min_train_days),
        "shrinkage_ew": float(shrinkage_ew),
        "weight_floor": float(weight_floor),
        "weight_cap": float(weight_cap),
        "rebalance_frequency": "annual",
    }

    rebalance_indices = [
        t
        for t in range(min_train_days, n)
        if t > 0 and eval_dates[t].year > eval_dates[t - 1].year
    ]
    if not rebalance_indices and 2 <= min_train_days <= n - 2:
        rebalance_indices = [min_train_days]

    if not rebalance_indices or (n - rebalance_indices[0]) < 2:
        unavailable_payload: Dict[str, Any] = {
            "available": False,
            "config": wf_config,
            "start_idx": None,
            "start_date": None,
            "end_date": None,
            "initial_train_start_date": eval_dates[0].strftime("%Y-%m-%d") if n > 0 else None,
            "initial_train_end_date": None,
            "initial_train_bars": 0,
            "oos_bars": 0,
            "rebalance_count": 0,
            "comparison": {},
            "deltas": {},
            "current_snapshot": None,
            "signal_ids": ordered_ids,
            "annual_weights": [],
            "curves": {
                "wf_equity": [],
                "wf_drawdown": [],
                "ew_equity": [],
                "ew_drawdown": [],
                "bh_equity": [],
                "bh_drawdown": [],
            },
        }
        return WalkForwardRun(
            payload=unavailable_payload,
            wf_result=None,
            ew_result=None,
            bh_result=None,
            wf_daily_signal=None,
            raw_annual_weights={},
        )

    wf_start_idx = rebalance_indices[0]
    wf_market = eval_market.iloc[wf_start_idx:]
    wf_dates = wf_market.index
    oos_bars = len(wf_dates)

    # Pre-extract daily net return arrays for each signal (indexed on eval_dates)
    signal_r_net = {
        sid: results[sid].daily["r_net"].to_numpy(dtype="float64")
        for sid in ordered_ids
    }
    state_matrix = np.column_stack(
        [
            signal_outputs[sid].df["state"].reindex(wf_dates).to_numpy(dtype="float64")
            for sid in ordered_ids
        ]
    )

    alpha_daily = np.zeros((oos_bars, k_count), dtype="float64")
    annual_weights: List[Dict[str, Any]] = []
    raw_annual_weights: Dict[int, np.ndarray] = {}

    for j, t_reb in enumerate(rebalance_indices):
        t_next = rebalance_indices[j + 1] if (j + 1) < len(rebalance_indices) else n
        train_sharpes = np.zeros(k_count, dtype="float64")

        for k_idx, sid in enumerate(ordered_ids):
            r_train = signal_r_net[sid][1:t_reb]
            if len(r_train) <= 1:
                sr_k = 0.0
            else:
                std_k = float(np.std(r_train, ddof=1))
                if std_k <= 1e-12:
                    sr_k = 0.0
                else:
                    sr_k = (float(np.mean(r_train)) / std_k) * math.sqrt(TRADING_DAYS_PER_YEAR)
            train_sharpes[k_idx] = sr_k

        pos_sharpes = np.maximum(train_sharpes, 0.0)
        pos_sum = float(np.sum(pos_sharpes))
        if pos_sum > 0.0:
            perf_tilt = pos_sharpes / pos_sum
        else:
            perf_tilt = np.full(k_count, ew, dtype="float64")

        raw_w = shrinkage_ew * ew + (1.0 - shrinkage_ew) * perf_tilt
        alpha = project_boxed_simplex(raw_w, floor=weight_floor, cap=weight_cap)

        seg_start = t_reb - wf_start_idx
        seg_end = t_next - wf_start_idx
        alpha_daily[seg_start:seg_end, :] = alpha

        reb_year = int(eval_dates[t_reb].year)
        raw_annual_weights[reb_year] = alpha.copy()
        annual_weights.append(
            {
                "year": reb_year,
                "rebalance_date": eval_dates[t_reb].strftime("%Y-%m-%d"),
                "train_end_date": eval_dates[t_reb - 1].strftime("%Y-%m-%d"),
                "train_bars": int(t_reb),
                "weights": {sid: round(float(alpha[i]), 4) for i, sid in enumerate(ordered_ids)},
                "train_sharpes": {
                    sid: round(float(train_sharpes[i]), 2) for i, sid in enumerate(ordered_ids)
                },
            }
        )

    wf_scores = np.sum(alpha_daily * state_matrix, axis=1)
    wf_tiers: List[str] = []
    wf_weights: List[float] = []
    wf_regimes: List[int] = []
    wf_stances: List[str] = []
    wf_actions: List[str] = []

    prev_regime = 0
    for val in wf_scores:
        tier, weight, regime, stance = map_composite_score(float(val))
        wf_tiers.append(tier)
        wf_weights.append(weight)
        wf_regimes.append(regime)
        wf_stances.append(stance)
        wf_actions.append(action_from_transition(prev_regime, regime))
        prev_regime = regime

    wf_daily_signal = pd.DataFrame(
        {
            "score": pd.Series(wf_scores, index=wf_dates, dtype="float64"),
            "tier": pd.Series(wf_tiers, index=wf_dates, dtype="object"),
            "weight": pd.Series(wf_weights, index=wf_dates, dtype="float64"),
            "regime": pd.Series(wf_regimes, index=wf_dates, dtype="int64"),
            "stance_label": pd.Series(wf_stances, index=wf_dates, dtype="object"),
            "action": pd.Series(wf_actions, index=wf_dates, dtype="object"),
        },
        index=wf_dates,
    )

    # Run all 3 strategies apples-to-apples on wf_market
    wf_bt = run_strategy_backtest(
        strategy_id="WF_COMPOSITE",
        name="Walk-Forward Adaptive Composite",
        eval_market=wf_market,
        weights=wf_daily_signal["weight"],
        regimes=wf_daily_signal["regime"],
        actions=wf_daily_signal["action"],
        stance_labels=wf_daily_signal["stance_label"],
        full_actions=wf_daily_signal["action"],
        tx_cost=tx_cost,
        initial_capital=initial_capital,
        is_benchmark=False,
    )

    ew_comp_wf = composite.df.reindex(wf_dates)
    ew_oos_bt = run_strategy_backtest(
        strategy_id="EW_COMPOSITE_OOS",
        name="Equal-Weight Composite (WF OOS)",
        eval_market=wf_market,
        weights=ew_comp_wf["weight"],
        regimes=ew_comp_wf["regime"],
        actions=ew_comp_wf["action"],
        stance_labels=ew_comp_wf["stance_label"],
        full_actions=composite.df["action"],
        tx_cost=tx_cost,
        initial_capital=initial_capital,
        is_benchmark=False,
    )

    bh_weights = pd.Series(1.0, index=wf_dates, dtype="float64")
    bh_regimes = pd.Series(1, index=wf_dates, dtype="int64")
    bh_actions = pd.Series("HOLD", index=wf_dates, dtype="object")
    bh_stances = pd.Series("LONG", index=wf_dates, dtype="object")
    bh_oos_bt = run_strategy_backtest(
        strategy_id="GLD_BH_OOS",
        name="GLD Buy & Hold (WF OOS)",
        eval_market=wf_market,
        weights=bh_weights,
        regimes=bh_regimes,
        actions=bh_actions,
        stance_labels=bh_stances,
        full_actions=bh_actions,
        tx_cost=0.0,
        initial_capital=initial_capital,
        is_benchmark=True,
    )

    wf_comp_metrics = _wf_comparison_metrics(wf_bt, is_benchmark=False)
    ew_comp_metrics = _wf_comparison_metrics(ew_oos_bt, is_benchmark=False)
    bh_comp_metrics = _wf_comparison_metrics(bh_oos_bt, is_benchmark=True)

    deltas = {
        "wf_minus_ew_sharpe": round(
            wf_comp_metrics["sharpe_ratio"] - ew_comp_metrics["sharpe_ratio"], 2
        ),
        "wf_minus_ew_cagr_pct": round(
            wf_comp_metrics["cagr_pct"] - ew_comp_metrics["cagr_pct"], 2
        ),
        "wf_minus_ew_max_dd_pct": round(
            wf_comp_metrics["max_drawdown_pct"] - ew_comp_metrics["max_drawdown_pct"], 2
        ),
        "wf_minus_bh_sharpe": round(
            wf_comp_metrics["sharpe_ratio"] - bh_comp_metrics["sharpe_ratio"], 2
        ),
        "wf_minus_bh_cagr_pct": round(
            wf_comp_metrics["cagr_pct"] - bh_comp_metrics["cagr_pct"], 2
        ),
    }

    current_snapshot = {
        "as_of_date": eval_dates[-1].strftime("%Y-%m-%d"),
        "rebalance_year": int(annual_weights[-1]["year"]),
        "score": round(float(wf_scores[-1]), 3),
        "tier": str(wf_tiers[-1]),
        "weight": round(float(wf_weights[-1]), 2),
        "stance_label": str(wf_stances[-1]),
        "live_alerts_source": "COMPOSITE",
    }

    wf_payload: Dict[str, Any] = {
        "available": True,
        "config": wf_config,
        "start_idx": int(wf_start_idx),
        "start_date": eval_dates[wf_start_idx].strftime("%Y-%m-%d"),
        "end_date": eval_dates[-1].strftime("%Y-%m-%d"),
        "initial_train_start_date": eval_dates[0].strftime("%Y-%m-%d"),
        "initial_train_end_date": eval_dates[wf_start_idx - 1].strftime("%Y-%m-%d"),
        "initial_train_bars": int(wf_start_idx),
        "oos_bars": int(oos_bars),
        "rebalance_count": int(len(rebalance_indices)),
        "comparison": {
            "wf_composite": wf_comp_metrics,
            "ew_composite": ew_comp_metrics,
            "gld_bh": bh_comp_metrics,
        },
        "deltas": deltas,
        "current_snapshot": current_snapshot,
        "signal_ids": ordered_ids,
        "annual_weights": annual_weights,
        "curves": {
            "wf_equity": _series_to_clean_list(wf_bt.daily["equity"], ndigits=2),
            "wf_drawdown": _series_to_clean_list(wf_bt.daily["drawdown_pct"], ndigits=2),
            "ew_equity": _series_to_clean_list(ew_oos_bt.daily["equity"], ndigits=2),
            "ew_drawdown": _series_to_clean_list(ew_oos_bt.daily["drawdown_pct"], ndigits=2),
            "bh_equity": _series_to_clean_list(bh_oos_bt.daily["equity"], ndigits=2),
            "bh_drawdown": _series_to_clean_list(bh_oos_bt.daily["drawdown_pct"], ndigits=2),
        },
    }

    return WalkForwardRun(
        payload=wf_payload,
        wf_result=wf_bt,
        ew_result=ew_oos_bt,
        bh_result=bh_oos_bt,
        wf_daily_signal=wf_daily_signal,
        raw_annual_weights=raw_annual_weights,
    )


def compute_walk_forward_validation(
    eval_market: pd.DataFrame,
    signal_outputs: Dict[str, SignalOutput],
    composite: CompositeOutput,
    results: Dict[str, BacktestResult],
    min_train_days: int = WF_MIN_TRAIN_DAYS,
    shrinkage_ew: float = WF_SHRINKAGE_EW,
    weight_floor: float = WF_WEIGHT_FLOOR,
    weight_cap: float = WF_WEIGHT_CAP,
    tx_cost: float = TX_COST_ONE_WAY,
    initial_capital: float = INITIAL_CAPITAL,
) -> Dict[str, Any]:
    """Compute regularized expanding walk-forward adaptive composite validation payload."""
    return run_walk_forward_backtest(
        eval_market=eval_market,
        signal_outputs=signal_outputs,
        composite=composite,
        results=results,
        min_train_days=min_train_days,
        shrinkage_ew=shrinkage_ew,
        weight_floor=weight_floor,
        weight_cap=weight_cap,
        tx_cost=tx_cost,
        initial_capital=initial_capital,
    ).payload


def run_full_backtest_pipeline(
    dataset: MarketDataset,
    signal_outputs: Dict[str, SignalOutput],
    composite: CompositeOutput,
    warmup_days: int = WARMUP_TRADING_DAYS,
    tx_cost: float = TX_COST_ONE_WAY,
    output_path: Optional[Path] = DASHBOARD_PAYLOAD_PATH,
    validation_is_ratio: float = VALIDATION_IS_RATIO,
    wf_min_train_days: int = WF_MIN_TRAIN_DAYS,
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

    # 7. Validation: 70/30 Chronological IS vs. OOS Scorecard & Expanding Walk-Forward Adaptive Composite
    split_70_30_payload = compute_is_oos_split_validation(
        eval_market=eval_market,
        results=results,
        is_ratio=validation_is_ratio,
        initial_capital=INITIAL_CAPITAL,
    )
    walk_forward_payload = compute_walk_forward_validation(
        eval_market=eval_market,
        signal_outputs=signal_outputs,
        composite=composite,
        results=results,
        min_train_days=wf_min_train_days,
        shrinkage_ew=WF_SHRINKAGE_EW,
        weight_floor=WF_WEIGHT_FLOOR,
        weight_cap=WF_WEIGHT_CAP,
        tx_cost=tx_cost,
        initial_capital=INITIAL_CAPITAL,
    )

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
        "validation": {
            "split_70_30": split_70_30_payload,
            "walk_forward": walk_forward_payload,
        },
    }

    clean_payload = sanitize_json(payload)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as fh:
            json.dump(clean_payload, fh, allow_nan=False, separators=(",", ":"))

    return clean_payload, results
