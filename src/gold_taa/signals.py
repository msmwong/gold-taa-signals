"""Strictly causal computation of the 8 orthogonal Gold TAA signals and Composite Score."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from gold_taa.config import SIGNAL_PARAMS, SIGNAL_SPEC_MAP, SIGNAL_SPECS, SignalSpec


STANCE_LABELS: Dict[int, str] = {1: "LONG", 0: "FLAT", -1: "SHORT"}


@dataclass
class SignalOutput:
    """Daily output container for a single quantitative signal."""

    spec: SignalSpec
    df: pd.DataFrame  # columns: state, action, stance_label, indicator_value
    secondary: Dict[str, pd.Series]
    thresholds: Dict[str, float]


@dataclass
class CompositeOutput:
    """Daily output container for the Composite Gold TAA Score."""

    df: pd.DataFrame  # columns: score, tier, weight, regime, stance_label, action, bullish_count, neutral_count, bearish_count


def action_from_transition(prev_state: int, curr_state: int) -> str:
    """Map a state transition (prev_state -> curr_state) to BUY / SELL / EXIT / HOLD."""
    if curr_state == prev_state:
        return "HOLD"
    if curr_state == 1:
        return "BUY"
    if curr_state == -1:
        return "SELL"
    return "EXIT"


def _build_signal_frame(
    index: pd.DatetimeIndex,
    states: List[int],
    actions: List[str],
    indicator: pd.Series,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "state": pd.Series(states, index=index, dtype="int64"),
            "action": pd.Series(actions, index=index, dtype="object"),
            "stance_label": pd.Series([STANCE_LABELS[s] for s in states], index=index, dtype="object"),
            "indicator_value": indicator.astype("float64"),
        },
        index=index,
    )


def compute_wilder_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Compute Wilder's smoothed RSI(window) strictly causally using alpha=1/window."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()

    rsi = pd.Series(np.nan, index=close.index, dtype="float64")
    valid = avg_gain.notna() & avg_loss.notna()
    both_zero = valid & (avg_gain == 0.0) & (avg_loss == 0.0)
    loss_zero = valid & (avg_loss == 0.0) & (avg_gain > 0.0)
    normal = valid & (avg_loss > 0.0)

    rsi.loc[both_zero] = 50.0
    rsi.loc[loss_zero] = 100.0
    rs = avg_gain.loc[normal] / avg_loss.loc[normal]
    rsi.loc[normal] = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def compute_trend_ma_cross(df: pd.DataFrame) -> SignalOutput:
    """Signal 1: Dual MA Regime (50/200) on GLD [L/S]."""
    spec = SIGNAL_SPEC_MAP["TREND_MA_CROSS"]
    p = SIGNAL_PARAMS[spec.id]

    close = df["gld_close"]
    sma50 = close.rolling(int(p["fast_window"])).mean()
    sma200 = close.rolling(int(p["slow_window"])).mean()
    m = (sma50 - sma200) / sma200

    buy_thr = float(p["buy_threshold"])
    sell_thr = float(p["sell_threshold"])
    exit_thr = float(p["exit_threshold"])

    c_arr = close.to_numpy()
    s200_arr = sma200.to_numpy()
    m_arr = m.to_numpy()

    states: List[int] = []
    actions: List[str] = []
    prev = 0
    for i in range(len(df)):
        cv, s200v, mv = c_arr[i], s200_arr[i], m_arr[i]
        if np.isnan(cv) or np.isnan(s200v) or np.isnan(mv):
            curr = prev
        elif mv > buy_thr and cv > s200v:
            curr = 1
        elif mv < sell_thr and cv < s200v:
            curr = -1
        elif prev == 1 and (cv < s200v or mv <= exit_thr):
            curr = 0
        elif prev == -1 and (cv > s200v or mv >= exit_thr):
            curr = 0
        else:
            curr = prev

        actions.append(action_from_transition(prev, curr))
        states.append(curr)
        prev = curr

    out_df = _build_signal_frame(df.index, states, actions, m)
    return SignalOutput(
        spec=spec,
        df=out_df,
        secondary={"sma50": sma50, "sma200": sma200},
        thresholds={"buy": buy_thr, "sell": sell_thr, "exit": exit_thr},
    )


def compute_tsmom_breakout(df: pd.DataFrame) -> SignalOutput:
    """Signal 2: 55/20 Donchian Breakout + 6M TSMOM on GLD [L/F]."""
    spec = SIGNAL_SPEC_MAP["TSMOM_BREAKOUT"]
    p = SIGNAL_PARAMS[spec.id]

    close = df["gld_close"]
    high = df["gld_high"]
    low = df["gld_low"]

    # Strictly prior 55-bar high and prior 20-bar low (shifted by 1 bar)
    h55 = high.rolling(int(p["entry_high_window"])).max().shift(1)
    l20 = low.rolling(int(p["exit_low_window"])).min().shift(1)
    r126 = close / close.shift(int(p["tsmom_window"])) - 1.0
    r_thr = float(p["tsmom_threshold"])

    c_arr = close.to_numpy()
    h55_arr = h55.to_numpy()
    l20_arr = l20.to_numpy()
    r126_arr = r126.to_numpy()

    states: List[int] = []
    actions: List[str] = []
    prev = 0
    for i in range(len(df)):
        cv, h55v, l20v, r126v = c_arr[i], h55_arr[i], l20_arr[i], r126_arr[i]
        if np.isnan(cv) or np.isnan(h55v) or np.isnan(l20v) or np.isnan(r126v):
            curr = prev
        elif prev == 0:
            curr = 1 if (cv > h55v and r126v > r_thr) else 0
        else:  # prev == 1
            curr = 0 if (cv < l20v) else 1

        actions.append(action_from_transition(prev, curr))
        states.append(curr)
        prev = curr

    out_df = _build_signal_frame(df.index, states, actions, r126)
    return SignalOutput(
        spec=spec,
        df=out_df,
        secondary={"h55": h55, "l20": l20},
        thresholds={"tsmom_zero": r_thr},
    )


def compute_rsi_regime(df: pd.DataFrame) -> SignalOutput:
    """Signal 3: Wilder RSI(14) Trend Pullback on GLD [L/F]."""
    spec = SIGNAL_SPEC_MAP["RSI_REGIME"]
    p = SIGNAL_PARAMS[spec.id]

    close = df["gld_close"]
    rsi14 = compute_wilder_rsi(close, window=int(p["rsi_window"]))
    sma200 = close.rolling(int(p["sma_window"])).mean()
    sma_buf = float(p["sma_buffer"])
    buy_rsi_trend = float(p["buy_rsi_trend"])
    buy_rsi_deep = float(p["buy_rsi_deep"])
    exit_rsi = float(p["exit_rsi"])
    max_hold = int(p["max_hold_below_sma"])

    c_arr = close.to_numpy()
    rsi_arr = rsi14.to_numpy()
    s200_arr = sma200.to_numpy()

    states: List[int] = []
    actions: List[str] = []
    prev = 0
    holding_days = 0

    for i in range(len(df)):
        cv, rv, s200v = c_arr[i], rsi_arr[i], s200_arr[i]
        if np.isnan(cv) or np.isnan(rv) or np.isnan(s200v):
            curr = prev
            if curr == 1:
                holding_days += 1
        elif prev == 0:
            if (rv < buy_rsi_trend and cv > sma_buf * s200v) or (rv < buy_rsi_deep):
                curr = 1
                holding_days = 0
            else:
                curr = 0
        else:  # prev == 1
            holding_days += 1
            if (rv > exit_rsi) or (holding_days >= max_hold and cv < s200v):
                curr = 0
                holding_days = 0
            else:
                curr = 1

        actions.append(action_from_transition(prev, curr))
        states.append(curr)
        prev = curr

    out_df = _build_signal_frame(df.index, states, actions, rsi14)
    return SignalOutput(
        spec=spec,
        df=out_df,
        secondary={"sma200": sma200, "sma200_95": sma_buf * sma200},
        thresholds={
            "buy_trend": buy_rsi_trend,
            "buy_deep": buy_rsi_deep,
            "exit_overbought": exit_rsi,
        },
    )


def compute_zscore_bbands(df: pd.DataFrame) -> SignalOutput:
    """Signal 4: 20-Day Z-Score Mean-Reversion on GLD [L/S]."""
    spec = SIGNAL_SPEC_MAP["ZSCORE_BBANDS"]
    p = SIGNAL_PARAMS[spec.id]

    close = df["gld_close"]
    window = int(p["window"])
    sma20 = close.rolling(window).mean()
    std20 = close.rolling(window).std(ddof=1)
    z20 = (close - sma20) / std20.replace(0.0, np.nan)

    buy_z = float(p["buy_z"])
    sell_z = float(p["sell_z"])
    exit_z = float(p["exit_z"])
    stop_z = float(p["stop_loss_z"])

    z_arr = z20.to_numpy()
    states: List[int] = []
    actions: List[str] = []
    prev = 0

    for i in range(len(df)):
        zv = z_arr[i]
        if np.isnan(zv):
            curr = prev
        elif prev == 0:
            # Avoid entering inside the tail stop-loss region (|Z| >= 3.5) to prevent 1-bar whipsaw
            if -stop_z < zv <= buy_z:
                curr = 1
            elif sell_z <= zv < stop_z:
                curr = -1
            else:
                curr = 0
        elif prev == 1:
            if sell_z <= zv < stop_z:
                curr = -1
            elif zv >= exit_z or zv <= -stop_z:
                curr = 0
            else:
                curr = 1
        else:  # prev == -1
            if -stop_z < zv <= buy_z:
                curr = 1
            elif zv <= exit_z or zv >= stop_z:
                curr = 0
            else:
                curr = -1

        actions.append(action_from_transition(prev, curr))
        states.append(curr)
        prev = curr

    out_df = _build_signal_frame(df.index, states, actions, z20)
    return SignalOutput(
        spec=spec,
        df=out_df,
        secondary={
            "sma20": sma20,
            "upper_2s": sma20 + 2.0 * std20,
            "lower_2s": sma20 - 2.0 * std20,
        },
        thresholds={
            "buy": buy_z,
            "sell": sell_z,
            "exit": exit_z,
            "stop_low": -stop_z,
            "stop_high": stop_z,
        },
    )


def compute_usd_inverse(df: pd.DataFrame) -> SignalOutput:
    """Signal 5: US Dollar Index (DXY) Inverse Trend [L/S]."""
    spec = SIGNAL_SPEC_MAP["USD_INVERSE"]
    p = SIGNAL_PARAMS[spec.id]

    dxy = df["dxy_close"]
    sma20 = dxy.rolling(int(p["fast_window"])).mean()
    sma60 = dxy.rolling(int(p["slow_window"])).mean()
    d = (sma20 - sma60) / sma60
    roc20 = dxy / dxy.shift(int(p["roc_window"])) - 1.0

    buy_thr = float(p["buy_threshold"])
    sell_thr = float(p["sell_threshold"])
    exit_thr = float(p["exit_threshold"])

    d_arr = d.to_numpy()
    r_arr = roc20.to_numpy()

    states: List[int] = []
    actions: List[str] = []
    prev = 0
    for i in range(len(df)):
        dv, rv = d_arr[i], r_arr[i]
        if np.isnan(dv) or np.isnan(rv):
            curr = prev
        elif dv < buy_thr and rv < 0.0:
            curr = 1
        elif dv > sell_thr and rv > 0.0:
            curr = -1
        elif prev == 1 and dv >= exit_thr:
            curr = 0
        elif prev == -1 and dv <= exit_thr:
            curr = 0
        else:
            curr = prev

        actions.append(action_from_transition(prev, curr))
        states.append(curr)
        prev = curr

    out_df = _build_signal_frame(df.index, states, actions, d)
    return SignalOutput(
        spec=spec,
        df=out_df,
        secondary={"dxy": dxy, "roc20": roc20},
        thresholds={"buy": buy_thr, "sell": sell_thr, "exit": exit_thr},
    )


def compute_real_yield_proxy(df: pd.DataFrame) -> SignalOutput:
    """Signal 6: Real-Yield Tailwind combining TIP/IEF breakeven proxy & ^TNX [L/S]."""
    spec = SIGNAL_SPEC_MAP["REAL_YIELD_PROXY"]
    p = SIGNAL_PARAMS[spec.id]

    tip = df["tip_close"]
    ief = df["ief_close"]
    tnx = df["tnx_close"]

    ma_w = int(p["ma_window"])
    z_w = int(p["z_window"])
    z_min = int(p["z_min_periods"])

    ratio_b = tip / ief
    b_dev = ratio_b / ratio_b.rolling(ma_w).mean() - 1.0
    y_dev = tnx - tnx.rolling(ma_w).mean()

    z_b = (b_dev - b_dev.rolling(z_w, min_periods=z_min).mean()) / (
        b_dev.rolling(z_w, min_periods=z_min).std(ddof=1).replace(0.0, np.nan)
    )
    z_y = (y_dev - y_dev.rolling(z_w, min_periods=z_min).mean()) / (
        y_dev.rolling(z_w, min_periods=z_min).std(ddof=1).replace(0.0, np.nan)
    )
    ryt = 0.5 * z_b - 0.5 * z_y

    buy_thr = float(p["buy_threshold"])
    sell_thr = float(p["sell_threshold"])
    exit_thr = float(p["exit_threshold"])

    ryt_arr = ryt.to_numpy()
    states: List[int] = []
    actions: List[str] = []
    prev = 0
    for i in range(len(df)):
        rv = ryt_arr[i]
        if np.isnan(rv):
            curr = prev
        elif rv > buy_thr:
            curr = 1
        elif rv < sell_thr:
            curr = -1
        elif prev == 1 and rv <= exit_thr:
            curr = 0
        elif prev == -1 and rv >= exit_thr:
            curr = 0
        else:
            curr = prev

        actions.append(action_from_transition(prev, curr))
        states.append(curr)
        prev = curr

    out_df = _build_signal_frame(df.index, states, actions, ryt)
    return SignalOutput(
        spec=spec,
        df=out_df,
        secondary={"tip_ief": ratio_b, "tnx": tnx, "z_breakeven": z_b, "z_nominal_yield": z_y},
        thresholds={"buy": buy_thr, "sell": sell_thr, "exit": exit_thr},
    )


def compute_gold_spx_rs(df: pd.DataFrame) -> SignalOutput:
    """Signal 7: Gold vs. S&P 500 Relative Strength (GLD/SPY 20/100 MA) [L/S]."""
    spec = SIGNAL_SPEC_MAP["GOLD_SPX_RS"]
    p = SIGNAL_PARAMS[spec.id]

    rs_ratio = df["gld_close"] / df["spy_close"]
    sma20 = rs_ratio.rolling(int(p["fast_window"])).mean()
    sma100 = rs_ratio.rolling(int(p["slow_window"])).mean()
    rs_spread = (sma20 - sma100) / sma100

    buy_thr = float(p["buy_threshold"])
    sell_thr = float(p["sell_threshold"])
    exit_thr = float(p["exit_threshold"])

    rs_arr = rs_spread.to_numpy()
    states: List[int] = []
    actions: List[str] = []
    prev = 0
    for i in range(len(df)):
        rv = rs_arr[i]
        if np.isnan(rv):
            curr = prev
        elif rv > buy_thr:
            curr = 1
        elif rv < sell_thr:
            curr = -1
        elif prev == 1 and rv <= exit_thr:
            curr = 0
        elif prev == -1 and rv >= exit_thr:
            curr = 0
        else:
            curr = prev

        actions.append(action_from_transition(prev, curr))
        states.append(curr)
        prev = curr

    out_df = _build_signal_frame(df.index, states, actions, rs_spread)
    return SignalOutput(
        spec=spec,
        df=out_df,
        secondary={"gld_spy": rs_ratio},
        thresholds={"buy": buy_thr, "sell": sell_thr, "exit": exit_thr},
    )


def compute_safe_haven_stress(df: pd.DataFrame) -> SignalOutput:
    """Signal 8: VIX & Gold/Silver Ratio Safe-Haven Stress Regime [L/F]."""
    spec = SIGNAL_SPEC_MAP["SAFE_HAVEN_STRESS"]
    p = SIGNAL_PARAMS[spec.id]

    vix = df["vix_close"]
    vix_sma20 = vix.rolling(int(p["vix_ma_window"])).mean()
    gld = df["gld_close"]
    slv = df["slv_close"]
    gsr = gld / slv
    gsr_w = int(p["gsr_z_window"])
    z_gsr = (gsr - gsr.rolling(gsr_w).mean()) / gsr.rolling(gsr_w).std(ddof=1).replace(0.0, np.nan)
    gld_sma50 = gld.rolling(int(p["gld_ma_window"])).mean()

    vix_high = float(p["vix_high_trigger"])
    vix_mid = float(p["vix_mid_trigger"])
    gsr_z_trig = float(p["gsr_z_trigger"])
    vix_calm = float(p["vix_calm_exit"])
    gsr_z_calm = float(p["gsr_z_calm_exit"])
    vix_cap = float(p["vix_trend_exit_cap"])

    v_arr = vix.to_numpy()
    vs_arr = vix_sma20.to_numpy()
    zg_arr = z_gsr.to_numpy()
    g_arr = gld.to_numpy()
    gs_arr = gld_sma50.to_numpy()

    states: List[int] = []
    actions: List[str] = []
    prev = 0
    for i in range(len(df)):
        vv, vsv, zgv, gv, gsv = v_arr[i], vs_arr[i], zg_arr[i], g_arr[i], gs_arr[i]
        if np.isnan(vv) or np.isnan(vsv) or np.isnan(zgv) or np.isnan(gv) or np.isnan(gsv):
            curr = prev
        elif prev == 0:
            cond1 = vv > vix_high and vv > vsv
            cond2 = vv > vix_mid and zgv > gsr_z_trig and gv > gsv
            curr = 1 if (cond1 or cond2) else 0
        else:  # prev == 1
            exit1 = vv < vix_calm and zgv < gsr_z_calm
            exit2 = gv < gsv and vv < vix_cap
            curr = 0 if (exit1 or exit2) else 1

        actions.append(action_from_transition(prev, curr))
        states.append(curr)
        prev = curr

    out_df = _build_signal_frame(df.index, states, actions, vix)
    return SignalOutput(
        spec=spec,
        df=out_df,
        secondary={"vix_sma20": vix_sma20, "gsr": gsr, "z_gsr": z_gsr, "gld_sma50": gld_sma50},
        thresholds={"vix_high": vix_high, "vix_mid": vix_mid, "vix_cap": vix_cap},
    )


def map_composite_score(score: float) -> Tuple[str, float, int, str]:
    """Map composite score C_t in [-1, +1] to (tier, target_weight, regime, stance_label)."""
    if score >= 0.375:
        return ("Strong Overweight", 1.00, 1, "LONG")
    if score >= 0.125:
        return ("Overweight", 0.50, 1, "LONG")
    if score > -0.125:
        return ("Neutral", 0.00, 0, "FLAT")
    if score > -0.375:
        return ("Underweight", -0.25, -1, "SHORT")
    return ("Strong Underweight", -0.50, -1, "SHORT")


def compute_composite_signal(
    signal_outputs: Dict[str, SignalOutput],
) -> CompositeOutput:
    """Aggregate the 8 orthogonal signals into the Composite Gold TAA Score and regime."""
    ordered_ids = [spec.id for spec in SIGNAL_SPECS]
    state_df = pd.DataFrame({sid: signal_outputs[sid].df["state"] for sid in ordered_ids})

    score = state_df.mean(axis=1)
    bullish = (state_df == 1).sum(axis=1).astype("int64")
    neutral = (state_df == 0).sum(axis=1).astype("int64")
    bearish = (state_df == -1).sum(axis=1).astype("int64")

    tiers: List[str] = []
    weights: List[float] = []
    regimes: List[int] = []
    stances: List[str] = []
    actions: List[str] = []

    prev_regime = 0
    for val in score.to_numpy():
        tier, weight, regime, stance = map_composite_score(float(val))
        tiers.append(tier)
        weights.append(weight)
        regimes.append(regime)
        stances.append(stance)
        actions.append(action_from_transition(prev_regime, regime))
        prev_regime = regime

    comp_df = pd.DataFrame(
        {
            "score": score.astype("float64"),
            "tier": pd.Series(tiers, index=state_df.index, dtype="object"),
            "weight": pd.Series(weights, index=state_df.index, dtype="float64"),
            "regime": pd.Series(regimes, index=state_df.index, dtype="int64"),
            "stance_label": pd.Series(stances, index=state_df.index, dtype="object"),
            "action": pd.Series(actions, index=state_df.index, dtype="object"),
            "bullish_count": bullish,
            "neutral_count": neutral,
            "bearish_count": bearish,
        },
        index=state_df.index,
    )
    return CompositeOutput(df=comp_df)


def compute_all_signals(df: pd.DataFrame) -> Tuple[Dict[str, SignalOutput], CompositeOutput]:
    """Compute all 8 orthogonal Gold TAA signals and the Composite Gold TAA Score."""
    computations = [
        compute_trend_ma_cross,
        compute_tsmom_breakout,
        compute_rsi_regime,
        compute_zscore_bbands,
        compute_usd_inverse,
        compute_real_yield_proxy,
        compute_gold_spx_rs,
        compute_safe_haven_stress,
    ]
    signal_outputs: Dict[str, SignalOutput] = {}
    for fn in computations:
        out = fn(df)
        signal_outputs[out.spec.id] = out

    composite = compute_composite_signal(signal_outputs)
    return signal_outputs, composite
