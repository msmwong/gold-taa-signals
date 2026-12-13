"""Tests for all 8 orthogonal Gold TAA signals, Composite scoring, L/F integrity, and zero look-ahead."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gold_taa.config import SIGNAL_SPECS
from gold_taa.signals import (
    action_from_transition,
    compute_all_signals,
    compute_rsi_regime,
    compute_tsmom_breakout,
    compute_zscore_bbands,
    map_composite_score,
)


def make_synthetic_market(n_bars: int = 700, seed: int = 42) -> pd.DataFrame:
    """Create a realistic multi-asset synthetic DataFrame with regimes & volatility swings."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=n_bars)
    t = np.arange(n_bars, dtype="float64")

    # Regime-switching GLD price with trend + pullbacks + sharp crash
    drift = 0.0004 * np.sin(2.0 * np.pi * t / 240.0) + 0.0002
    shocks = rng.normal(0.0, 0.011, size=n_bars)
    shocks[320:326] -= 0.03  # sharp selloff to trigger oversold RSI/Z-score
    shocks[450:456] += 0.03  # sharp spike to trigger overbought Z-score
    gld_close = 150.0 * np.exp(np.cumsum(drift + shocks))
    gld_high = gld_close * (1.0 + np.abs(rng.normal(0.004, 0.003, size=n_bars)))
    gld_low = gld_close * (1.0 - np.abs(rng.normal(0.004, 0.003, size=n_bars)))

    dxy_close = 98.0 * np.exp(np.cumsum(-0.5 * drift + rng.normal(0.0, 0.005, size=n_bars)))
    tnx_close = np.clip(2.5 + np.cumsum(rng.normal(0.0, 0.05, size=n_bars)), 0.5, 6.0)
    tip_close = 110.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.004, size=n_bars)))
    ief_close = 105.0 * np.exp(np.cumsum(rng.normal(0.0, 0.005, size=n_bars)))
    spy_close = 350.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.010, size=n_bars)))
    slv_close = 20.0 * np.exp(np.cumsum(drift + rng.normal(0.0, 0.017, size=n_bars)))
    vix_close = np.clip(17.0 + 7.0 * np.sin(2.0 * np.pi * t / 130.0) + rng.normal(0.0, 2.5, size=n_bars), 10.0, 65.0)

    df = pd.DataFrame(
        {
            "gld_open": gld_close,
            "gld_high": gld_high,
            "gld_low": gld_low,
            "gld_close": gld_close,
            "gld_raw_close": gld_close,
            "gld_volume": 1_000_000.0,
            "gc_f_close": gld_close * 10.5,
            "dxy_close": dxy_close,
            "tnx_close": tnx_close,
            "tip_close": tip_close,
            "ief_close": ief_close,
            "spy_close": spy_close,
            "slv_close": slv_close,
            "vix_close": vix_close,
        },
        index=dates,
    )
    df["gld_return"] = df["gld_close"].pct_change()
    return df


def test_zero_lookahead_causality_signals() -> None:
    """Truncating the last 30 bars MUST leave all overlapping signal states & indicators bit-for-bit identical."""
    full_df = make_synthetic_market(n_bars=650, seed=123)
    trunc_df = full_df.iloc[:-30].copy()

    sig_full, comp_full = compute_all_signals(full_df)
    sig_trunc, comp_trunc = compute_all_signals(trunc_df)

    overlap = trunc_df.index
    for spec in SIGNAL_SPECS:
        f_df = sig_full[spec.id].df.loc[overlap]
        t_df = sig_trunc[spec.id].df.loc[overlap]
        pd.testing.assert_series_equal(f_df["state"], t_df["state"], check_names=False)
        pd.testing.assert_series_equal(f_df["action"], t_df["action"], check_names=False)
        pd.testing.assert_series_equal(f_df["indicator_value"], t_df["indicator_value"], check_names=False)

    pd.testing.assert_frame_equal(comp_full.df.loc[overlap], comp_trunc.df.loc[overlap])


def test_long_flat_signals_never_emit_short_or_sell() -> None:
    """L/F signals MUST never emit state == -1 or action == SELL even in severe downtrends."""
    df = make_synthetic_market(n_bars=600, seed=7)
    # Force a severe bear market in GLD
    df["gld_close"] = df["gld_close"] * np.linspace(1.0, 0.4, len(df))
    df["gld_high"] = df["gld_close"] * 1.01
    df["gld_low"] = df["gld_close"] * 0.99

    signals, _ = compute_all_signals(df)
    lf_ids = [spec.id for spec in SIGNAL_SPECS if spec.mandate == "L/F"]
    assert set(lf_ids) == {"TSMOM_BREAKOUT", "RSI_REGIME", "SAFE_HAVEN_STRESS"}

    for sid in lf_ids:
        s_df = signals[sid].df
        assert set(s_df["state"].unique()).issubset({0, 1}), f"{sid} emitted invalid state"
        assert "SELL" not in set(s_df["action"].unique()), f"{sid} emitted SELL"


def test_action_contract_every_bar() -> None:
    """Verify exact state-transition -> action contract across all 8 signals and Composite."""
    df = make_synthetic_market(n_bars=600, seed=99)
    signals, composite = compute_all_signals(df)

    for sid, out in signals.items():
        states = out.df["state"].to_numpy()
        actions = out.df["action"].to_numpy()
        prev = 0
        for i in range(len(states)):
            expected = action_from_transition(prev, int(states[i]))
            assert actions[i] == expected, f"{sid} bar {i}: {prev}->{states[i]} expected {expected}, got {actions[i]}"
            prev = int(states[i])

    regimes = composite.df["regime"].to_numpy()
    actions = composite.df["action"].to_numpy()
    prev_r = 0
    for i in range(len(regimes)):
        expected = action_from_transition(prev_r, int(regimes[i]))
        assert actions[i] == expected
        prev_r = int(regimes[i])


def test_donchian_uses_strictly_prior_highs_and_lows() -> None:
    """TSMOM_BREAKOUT must compare Close_t against shifted H55 (prior 55 bars), not current high."""
    df = make_synthetic_market(n_bars=220, seed=5)
    # Step size 1.0 > 0.5 high offset so Close_t strictly exceeds prior bar High_{t-1}
    prices = 100.0 + np.arange(len(df), dtype="float64")
    df["gld_close"] = prices
    df["gld_high"] = prices + 0.5
    df["gld_low"] = prices - 0.5

    out = compute_tsmom_breakout(df)
    # On bar 150, Close_150 (250.0) > High_149 (249.5) AND r126 > 0 -> must be LONG (+1)
    assert out.df["state"].iloc[150] == 1
    # Verify H55 at index i equals max(high[i-55 : i]) strictly excluding index i
    expected_h55_150 = df["gld_high"].iloc[95:150].max()
    assert out.secondary["h55"].iloc[150] == pytest.approx(expected_h55_150)
    assert out.secondary["h55"].iloc[150] < df["gld_high"].iloc[150]


def test_zscore_stop_loss_and_mean_reversion() -> None:
    """Verify ZSCORE_BBANDS enters at <= -2.0, exits at >= 0 or <= -3.5 without whipsaw re-entry."""
    df = make_synthetic_market(n_bars=100, seed=1)
    # Stable oscillation around 100 for 30 bars
    base = np.array([100.0 + (0.5 if i % 2 == 0 else -0.5) for i in range(100)])
    # Drop to trigger Z between -2.0 and -3.5 on bar 35
    base[35] = 98.4
    # Rebound to mean on bar 36 -> exit
    base[36] = 100.0
    # Extreme crash on bar 60 (Z < -3.5) -> must NOT enter inside stop band
    base[60] = 90.0
    df["gld_close"] = base

    out = compute_zscore_bbands(df)
    z35 = out.df["indicator_value"].iloc[35]
    assert -3.5 < z35 <= -2.0
    assert out.df["state"].iloc[35] == 1
    assert out.df["action"].iloc[35] == "BUY"
    assert out.df["state"].iloc[36] == 0
    assert out.df["action"].iloc[36] == "EXIT"

    z60 = out.df["indicator_value"].iloc[60]
    assert z60 <= -3.5
    assert out.df["state"].iloc[60] == 0


def test_rsi_40day_time_stop_below_sma200() -> None:
    """RSI_REGIME exits after 40 holding days if Close < SMA200 even if RSI never exceeds 70."""
    df = make_synthetic_market(n_bars=300, seed=11)
    prices = np.full(300, 200.0)
    # Sharp drop from bar 210..215 to push RSI < 25 and Close < SMA200
    prices[210:216] = [195.0, 188.0, 180.0, 172.0, 165.0, 160.0]
    # Flat depressed price below SMA200 for 60 bars (RSI stabilizes near 50, never > 70)
    prices[216:] = 160.0
    df["gld_close"] = prices

    out = compute_rsi_regime(df)
    buys = out.df[out.df["action"] == "BUY"]
    exits = out.df[out.df["action"] == "EXIT"]
    assert not buys.empty
    assert not exits.empty
    buy_pos = df.index.get_loc(buys.index[0])
    exit_pos = df.index.get_loc(exits.index[0])
    assert exit_pos - buy_pos == 40


def test_composite_score_exact_tier_boundaries() -> None:
    """Verify exact tier boundaries for all 1/8 score increments."""
    assert map_composite_score(1.000) == ("Strong Overweight", 1.00, 1, "LONG")
    assert map_composite_score(0.375) == ("Strong Overweight", 1.00, 1, "LONG")
    assert map_composite_score(0.250) == ("Overweight", 0.50, 1, "LONG")
    assert map_composite_score(0.125) == ("Overweight", 0.50, 1, "LONG")
    assert map_composite_score(0.000) == ("Neutral", 0.00, 0, "FLAT")
    assert map_composite_score(-0.125) == ("Underweight", -0.25, -1, "SHORT")
    assert map_composite_score(-0.250) == ("Underweight", -0.25, -1, "SHORT")
    assert map_composite_score(-0.375) == ("Strong Underweight", -0.50, -1, "SHORT")
    assert map_composite_score(-1.000) == ("Strong Underweight", -0.50, -1, "SHORT")
