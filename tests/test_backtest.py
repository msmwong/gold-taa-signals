"""Tests for causal backtesting, 5 bps cost reconciliation, metric sanity, and JSON payload integrity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gold_taa.alerts import dispatch_alert
from gold_taa.backtest import run_full_backtest_pipeline, run_strategy_backtest
from gold_taa.config import DASHBOARD_PAYLOAD_PATH, SIGNAL_SPECS, TX_COST_ONE_WAY
from gold_taa.data_loader import MarketDataset
from gold_taa.signals import compute_all_signals
from tests.test_signals import make_synthetic_market


def test_manual_trade_return_reconciliation_with_5bps_cost() -> None:
    """Reconcile daily equity curve and trade-level net returns by hand with exact 5 bps cost."""
    dates = pd.bdate_range("2024-01-02", periods=8)
    prices = np.array([100.0, 100.0, 105.0, 110.0, 110.0, 104.5, 99.0, 99.0])
    df = pd.DataFrame({"gld_close": prices}, index=dates)
    df["gld_return"] = df["gld_close"].pct_change().fillna(0.0)

    # Trade 1 (LONG): enter bar 1 (100), hold bar 2 (105), exit bar 3 (110)
    # Trade 2 (SHORT): enter bar 4 (110), hold bar 5 (104.5), exit bar 6 (99)
    states = pd.Series([0, 1, 1, 0, -1, -1, 0, 0], index=dates, dtype="int64")
    weights = states.astype("float64")
    actions = pd.Series(["HOLD", "BUY", "HOLD", "EXIT", "SELL", "HOLD", "EXIT", "HOLD"], index=dates)
    stances = states.map({1: "LONG", 0: "FLAT", -1: "SHORT"})

    c = TX_COST_ONE_WAY  # 0.0005
    bt = run_strategy_backtest(
        strategy_id="TEST_SIG",
        name="Test Signal",
        eval_market=df,
        weights=weights,
        regimes=states,
        actions=actions,
        stance_labels=stances,
        tx_cost=c,
        initial_capital=10_000.0,
    )

    # Hand-compute Trade 1 (LONG: 100 -> 105 -> 110)
    r2 = 105.0 / 100.0 - 1.0
    r3 = 110.0 / 105.0 - 1.0
    t1_factor = (1.0 - c) * (1.0 + r2) * (1.0 + r3 - c)

    # Hand-compute Trade 2 (SHORT: 110 -> 104.5 -> 99)
    r5 = 104.5 / 110.0 - 1.0
    r6 = 99.0 / 104.5 - 1.0
    t2_factor = (1.0 - c) * (1.0 - r5) * (1.0 - r6 - c)

    expected_final_equity = 10_000.0 * t1_factor * t2_factor

    assert bt.daily["equity"].iloc[-1] == pytest.approx(expected_final_equity, rel=1e-9)
    assert len(bt.completed_trades) == 2
    assert bt.completed_trades[0]["net_return_pct"] == pytest.approx((t1_factor - 1.0) * 100.0, abs=0.01)
    assert bt.completed_trades[1]["net_return_pct"] == pytest.approx((t2_factor - 1.0) * 100.0, abs=0.01)
    assert bt.completed_trades[0]["holding_days"] == 2
    assert bt.completed_trades[1]["holding_days"] == 2
    assert bt.metrics["winning_trades"] == 2
    assert bt.metrics["hit_rate_pct"] == 100.0


def test_direct_flip_cost_reconciliation() -> None:
    """Direct +1 -> -1 flip must charge 2x tx_cost (1x closing long + 1x opening short)."""
    dates = pd.bdate_range("2024-01-02", periods=5)
    prices = np.array([100.0, 102.0, 104.0, 100.0, 100.0])
    df = pd.DataFrame({"gld_close": prices}, index=dates)
    df["gld_return"] = df["gld_close"].pct_change().fillna(0.0)

    # Bar 0: enter +1, Bar 1: hold +1, Bar 2: flip to -1, Bar 3: exit to 0
    states = pd.Series([1, 1, -1, 0, 0], index=dates, dtype="int64")
    actions = pd.Series(["BUY", "HOLD", "SELL", "EXIT", "HOLD"], index=dates)
    stances = states.map({1: "LONG", 0: "FLAT", -1: "SHORT"})

    c = TX_COST_ONE_WAY
    bt = run_strategy_backtest(
        strategy_id="FLIP_TEST",
        name="Flip Test",
        eval_market=df,
        weights=states.astype("float64"),
        regimes=states,
        actions=actions,
        stance_labels=stances,
        tx_cost=c,
    )
    assert bt.daily["turnover"].iloc[2] == pytest.approx(2.0)
    assert bt.daily["cost"].iloc[2] == pytest.approx(2.0 * c)
    assert len(bt.completed_trades) == 2
    assert bt.completed_trades[0]["direction"] == "LONG"
    assert bt.completed_trades[1]["direction"] == "SHORT"


def test_zero_lookahead_backtest_causality(tmp_path: Path) -> None:
    """Truncating 30 days from end MUST leave overlapping daily returns & equity identical across all strategies."""
    full_df = make_synthetic_market(n_bars=650, seed=55)
    trunc_df = full_df.iloc[:-30].copy()

    ds_full = MarketDataset(frame=full_df, quality={})
    ds_trunc = MarketDataset(frame=trunc_df, quality={})

    sig_f, comp_f = compute_all_signals(full_df)
    sig_t, comp_t = compute_all_signals(trunc_df)

    _, res_f = run_full_backtest_pipeline(ds_full, sig_f, comp_f, output_path=tmp_path / "full.json")
    _, res_t = run_full_backtest_pipeline(ds_trunc, sig_t, comp_t, output_path=tmp_path / "trunc.json")

    overlap = res_t["COMPOSITE"].daily.index
    for key in [s.id for s in SIGNAL_SPECS] + ["COMPOSITE", "GLD_BH"]:
        pd.testing.assert_series_equal(
            res_f[key].daily.loc[overlap, "r_net"],
            res_t[key].daily.loc[overlap, "r_net"],
            check_names=False,
        )
        pd.testing.assert_series_equal(
            res_f[key].daily.loc[overlap, "equity"],
            res_t[key].daily.loc[overlap, "equity"],
            check_names=False,
        )


def test_json_payload_schema_no_nan_and_alert_dry_run(tmp_path: Path) -> None:
    """Validate serialized JSON schema, metric bounds, absence of NaN/Inf, and alert dry-run rendering."""
    df = make_synthetic_market(n_bars=550, seed=77)
    ds = MarketDataset(frame=df, quality={"master_bars": len(df)})
    sig, comp = compute_all_signals(df)
    out_file = tmp_path / "dashboard_payload.json"
    payload, _ = run_full_backtest_pipeline(ds, sig, comp, output_path=out_file)

    raw_text = out_file.read_text(encoding="utf-8")
    assert "NaN" not in raw_text
    assert "Infinity" not in raw_text

    reloaded = json.loads(raw_text)
    n_eval = reloaded["meta"]["eval_bars"]
    assert len(reloaded["dates"]) == n_eval
    assert len(reloaded["signals"]) == 8

    required_metrics = {
        "hit_rate_pct",
        "directional_accuracy_pct",
        "total_return_pct",
        "cagr_pct",
        "ann_vol_pct",
        "sharpe_ratio",
        "sortino_ratio",
        "max_drawdown_pct",
        "calmar_ratio",
        "profit_factor",
        "avg_win_pct",
        "avg_loss_pct",
        "avg_holding_days",
        "total_completed_trades",
        "winning_trades",
        "losing_trades",
        "time_in_market_pct",
        "current_state",
        "current_weight",
        "current_stance_label",
        "current_action",
        "last_signal_date",
        "last_signal_action",
        "days_since_last_signal",
    }

    for entry in reloaded["signals"] + [reloaded["composite"]]:
        m = entry["metrics"]
        assert required_metrics.issubset(m.keys())
        assert 0.0 <= m["hit_rate_pct"] <= 100.0
        assert m["max_drawdown_pct"] <= 0.0
        assert 0.0 <= m["time_in_market_pct"] <= 100.0
        assert m["winning_trades"] + m["losing_trades"] == m["total_completed_trades"]
        assert len(entry["equity_curve"]) == n_eval
        assert len(entry["drawdown_curve"]) == n_eval

    # Alert dry-run should render clean HTML preview without invoking Gmail CLI
    alert_res = dispatch_alert(
        payload=reloaded,
        mode="dry-run",
        state_path=tmp_path / "alert_state.json",
        preview_path=tmp_path / "preview.html",
    )
    assert alert_res["status"] == "preview_only"
    assert (tmp_path / "preview.html").exists()
    assert "GOLD TAA" in (tmp_path / "preview.html").read_text(encoding="utf-8")


@pytest.mark.skipif(not DASHBOARD_PAYLOAD_PATH.exists(), reason="Live dashboard_payload.json not generated yet")
def test_live_dashboard_payload_sanity() -> None:
    """Validate live 15Y dashboard_payload.json produced on Yahoo Finance data."""
    raw = DASHBOARD_PAYLOAD_PATH.read_text(encoding="utf-8")
    assert "NaN" not in raw and "Infinity" not in raw
    payload = json.loads(raw)

    assert payload["meta"]["warmup_bars"] == 252
    assert payload["meta"]["eval_bars"] > 3000
    assert payload["data_quality"]["eval_window_nulls"] == 0
    assert len(payload["signals"]) == 8

    for s in payload["signals"]:
        if s["mandate"] == "L/F":
            assert s["metrics"]["current_state"] in (0, 1)
            assert s["metrics"]["current_action"] != "SELL"


@pytest.mark.skipif(not DASHBOARD_PAYLOAD_PATH.exists(), reason="Live raw cache not populated yet")
def test_live_15y_zero_lookahead_causality(tmp_path: Path) -> None:
    """Run N=30 bar end-truncation causality check on actual 15Y cached Yahoo Finance market data."""
    from gold_taa.data_loader import load_market_dataset

    full_ds = load_market_dataset(force_refresh=False)
    trunc_ds = MarketDataset(frame=full_ds.frame.iloc[:-30].copy(), quality=full_ds.quality)

    sig_f, comp_f = compute_all_signals(full_ds.frame)
    sig_t, comp_t = compute_all_signals(trunc_ds.frame)

    _, res_f = run_full_backtest_pipeline(full_ds, sig_f, comp_f, output_path=tmp_path / "f.json")
    _, res_t = run_full_backtest_pipeline(trunc_ds, sig_t, comp_t, output_path=tmp_path / "t.json")

    overlap = res_t["COMPOSITE"].daily.index
    for key in [s.id for s in SIGNAL_SPECS] + ["COMPOSITE", "GLD_BH"]:
        pd.testing.assert_series_equal(
            res_f[key].daily.loc[overlap, "weight"],
            res_t[key].daily.loc[overlap, "weight"],
            check_names=False,
        )
        pd.testing.assert_series_equal(
            res_f[key].daily.loc[overlap, "r_net"],
            res_t[key].daily.loc[overlap, "r_net"],
            check_names=False,
        )
        pd.testing.assert_series_equal(
            res_f[key].daily.loc[overlap, "equity"],
            res_t[key].daily.loc[overlap, "equity"],
            check_names=False,
        )

