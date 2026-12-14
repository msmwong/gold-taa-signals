"""Tests for causal backtesting, 5 bps cost reconciliation, metric sanity, and JSON payload integrity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gold_taa.alerts import dispatch_alert
from gold_taa.backtest import (
    BacktestResult,
    classify_oos_stability,
    compute_is_oos_split_validation,
    compute_walk_forward_validation,
    project_boxed_simplex,
    run_full_backtest_pipeline,
    run_strategy_backtest,
    run_walk_forward_backtest,
)
from gold_taa.config import (
    DASHBOARD_PAYLOAD_PATH,
    INITIAL_CAPITAL,
    SIGNAL_SPECS,
    TX_COST_ONE_WAY,
    WARMUP_TRADING_DAYS,
    WF_MIN_TRAIN_DAYS,
    WF_SHRINKAGE_EW,
    WF_WEIGHT_CAP,
    WF_WEIGHT_FLOOR,
)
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


def test_boxed_simplex_and_walk_forward_weight_edge_cases() -> None:
    """Verify boxed-simplex projection bounds, sum=1, all-negative Sharpes, and single extreme Sharpe."""
    rng = np.random.default_rng(2026)
    for _ in range(25):
        raw = rng.uniform(-0.5, 1.5, size=8)
        w = project_boxed_simplex(raw, floor=WF_WEIGHT_FLOOR, cap=WF_WEIGHT_CAP)
        assert w.shape == (8,)
        assert np.sum(w) == pytest.approx(1.0, abs=1e-12)
        assert np.all(w >= WF_WEIGHT_FLOOR - 1e-12)
        assert np.all(w <= WF_WEIGHT_CAP + 1e-12)

    # Edge case 1: All-negative training Sharpes -> exact [0.125] * 8
    neg_sharpes = np.array([-0.8, -0.5, -0.3, -1.2, -0.1, -0.05, -0.4, -2.0])
    pos = np.maximum(neg_sharpes, 0.0)
    p = pos / pos.sum() if pos.sum() > 0 else np.full(8, 0.125)
    raw_neg = WF_SHRINKAGE_EW * 0.125 + (1.0 - WF_SHRINKAGE_EW) * p
    w_neg = project_boxed_simplex(raw_neg, floor=WF_WEIGHT_FLOOR, cap=WF_WEIGHT_CAP)
    np.testing.assert_allclose(w_neg, np.full(8, 0.125), atol=1e-12, rtol=0.0)

    # Edge case 2: 1 extreme Sharpe (+5.0) + 7 non-positive -> top capped at 0.25, remaining 7 equal 0.75/7
    ext_sharpes = np.array([5.0, 0.0, -0.2, -0.5, 0.0, -1.0, -0.3, -0.1])
    pos_ext = np.maximum(ext_sharpes, 0.0)
    p_ext = pos_ext / pos_ext.sum()
    raw_ext = WF_SHRINKAGE_EW * 0.125 + (1.0 - WF_SHRINKAGE_EW) * p_ext
    w_ext = project_boxed_simplex(raw_ext, floor=WF_WEIGHT_FLOOR, cap=WF_WEIGHT_CAP)
    expected_ext = np.array([0.25] + [0.75 / 7.0] * 7)
    np.testing.assert_allclose(w_ext, expected_ext, atol=1e-12, rtol=0.0)

    # End-to-end check inside run_walk_forward_backtest for both edge cases
    df = make_synthetic_market(n_bars=600, seed=99)
    sig_outputs, composite = compute_all_signals(df)
    eval_market = df.iloc[WARMUP_TRADING_DAYS:].copy()
    dates = eval_market.index
    n_eval = len(dates)

    def _mock_result(sid: str, r_arr: np.ndarray) -> BacktestResult:
        eq = INITIAL_CAPITAL * np.cumprod(1.0 + r_arr)
        dd = (eq / np.maximum.accumulate(eq) - 1.0) * 100.0
        daily = pd.DataFrame(
            {
                "weight": np.ones(n_eval),
                "regime": np.ones(n_eval, dtype="int64"),
                "action": ["HOLD"] * n_eval,
                "r_gross": r_arr,
                "turnover": np.zeros(n_eval),
                "cost": np.zeros(n_eval),
                "r_net": r_arr,
                "equity": eq,
                "drawdown_pct": dd,
            },
            index=dates,
        )
        return BacktestResult(
            strategy_id=sid,
            name=sid,
            daily=daily,
            metrics={},
            completed_trades=[],
            open_trade=None,
            monthly_returns={},
        )

    # All-negative returns stream (oscillating negative drift so std > 0 and mean < 0)
    osc = np.where(np.arange(n_eval) % 2 == 0, -0.004, -0.001)
    osc[0] = 0.0
    neg_results = {spec.id: _mock_result(spec.id, osc) for spec in SIGNAL_SPECS}
    wf_neg = run_walk_forward_backtest(
        eval_market=eval_market,
        signal_outputs=sig_outputs,
        composite=composite,
        results=neg_results,
        min_train_days=120,
    )
    assert wf_neg.payload["available"] is True
    first_year = wf_neg.payload["annual_weights"][0]["year"]
    np.testing.assert_allclose(wf_neg.raw_annual_weights[first_year], np.full(8, 0.125), atol=1e-12)

    # Single strong positive Sharpe signal + 7 negative Sharpe signals
    pos_stream = np.where(np.arange(n_eval) % 2 == 0, 0.008, 0.002)
    pos_stream[0] = 0.0
    ext_results = {
        spec.id: _mock_result(spec.id, pos_stream if i == 0 else osc)
        for i, spec in enumerate(SIGNAL_SPECS)
    }
    wf_ext = run_walk_forward_backtest(
        eval_market=eval_market,
        signal_outputs=sig_outputs,
        composite=composite,
        results=ext_results,
        min_train_days=120,
    )
    first_year_ext = wf_ext.payload["annual_weights"][0]["year"]
    np.testing.assert_allclose(
        wf_ext.raw_annual_weights[first_year_ext], expected_ext, atol=1e-12
    )


def test_split_70_30_continuity_trades_and_stability_branches(tmp_path: Path) -> None:
    """Verify exact IS*OOS return continuity, trade partitioning, benchmark hit_rate=None, and all 4 stability classes."""
    df = make_synthetic_market(n_bars=750, seed=42)
    ds = MarketDataset(frame=df, quality={})
    sig, comp = compute_all_signals(df)
    payload, results = run_full_backtest_pipeline(ds, sig, comp, output_path=tmp_path / "split.json")

    split = payload["validation"]["split_70_30"]
    assert split["is_ratio"] == 0.7
    assert split["oos_ratio"] == 0.3
    n_eval = payload["meta"]["eval_bars"]
    assert split["split_idx"] == int(0.70 * n_eval)
    assert split["is_bars"] + split["oos_bars"] == n_eval

    scorecard = split["scorecard"]
    expected_ids = [spec.id for spec in SIGNAL_SPECS] + ["COMPOSITE", "GLD_BH"]
    assert [row["id"] for row in scorecard] == expected_ids
    assert [row["category"] for row in scorecard] == ["signal"] * 8 + ["composite", "benchmark"]
    assert scorecard[-2]["pillar"] is None and scorecard[-2]["mandate"] == "L/S"
    assert scorecard[-1]["pillar"] is None and scorecard[-1]["mandate"] == "L/O"

    # Benchmark hit rates must be None
    bh_row = scorecard[-1]
    assert bh_row["is_hit_rate_pct"] is None
    assert bh_row["oos_hit_rate_pct"] is None

    # Exact continuity: (1 + is_ret) * (1 + oos_ret) == (1 + full_ret) and trade count sum
    split_idx = split["split_idx"]
    for row in scorecard:
        sid = row["id"]
        bt = results[sid]
        r_net = bt.daily["r_net"].to_numpy(dtype="float64")
        is_factor = float(np.prod(1.0 + r_net[:split_idx]))
        oos_factor = float(np.prod(1.0 + r_net[split_idx:]))
        full_factor = float(bt.daily["equity"].iloc[-1] / INITIAL_CAPITAL)
        assert is_factor * oos_factor == pytest.approx(full_factor, rel=1e-12, abs=1e-12)

        # Also check rounded scorecard values reconcile within rounding tolerance
        sc_is_factor = 1.0 + row["is_total_return_pct"] / 100.0
        sc_oos_factor = 1.0 + row["oos_total_return_pct"] / 100.0
        sc_full_factor = 1.0 + bt.metrics["total_return_pct"] / 100.0
        assert sc_is_factor * sc_oos_factor == pytest.approx(sc_full_factor, abs=5e-4)

        assert row["is_trades"] + row["oos_trades"] == len(bt.completed_trades)

    # Summary counts sum to 8 signals
    summary = split["summary"]
    assert summary["signal_count"] == 8
    assert (
        summary["robust_count"]
        + summary["improved_oos_count"]
        + summary["mild_decay_count"]
        + summary["breakdown_count"]
        == 8
    )

    # Verify all 4 stability branches & exact boundary conditions
    # 1. Improved OOS: S_oos > 0 and (S_oos - S_is) >= 0.15
    assert classify_oos_stability(0.10, 0.25) == "Improved OOS"  # exact +0.15 boundary
    assert classify_oos_stability(-0.20, 0.05) == "Improved OOS"  # negative IS -> positive OOS (+0.25)
    assert classify_oos_stability(-0.50, 0.0) == "Regime Breakdown"  # S_oos == 0.0 fails Improved OOS

    # 2. Regime Breakdown: S_oos <= 0 or (delta < -0.50 and S_oos < 0.30)
    assert classify_oos_stability(0.40, 0.0) == "Regime Breakdown"
    assert classify_oos_stability(0.40, -0.05) == "Regime Breakdown"
    assert classify_oos_stability(0.90, 0.25) == "Regime Breakdown"  # delta=-0.65 < -0.50 & S_oos=0.25 < 0.30
    assert classify_oos_stability(0.80, 0.30) == "Mild Decay"  # boundary S_oos == 0.30 & delta == -0.50 -> NOT Breakdown
    assert classify_oos_stability(1.20, 0.40) == "Mild Decay"  # delta=-0.80 < -0.50 but S_oos=0.40 >= 0.30 -> NOT Breakdown

    # 3. Robust: delta >= -0.15 or (S_is > 0 and S_oos / S_is >= 0.75)
    assert classify_oos_stability(0.50, 0.40) == "Robust"  # delta = -0.10 >= -0.15
    assert classify_oos_stability(0.25, 0.125) == "Robust"  # delta = -0.125 >= -0.15 (ratio 0.50)
    assert classify_oos_stability(1.00, 0.75) == "Robust"  # delta = -0.25 < -0.15, exact ratio 0.75 >= 0.75
    assert classify_oos_stability(0.50, 0.375) == "Robust"  # exact binary ratio 0.75

    # 4. Mild Decay: remaining cases
    assert classify_oos_stability(0.80, 0.40) == "Mild Decay"  # delta=-0.40, ratio=0.50
    assert classify_oos_stability(0.50, 0.30) == "Mild Decay"  # delta=-0.20, ratio=0.60


def test_walk_forward_zero_lookahead_truncation_and_post_rebalance_perturbation() -> None:
    """Walk-Forward MUST have zero look-ahead under both end-truncation and post-rebalance price perturbation."""
    # Multi-year synthetic dataset starting 2015-01-02 (10+ years, >2,500 bars -> exercises full 1,260-day WF window)
    df_base = make_synthetic_market(n_bars=2600, seed=314)
    df_base.index = pd.bdate_range("2015-01-02", periods=len(df_base))

    def _run_wf(frame: pd.DataFrame, min_train: int = WF_MIN_TRAIN_DAYS):
        ds = MarketDataset(frame=frame, quality={})
        sig, comp = compute_all_signals(frame)
        _, res = run_full_backtest_pipeline(ds, sig, comp, output_path=None, wf_min_train_days=min_train)
        eval_m = frame.iloc[WARMUP_TRADING_DAYS:].copy()
        wf = run_walk_forward_backtest(
            eval_market=eval_m,
            signal_outputs=sig,
            composite=comp,
            results=res,
            min_train_days=min_train,
        )
        return wf

    # 1. End-Truncation Test: full dataset vs truncated at mid-2023 (2023-06-30)
    trunc_df = df_base.loc[: "2023-06-30"].copy()
    wf_full = _run_wf(df_base)
    wf_trunc = _run_wf(trunc_df)

    assert wf_full.payload["available"] is True
    assert wf_trunc.payload["available"] is True
    assert wf_full.payload["start_date"] == wf_trunc.payload["start_date"]

    # Overlapping annual weights must match to atol=1e-12
    overlap_years = sorted(set(wf_full.raw_annual_weights) & set(wf_trunc.raw_annual_weights))
    assert len(overlap_years) >= 3
    for yr in overlap_years:
        np.testing.assert_allclose(
            wf_full.raw_annual_weights[yr],
            wf_trunc.raw_annual_weights[yr],
            atol=1e-12,
            rtol=0.0,
        )

    # Overlapping daily WF scores, weights, equity, and drawdowns must match to atol=1e-12
    assert wf_full.wf_daily_signal is not None and wf_trunc.wf_daily_signal is not None
    assert wf_full.wf_result is not None and wf_trunc.wf_result is not None
    overlap_idx = wf_trunc.wf_daily_signal.index

    np.testing.assert_allclose(
        wf_full.wf_daily_signal.loc[overlap_idx, "score"].to_numpy(),
        wf_trunc.wf_daily_signal.loc[overlap_idx, "score"].to_numpy(),
        atol=1e-12,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        wf_full.wf_daily_signal.loc[overlap_idx, "weight"].to_numpy(),
        wf_trunc.wf_daily_signal.loc[overlap_idx, "weight"].to_numpy(),
        atol=1e-12,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        wf_full.wf_result.daily.loc[overlap_idx, "equity"].to_numpy(),
        wf_trunc.wf_result.daily.loc[overlap_idx, "equity"].to_numpy(),
        atol=1e-12,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        wf_full.wf_result.daily.loc[overlap_idx, "drawdown_pct"].to_numpy(),
        wf_trunc.wf_result.daily.loc[overlap_idx, "drawdown_pct"].to_numpy(),
        atol=1e-12,
        rtol=0.0,
    )

    # 2. Post-Rebalance Perturbation Test: modifying prices on t >= t_reb MUST NOT change alpha(t_reb)
    target_reb = wf_full.payload["annual_weights"][1]  # second rebalance year
    reb_date = pd.Timestamp(target_reb["rebalance_date"])
    reb_year = int(target_reb["year"])

    perturbed_df = df_base.copy()
    mask = perturbed_df.index >= reb_date
    for col in ("gld_open", "gld_high", "gld_low", "gld_close", "gld_raw_close", "gc_f_close"):
        perturbed_df.loc[mask, col] = perturbed_df.loc[mask, col] * 1.45
    perturbed_df.loc[mask, "dxy_close"] = perturbed_df.loc[mask, "dxy_close"] * 0.70
    perturbed_df.loc[mask, "vix_close"] = 48.0
    perturbed_df["gld_return"] = perturbed_df["gld_close"].pct_change()

    wf_pert = _run_wf(perturbed_df)
    for yr in sorted(wf_full.raw_annual_weights):
        if yr <= reb_year:
            np.testing.assert_allclose(
                wf_full.raw_annual_weights[yr],
                wf_pert.raw_annual_weights[yr],
                atol=1e-12,
                rtol=0.0,
            )


@pytest.mark.skipif(not DASHBOARD_PAYLOAD_PATH.exists(), reason="Live dashboard_payload.json not generated yet")
def test_live_validation_payload_schema_size_and_mid_2023_wf_causality() -> None:
    """Validate live payload['validation'] schema, <1.35 MB size budget, and mid-2023 WF causality on 15Y data."""
    size_bytes = DASHBOARD_PAYLOAD_PATH.stat().st_size
    assert size_bytes < 1_350_000, f"dashboard_payload.json is {size_bytes} bytes (>= 1,350,000 byte limit)"

    raw = DASHBOARD_PAYLOAD_PATH.read_text(encoding="utf-8")
    assert "NaN" not in raw and "Infinity" not in raw
    payload = json.loads(raw)

    assert "validation" in payload
    val = payload["validation"]
    assert "split_70_30" in val and "walk_forward" in val

    split = val["split_70_30"]
    assert len(split["scorecard"]) == 10
    assert split["is_bars"] + split["oos_bars"] == len(payload["dates"])

    wf = val["walk_forward"]
    assert wf["available"] is True
    assert wf["oos_bars"] == len(payload["dates"]) - wf["start_idx"]
    assert wf["initial_train_bars"] == wf["start_idx"]
    assert wf["initial_train_bars"] >= WF_MIN_TRAIN_DAYS
    assert wf["current_snapshot"]["live_alerts_source"] == "COMPOSITE"

    # Curves must have exact length oos_bars and NO duplicated date array
    curves = wf["curves"]
    assert "dates" not in curves
    for key in ("wf_equity", "wf_drawdown", "ew_equity", "ew_drawdown", "bh_equity", "bh_drawdown"):
        assert len(curves[key]) == wf["oos_bars"]

    # Every annual rebalance weight vector obeys [0.03, 0.25] and sums to ~1.0
    assert len(wf["annual_weights"]) == wf["rebalance_count"]
    for row in wf["annual_weights"]:
        w_vals = list(row["weights"].values())
        assert len(w_vals) == 8
        assert sum(w_vals) == pytest.approx(1.0, abs=1e-3)
        assert all(WF_WEIGHT_FLOOR - 1e-4 <= w <= WF_WEIGHT_CAP + 1e-4 for w in w_vals)

    # Strict zero-lookahead mid-2023 truncation check on real 15Y Yahoo Finance dataset
    from gold_taa.data_loader import load_market_dataset

    full_ds = load_market_dataset(force_refresh=False)
    trunc_frame = full_ds.frame.loc[: "2023-06-30"].copy()
    trunc_ds = MarketDataset(frame=trunc_frame, quality=full_ds.quality)

    sig_f, comp_f = compute_all_signals(full_ds.frame)
    sig_t, comp_t = compute_all_signals(trunc_frame)
    _, res_f = run_full_backtest_pipeline(full_ds, sig_f, comp_f, output_path=None)
    _, res_t = run_full_backtest_pipeline(trunc_ds, sig_t, comp_t, output_path=None)

    wf_f = run_walk_forward_backtest(full_ds.frame.iloc[WARMUP_TRADING_DAYS:], sig_f, comp_f, res_f)
    wf_t = run_walk_forward_backtest(trunc_frame.iloc[WARMUP_TRADING_DAYS:], sig_t, comp_t, res_t)

    assert wf_f.wf_daily_signal is not None and wf_t.wf_daily_signal is not None
    assert wf_f.wf_result is not None and wf_t.wf_result is not None

    for yr in sorted(wf_t.raw_annual_weights):
        np.testing.assert_allclose(
            wf_f.raw_annual_weights[yr],
            wf_t.raw_annual_weights[yr],
            atol=1e-12,
            rtol=0.0,
        )

    overlap = wf_t.wf_daily_signal.index
    for col in ("score", "weight"):
        np.testing.assert_allclose(
            wf_f.wf_daily_signal.loc[overlap, col].to_numpy(),
            wf_t.wf_daily_signal.loc[overlap, col].to_numpy(),
            atol=1e-12,
            rtol=0.0,
        )
    for col in ("equity", "drawdown_pct"):
        np.testing.assert_allclose(
            wf_f.wf_result.daily.loc[overlap, col].to_numpy(),
            wf_t.wf_result.daily.loc[overlap, col].to_numpy(),
            atol=1e-12,
            rtol=0.0,
        )


