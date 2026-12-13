"""Command-line interface for running the Gold TAA Signals pipeline, weekly digest, and alerts."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from gold_taa.alerts import VALID_MODES, dispatch_signal_alert, dispatch_weekly_digest
from gold_taa.backtest import run_full_backtest_pipeline
from gold_taa.config import (
    DASHBOARD_HTML_PATH,
    DASHBOARD_PAYLOAD_PATH,
    DEFAULT_RECIPIENT_EMAIL,
    RAW_DATA_DIR,
)
from gold_taa.data_loader import load_market_dataset
from gold_taa.signals import compute_all_signals

logger = logging.getLogger(__name__)


def format_summary_table(payload: Dict[str, Any]) -> str:
    """Format a compact console scorecard table of all 8 signals, Composite, and GLD B&H."""
    header = (
        f"{'Strategy':<20} {'Mandate':<7} {'Stance':<8} {'Action':<6} "
        f"{'Hit%':>6} {'CAGR%':>7} {'Sharpe':>6} {'MaxDD%':>7} {'Trades':>6} {'Last Signal':<11}"
    )
    sep = "-" * len(header)
    lines: List[str] = [
        f"Gold TAA Signals Scorecard | Eval: {payload['meta']['eval_start_date']} .. {payload['meta']['eval_end_date']} ({payload['meta']['eval_bars']} bars) | TxCost: {payload['meta']['tx_cost_bps_one_way']} bps",
        sep,
        header,
        sep,
    ]

    for sig in payload["signals"]:
        m = sig["metrics"]
        lines.append(
            f"{sig['id']:<20} {sig['mandate']:<7} {m['current_stance_label']:<8} {m['current_action']:<6} "
            f"{m['hit_rate_pct']:>6.2f} {m['cagr_pct']:>7.2f} {m['sharpe_ratio']:>6.2f} "
            f"{m['max_drawdown_pct']:>7.2f} {m['total_completed_trades']:>6d} {str(m['last_signal_date'] or '-'):<11}"
        )

    lines.append(sep)
    cm = payload["composite"]["metrics"]
    lines.append(
        f"{'COMPOSITE':<20} {'TAA':<7} {cm['current_stance_label']:<8} {cm['current_action']:<6} "
        f"{cm['hit_rate_pct']:>6.2f} {cm['cagr_pct']:>7.2f} {cm['sharpe_ratio']:>6.2f} "
        f"{cm['max_drawdown_pct']:>7.2f} {cm['total_completed_trades']:>6d} {str(cm['last_signal_date'] or '-'):<11}"
    )
    bm = payload["benchmark"]["metrics"]
    lines.append(
        f"{'GLD_BUY_HOLD':<20} {'BENCH':<7} {bm['current_stance_label']:<8} {'BENCH':<6} "
        f"{'  -':>6} {bm['cagr_pct']:>7.2f} {bm['sharpe_ratio']:>6.2f} "
        f"{bm['max_drawdown_pct']:>7.2f} {'  -':>6} {'-':<11}"
    )
    lines.append(sep)
    comp = payload["composite"]
    lines.append(
        f"Composite Score: {comp['score']:+.3f} ({comp['tier']}, Target Weight: {comp['weight']:+.2f}, "
        f"Breadth: {comp['bullish_count']}L/{comp['neutral_count']}F/{comp['bearish_count']}S)"
    )
    return "\n".join(lines)


def _maybe_build_dashboard() -> Optional[Path]:
    """Invoke gold_taa.dashboard_builder.build_dashboard() when available."""
    if importlib.util.find_spec("gold_taa.dashboard_builder") is None:
        return None
    mod = importlib.import_module("gold_taa.dashboard_builder")
    builder_fn = getattr(mod, "build_dashboard", None)
    if callable(builder_fn):
        result = builder_fn()
        return Path(result) if result is not None else DASHBOARD_HTML_PATH
    return None


def _run_pipeline(
    cache_dir: Path = RAW_DATA_DIR,
    force_refresh: bool = False,
    output_path: Path = DASHBOARD_PAYLOAD_PATH,
) -> Dict[str, Any]:
    dataset = load_market_dataset(cache_dir=cache_dir, force_refresh=force_refresh)
    signal_outputs, composite = compute_all_signals(dataset.frame)
    payload, _ = run_full_backtest_pipeline(
        dataset=dataset,
        signal_outputs=signal_outputs,
        composite=composite,
        output_path=output_path,
    )
    built_dash = _maybe_build_dashboard()
    if built_dash is not None:
        logger.info("Built interactive dashboard: %s", built_dash)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gold-taa",
        description="Gold Tactical Asset Allocation (TAA) quantitative signal, backtest & alert CLI",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose logging")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch", help="Fetch and cache 15Y Yahoo Finance market data")
    p_fetch.add_argument("--refresh", action="store_true", help="Force re-fetch ignoring local cache")
    p_fetch.add_argument("--cache-dir", type=Path, default=RAW_DATA_DIR, help="Raw JSON cache directory")

    p_run = sub.add_parser(
        "run",
        help="Run full data -> signals -> backtest -> dashboard_payload.json (+ dashboard HTML if available)",
    )
    p_run.add_argument("--refresh", action="store_true", help="Force refresh Yahoo Finance data")
    p_run.add_argument("--cache-dir", type=Path, default=RAW_DATA_DIR, help="Raw JSON cache directory")
    p_run.add_argument("--output", type=Path, default=DASHBOARD_PAYLOAD_PATH, help="Output JSON payload path")

    default_to = os.environ.get("ALERT_TO_EMAIL") or DEFAULT_RECIPIENT_EMAIL

    p_weekly = sub.add_parser(
        "weekly",
        help="Render & dispatch Monday 07:30 HKT Weekly Digest email (email_weekly.html)",
    )
    p_weekly.add_argument("--mode", choices=VALID_MODES, default="dry-run", help="Dispatch mode")
    p_weekly.add_argument("--to", default=default_to, help="Recipient email address")
    p_weekly.add_argument("--force", action="store_true", help="Bypass same-day deduplication")
    p_weekly.add_argument("--refresh", action="store_true", help="Refresh market data before rendering")
    p_weekly.add_argument("--payload", type=Path, default=DASHBOARD_PAYLOAD_PATH, help="Input dashboard_payload.json")
    p_weekly.add_argument("--dashboard", type=Path, default=DASHBOARD_HTML_PATH, help="Dashboard HTML attachment path")

    p_alert = sub.add_parser(
        "alert",
        help="Check BUY/SELL/EXIT signal transitions & dispatch event-driven alert (email_alert.html)",
    )
    p_alert.add_argument("--mode", choices=VALID_MODES, default="dry-run", help="Dispatch mode")
    p_alert.add_argument("--to", default=default_to, help="Recipient email address")
    p_alert.add_argument("--force", action="store_true", help="Bypass deduplication / trigger checks")
    p_alert.add_argument("--refresh", action="store_true", help="Refresh market data before checking alerts")
    p_alert.add_argument("--payload", type=Path, default=DASHBOARD_PAYLOAD_PATH, help="Input dashboard_payload.json")
    p_alert.add_argument("--dashboard", type=Path, default=DASHBOARD_HTML_PATH, help="Dashboard HTML attachment path")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.command == "fetch":
        dataset = load_market_dataset(cache_dir=args.cache_dir, force_refresh=args.refresh)
        print(json.dumps(dataset.quality, indent=2))
        return 0

    if args.command == "run":
        payload = _run_pipeline(
            cache_dir=args.cache_dir,
            force_refresh=args.refresh,
            output_path=args.output,
        )
        print(format_summary_table(payload))
        size_kb = args.output.stat().st_size / 1024.0
        print(f"Saved payload: {args.output} ({size_kb:.1f} KB)")
        if DASHBOARD_HTML_PATH.exists():
            dash_kb = DASHBOARD_HTML_PATH.stat().st_size / 1024.0
            print(f"Dashboard HTML: {DASHBOARD_HTML_PATH} ({dash_kb:.1f} KB)")
        return 0

    if args.command in ("weekly", "alert"):
        if args.refresh or not args.payload.exists():
            payload = _run_pipeline(force_refresh=args.refresh, output_path=args.payload)
        else:
            with args.payload.open("r", encoding="utf-8") as fh:
                payload = json.load(fh)

        if args.command == "weekly":
            res = dispatch_weekly_digest(
                payload=payload,
                recipient=args.to,
                mode=args.mode,
                force=args.force,
                dashboard_path=args.dashboard,
            )
        else:
            res = dispatch_signal_alert(
                payload=payload,
                recipient=args.to,
                mode=args.mode,
                force=args.force,
                dashboard_path=args.dashboard,
            )
        print(json.dumps(res, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
