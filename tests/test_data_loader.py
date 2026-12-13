"""Tests for Yahoo Finance data parsing, caching, and GLD-calendar alignment."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gold_taa.data_loader import (
    build_aligned_dataset,
    fetch_yahoo_chart,
    parse_yahoo_chart_payload,
    safe_ticker_name,
)


def _ts(date_str: str, hour: int = 14) -> int:
    dt = datetime.strptime(date_str, "%Y-%m-%d").replace(hour=hour, tzinfo=timezone.utc)
    return int(dt.timestamp())


def test_parse_yahoo_dedup_null_drop_and_adj_scaling() -> None:
    payload = {
        "chart": {
            "result": [
                {
                    "timestamp": [
                        _ts("2024-01-02", 14),
                        _ts("2024-01-02", 20),  # duplicate date, should keep last
                        _ts("2024-01-03", 14),  # null close & adjclose -> drop
                        _ts("2024-01-04", 14),  # split/dividend adjustment 0.5x
                        _ts("2024-01-05", 14),  # missing adjclose -> fallback to close
                    ],
                    "indicators": {
                        "quote": [
                            {
                                "open": [100.0, 101.0, None, 200.0, 110.0],
                                "high": [102.0, 105.0, None, 220.0, 112.0],
                                "low": [99.0, 100.0, None, 190.0, 108.0],
                                "close": [101.0, 104.0, None, 200.0, 111.0],
                                "volume": [1000, 1500, None, 2000, 1200],
                            }
                        ],
                        "adjclose": [
                            {"adjclose": [101.0, 104.0, None, 100.0, None]}
                        ],
                    },
                }
            ]
        }
    }

    df, stats = parse_yahoo_chart_payload(payload, "GLD")
    assert len(df) == 3
    assert stats["dropped_null_rows"] == 1
    assert stats["dropped_duplicate_dates"] == 1

    # Duplicate kept last (104.0)
    assert df.loc[pd.Timestamp("2024-01-02"), "adj_close"] == pytest.approx(104.0)

    # Adjustment factor 100 / 200 = 0.5 scales high (220 -> 110) and low (190 -> 95)
    assert df.loc[pd.Timestamp("2024-01-04"), "adj_close"] == pytest.approx(100.0)
    assert df.loc[pd.Timestamp("2024-01-04"), "adj_high"] == pytest.approx(110.0)
    assert df.loc[pd.Timestamp("2024-01-04"), "adj_low"] == pytest.approx(95.0)

    # Fallback to close when adjclose is None
    assert df.loc[pd.Timestamp("2024-01-05"), "adj_close"] == pytest.approx(111.0)


def test_alignment_ffill_limit_and_no_backfill() -> None:
    dates = pd.bdate_range("2024-01-02", periods=10)

    def _make_df(idx: pd.DatetimeIndex, vals: list[float]) -> pd.DataFrame:
        s = pd.Series(vals, index=idx, dtype="float64")
        return pd.DataFrame(
            {
                "adj_open": s,
                "adj_high": s * 1.01,
                "adj_low": s * 0.99,
                "adj_close": s,
                "close": s,
                "volume": 1000.0,
            },
            index=idx,
        )

    gld = _make_df(dates, list(range(100, 110)))
    # DXY starts 1 day late (must NOT backfill bar 0!) and has a 2-day holiday gap (filled)
    # and a 4-day gap at end (only 3 days filled, 4th stays NaN)
    dxy_idx = pd.DatetimeIndex([dates[1], dates[4], dates[5]])
    dxy = _make_df(dxy_idx, [102.0, 103.0, 104.0])

    frames = {
        "GLD": gld,
        "GC=F": gld,
        "DX-Y.NYB": dxy,
        "^TNX": gld,
        "TIP": gld,
        "IEF": gld,
        "SPY": gld,
        "SLV": gld,
        "^VIX": gld,
    }

    ds = build_aligned_dataset(frames, ffill_limit=3)
    dxy_aligned = ds.frame["dxy_close"]

    # Leading NaN MUST remain NaN (no look-ahead backfill)
    assert np.isnan(dxy_aligned.iloc[0])
    # 2-day gap (indices 2, 3) forward-filled from index 1
    assert dxy_aligned.iloc[2] == pytest.approx(102.0)
    assert dxy_aligned.iloc[3] == pytest.approx(102.0)
    # 4-day gap after index 5: indices 6, 7, 8 filled; index 9 must remain NaN
    assert dxy_aligned.iloc[6] == pytest.approx(104.0)
    assert dxy_aligned.iloc[8] == pytest.approx(104.0)
    assert np.isnan(dxy_aligned.iloc[9])


def test_fetch_uses_disk_cache_without_network(tmp_path: Path) -> None:
    sample = {"chart": {"result": [{"timestamp": [_ts("2024-01-02")], "indicators": {"quote": [{"close": [190.0]}]}}]}}
    cache_file = tmp_path / f"{safe_ticker_name('GLD')}.json"
    cache_file.write_text(json.dumps(sample), encoding="utf-8")

    # Pass a broken session that would raise if network were touched
    class _ForbiddenSession:
        def get(self, *args, **kwargs):
            raise AssertionError("Network should not be called when cache exists")

    loaded = fetch_yahoo_chart("GLD", cache_dir=tmp_path, force_refresh=False, session=_ForbiddenSession())  # type: ignore[arg-type]
    assert loaded == sample
