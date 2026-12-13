"""Yahoo Finance v8 data ingestion, caching, cleaning, and GLD-calendar alignment."""

from __future__ import annotations

import json
import logging
import time
import urllib.parse
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from gold_taa.config import (
    FFILL_LIMIT,
    HTTP_BACKOFF_SECONDS,
    HTTP_INTER_REQUEST_DELAY,
    HTTP_MAX_RETRIES,
    HTTP_TIMEOUT_SECONDS,
    PRIMARY_TICKER,
    RAW_DATA_DIR,
    SAFE_TICKER_MAP,
    TICKERS,
    YAHOO_CHART_FALLBACK_URL,
    YAHOO_CHART_URL,
    YAHOO_INTERVAL,
    YAHOO_RANGE,
    YAHOO_USER_AGENT,
)

logger = logging.getLogger(__name__)


@dataclass
class MarketDataset:
    """Aligned daily market data anchored on the GLD trading calendar."""

    frame: pd.DataFrame
    quality: Dict[str, Any]


def safe_ticker_name(ticker: str) -> str:
    """Return a filesystem-safe identifier for a Yahoo Finance ticker."""
    if ticker in SAFE_TICKER_MAP:
        return SAFE_TICKER_MAP[ticker]
    return (
        ticker.replace("^", "")
        .replace("=", "_")
        .replace(".", "_")
        .replace("-", "_")
        .upper()
    )


def fetch_yahoo_chart(
    ticker: str,
    range_str: str = YAHOO_RANGE,
    interval: str = YAHOO_INTERVAL,
    cache_dir: Optional[Path] = RAW_DATA_DIR,
    force_refresh: bool = False,
    session: Optional[requests.Session] = None,
) -> Dict[str, Any]:
    """Fetch daily OHLCV chart JSON from Yahoo Finance v8 API with retries and disk cache."""
    cache_path: Optional[Path] = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{safe_ticker_name(ticker)}.json"
        if cache_path.exists() and not force_refresh:
            with cache_path.open("r", encoding="utf-8") as fh:
                return json.load(fh)

    encoded_ticker = urllib.parse.quote(ticker, safe="")
    urls = (
        YAHOO_CHART_URL.format(ticker=encoded_ticker),
        YAHOO_CHART_FALLBACK_URL.format(ticker=encoded_ticker),
    )
    params = {"range": range_str, "interval": interval}
    headers = {"User-Agent": YAHOO_USER_AGENT}
    http = session or requests.Session()

    last_exc: Optional[Exception] = None
    for attempt in range(1, HTTP_MAX_RETRIES + 1):
        url = urls[(attempt - 1) % len(urls)]
        try:
            resp = http.get(
                url,
                params=params,
                headers=headers,
                timeout=HTTP_TIMEOUT_SECONDS,
            )
            if resp.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(
                    f"Transient HTTP {resp.status_code} for {ticker}", response=resp
                )
            resp.raise_for_status()
            payload = resp.json()
            chart = payload.get("chart") or {}
            if chart.get("error"):
                raise ValueError(f"Yahoo Finance API error for {ticker}: {chart['error']}")
            if not chart.get("result"):
                raise ValueError(f"Yahoo Finance returned empty result for {ticker}")

            if cache_path is not None:
                with cache_path.open("w", encoding="utf-8") as fh:
                    json.dump(payload, fh)
            if HTTP_INTER_REQUEST_DELAY > 0:
                time.sleep(HTTP_INTER_REQUEST_DELAY)
            return payload
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt < HTTP_MAX_RETRIES:
                sleep_s = HTTP_BACKOFF_SECONDS * (2 ** (attempt - 1))
                logger.warning(
                    "Fetch attempt %d/%d failed for %s (%s); retrying in %.1fs",
                    attempt,
                    HTTP_MAX_RETRIES,
                    ticker,
                    exc,
                    sleep_s,
                )
                time.sleep(sleep_s)

    raise RuntimeError(f"Failed to fetch Yahoo Finance data for {ticker}: {last_exc}") from last_exc


def parse_yahoo_chart_payload(payload: Dict[str, Any], ticker: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Parse Yahoo v8 JSON into a clean UTC-date indexed DataFrame.

    Rules:
    - Timestamps converted to UTC calendar dates (YYYY-MM-DD).
    - Drop rows where both adjclose and close are null/non-finite.
    - Deduplicate by UTC date keeping the last observation.
    - Use adjclose when available (falling back to close where adjclose is missing).
    - Scale High and Low by adjclose/close factor for adjustment consistency.
    """
    results = (payload.get("chart") or {}).get("result") or []
    if not results:
        raise ValueError(f"Missing chart result for {ticker}")

    result = results[0]
    timestamps = result.get("timestamp") or []
    indicators = result.get("indicators") or {}
    quotes = (indicators.get("quote") or [{}])[0]
    adj_list = indicators.get("adjclose") or []
    adj_closes = adj_list[0].get("adjclose") if adj_list and isinstance(adj_list[0], dict) else None

    n = len(timestamps)
    if n == 0:
        raise ValueError(f"No timestamps returned for {ticker}")

    def _pad(arr: Optional[Iterable[Any]]) -> list[Any]:
        if arr is None:
            return [None] * n
        lst = list(arr)
        if len(lst) < n:
            lst.extend([None] * (n - len(lst)))
        return lst[:n]

    dates = [
        datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d")
        for ts in timestamps
    ]
    raw_df = pd.DataFrame(
        {
            "date": dates,
            "open": pd.to_numeric(_pad(quotes.get("open")), errors="coerce"),
            "high": pd.to_numeric(_pad(quotes.get("high")), errors="coerce"),
            "low": pd.to_numeric(_pad(quotes.get("low")), errors="coerce"),
            "close": pd.to_numeric(_pad(quotes.get("close")), errors="coerce"),
            "adjclose": pd.to_numeric(_pad(adj_closes), errors="coerce"),
            "volume": pd.to_numeric(_pad(quotes.get("volume")), errors="coerce"),
        }
    )

    raw_rows = len(raw_df)

    # Prefer adjclose; fall back to close if adjclose is absent/null
    raw_df["price"] = raw_df["adjclose"].where(raw_df["adjclose"].notna(), raw_df["close"])

    # Drop null closes (rows without valid price)
    valid_mask = raw_df["price"].notna() & np.isfinite(raw_df["price"])
    dropped_null_rows = int((~valid_mask).sum())
    df = raw_df.loc[valid_mask].copy()

    # Deduplicate by UTC date keeping last
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["date"], keep="last")
    dropped_dup_rows = int(before_dedup - len(df))

    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d")
    df = df.sort_values("date").set_index("date")

    # Compute adjustment factor = price / close when close > 0, else 1.0
    valid_ratio = (df["close"].notna()) & (df["close"] > 0)
    adj_factor = np.where(valid_ratio, df["price"] / df["close"], 1.0)
    df["adj_factor"] = adj_factor
    df["adj_open"] = df["open"] * adj_factor
    df["adj_high"] = df["high"].where(df["high"].notna(), df["close"]) * adj_factor
    df["adj_low"] = df["low"].where(df["low"].notna(), df["close"]) * adj_factor
    df["adj_close"] = df["price"]

    stats = {
        "ticker": ticker,
        "raw_rows": raw_rows,
        "dropped_null_rows": dropped_null_rows,
        "dropped_duplicate_dates": dropped_dup_rows,
        "clean_rows": len(df),
        "start_date": df.index.min().strftime("%Y-%m-%d") if not df.empty else None,
        "end_date": df.index.max().strftime("%Y-%m-%d") if not df.empty else None,
    }
    return df, stats


def build_aligned_dataset(
    ticker_frames: Dict[str, pd.DataFrame],
    ticker_stats: Optional[Dict[str, Dict[str, Any]]] = None,
    ffill_limit: int = FFILL_LIMIT,
) -> MarketDataset:
    """Align all market tickers onto GLD's trading calendar with bounded forward-fill.

    Never backfills (strictly causal).
    """
    if PRIMARY_TICKER not in ticker_frames:
        raise KeyError(f"Primary ticker {PRIMARY_TICKER} missing from ticker_frames")

    gld = ticker_frames[PRIMARY_TICKER].sort_index()
    master_index = gld.index

    aligned = pd.DataFrame(index=master_index)
    aligned["gld_open"] = gld["adj_open"]
    aligned["gld_high"] = gld["adj_high"]
    aligned["gld_low"] = gld["adj_low"]
    aligned["gld_close"] = gld["adj_close"]
    aligned["gld_raw_close"] = gld["close"]
    aligned["gld_volume"] = gld["volume"]

    column_map = {
        "GC=F": "gc_f_close",
        "DX-Y.NYB": "dxy_close",
        "^TNX": "tnx_close",
        "TIP": "tip_close",
        "IEF": "ief_close",
        "SPY": "spy_close",
        "SLV": "slv_close",
        "^VIX": "vix_close",
    }

    ffill_counts: Dict[str, int] = {}
    post_align_nulls: Dict[str, int] = {}

    for ticker, col_name in column_map.items():
        if ticker not in ticker_frames:
            raise KeyError(f"Required ticker {ticker} missing from ticker_frames")
        series = ticker_frames[ticker]["adj_close"].reindex(master_index)
        nulls_before = int(series.isna().sum())
        filled = series.ffill(limit=ffill_limit)
        nulls_after = int(filled.isna().sum())
        ffill_counts[ticker] = nulls_before - nulls_after
        post_align_nulls[ticker] = nulls_after
        aligned[col_name] = filled

    # Daily GLD return computed strictly from prior close to current close
    aligned["gld_return"] = aligned["gld_close"].pct_change()

    quality = {
        "master_calendar_ticker": PRIMARY_TICKER,
        "master_bars": int(len(aligned)),
        "start_date": aligned.index.min().strftime("%Y-%m-%d"),
        "end_date": aligned.index.max().strftime("%Y-%m-%d"),
        "ffill_limit": int(ffill_limit),
        "tickers": ticker_stats or {},
        "ffill_counts": ffill_counts,
        "post_align_nulls": post_align_nulls,
    }
    return MarketDataset(frame=aligned, quality=quality)


def load_market_dataset(
    tickers: Iterable[str] = TICKERS,
    cache_dir: Optional[Path] = RAW_DATA_DIR,
    force_refresh: bool = False,
    ffill_limit: int = FFILL_LIMIT,
) -> MarketDataset:
    """Fetch (or read cached) Yahoo Finance data for all tickers and return aligned MarketDataset."""
    ticker_frames: Dict[str, pd.DataFrame] = {}
    ticker_stats: Dict[str, Dict[str, Any]] = {}
    session = requests.Session()

    for ticker in tickers:
        payload = fetch_yahoo_chart(
            ticker=ticker,
            cache_dir=cache_dir,
            force_refresh=force_refresh,
            session=session,
        )
        df, stats = parse_yahoo_chart_payload(payload, ticker)
        ticker_frames[ticker] = df
        ticker_stats[ticker] = stats

    return build_aligned_dataset(
        ticker_frames=ticker_frames,
        ticker_stats=ticker_stats,
        ffill_limit=ffill_limit,
    )
