"""Configuration constants, ticker definitions, and signal parameters for Gold TAA Signals."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
STATE_DIR = DATA_DIR / "state"
DIST_DIR = PROJECT_ROOT / "dist"
PREVIEWS_DIR = DIST_DIR / "previews"
DASHBOARD_PAYLOAD_PATH = PROCESSED_DATA_DIR / "dashboard_payload.json"
DASHBOARD_HTML_PATH = DIST_DIR / "gold_taa_dashboard.html"
DASHBOARD_INDEX_PATH = DIST_DIR / "index.html"
DASHBOARD_PUBLIC_URL = "https://msmwong.github.io/gold-taa-signals/"
SIGNAL_STATE_PATH = STATE_DIR / "signal_state.json"
ALERT_HISTORY_PATH = STATE_DIR / "alert_history.json"
ALERT_STATE_PATH = ALERT_HISTORY_PATH  # backward-compatible alias

# Market data universe
PRIMARY_TICKER = "GLD"
DISPLAY_FUTURES_TICKER = "GC=F"

TICKERS: Tuple[str, ...] = (
    "GLD",       # SPDR Gold Shares ETF (execution & master calendar)
    "GC=F",      # COMEX Gold Futures (display quote only)
    "DX-Y.NYB",  # US Dollar Index (DXY)
    "^TNX",      # US 10-Year Treasury Yield (%)
    "TIP",       # iShares TIPS Bond ETF
    "IEF",       # iShares 7-10 Year Treasury Bond ETF
    "SPY",       # SPDR S&P 500 ETF Trust
    "SLV",       # iShares Silver Trust
    "^VIX",      # CBOE Volatility Index
)

SAFE_TICKER_MAP: Dict[str, str] = {
    "GLD": "GLD",
    "GC=F": "GC_F",
    "DX-Y.NYB": "DXY",
    "^TNX": "TNX",
    "TIP": "TIP",
    "IEF": "IEF",
    "SPY": "SPY",
    "SLV": "SLV",
    "^VIX": "VIX",
}

YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
YAHOO_CHART_FALLBACK_URL = "https://query2.finance.yahoo.com/v8/finance/chart/{ticker}"
YAHOO_RANGE = "15y"
YAHOO_INTERVAL = "1d"
YAHOO_USER_AGENT = "Mozilla/5.0"
HTTP_TIMEOUT_SECONDS = 20
HTTP_MAX_RETRIES = 4
HTTP_BACKOFF_SECONDS = 1.5
HTTP_INTER_REQUEST_DELAY = 0.25
FFILL_LIMIT = 3

# Backtest & evaluation settings
WARMUP_TRADING_DAYS = 252
TRADING_DAYS_PER_YEAR = 252
TX_COST_ONE_WAY = 0.0005  # 5 bps one-way
INITIAL_CAPITAL = 10_000.0
HISTORY_CHART_BARS = 1260  # ~5 years of daily trading bars
RECENT_TRADES_LIMIT = 15

# Validation (70/30 IS vs. OOS) & Regularized Expanding Walk-Forward settings
VALIDATION_IS_RATIO = 0.70
WF_MIN_TRAIN_DAYS = 1260      # 5 trading years minimum initial training window
WF_SHRINKAGE_EW = 0.50        # 50% Equal-Weight + 50% positive-Sharpe performance tilt
WF_WEIGHT_FLOOR = 0.03        # Minimum signal weight
WF_WEIGHT_CAP = 0.25          # Maximum signal weight

# Timezone & alerting defaults (recipients supplied via ALERT_TO_EMAIL secret / --to flag)
DEFAULT_TIMEZONE = "Asia/Hong_Kong"
DEFAULT_RECIPIENT_EMAIL = os.environ.get("ALERT_TO_EMAIL", "")

# Signal parameter registry
SIGNAL_PARAMS: Dict[str, Dict[str, float | int]] = {
    "TREND_MA_CROSS": {
        "fast_window": 50,
        "slow_window": 200,
        "buy_threshold": 0.01,
        "sell_threshold": -0.01,
        "exit_threshold": 0.0,
    },
    "TSMOM_BREAKOUT": {
        "entry_high_window": 55,
        "exit_low_window": 20,
        "tsmom_window": 126,
        "tsmom_threshold": 0.0,
    },
    "RSI_REGIME": {
        "rsi_window": 14,
        "sma_window": 200,
        "sma_buffer": 0.95,
        "buy_rsi_trend": 35.0,
        "buy_rsi_deep": 25.0,
        "exit_rsi": 70.0,
        "max_hold_below_sma": 40,
    },
    "ZSCORE_BBANDS": {
        "window": 20,
        "buy_z": -2.0,
        "sell_z": 2.0,
        "exit_z": 0.0,
        "stop_loss_z": 3.5,
    },
    "USD_INVERSE": {
        "fast_window": 20,
        "slow_window": 60,
        "roc_window": 20,
        "buy_threshold": -0.005,
        "sell_threshold": 0.005,
        "exit_threshold": 0.0,
    },
    "REAL_YIELD_PROXY": {
        "ma_window": 60,
        "z_window": 252,
        "z_min_periods": 126,
        "buy_threshold": 0.50,
        "sell_threshold": -0.50,
        "exit_threshold": 0.0,
    },
    "GOLD_SPX_RS": {
        "fast_window": 20,
        "slow_window": 100,
        "buy_threshold": 0.015,
        "sell_threshold": -0.015,
        "exit_threshold": 0.0,
    },
    "SAFE_HAVEN_STRESS": {
        "vix_ma_window": 20,
        "gsr_z_window": 60,
        "gld_ma_window": 50,
        "vix_high_trigger": 22.0,
        "vix_mid_trigger": 18.0,
        "gsr_z_trigger": 1.0,
        "vix_calm_exit": 18.0,
        "gsr_z_calm_exit": 0.25,
        "vix_trend_exit_cap": 25.0,
    },
}

# Composite Gold TAA score tiers
COMPOSITE_TIERS: List[Tuple[float, str, float, int, str]] = [
    # (lower_bound_inclusive_or_special, tier_name, weight, regime, stance_label)
    (0.375, "Strong Overweight", 1.00, 1, "LONG"),
    (0.125, "Overweight", 0.50, 1, "LONG"),
    (-0.125, "Neutral", 0.00, 0, "FLAT"),
    (-0.375, "Underweight", -0.25, -1, "SHORT"),
    (-1.01, "Strong Underweight", -0.50, -1, "SHORT"),
]


@dataclass(frozen=True)
class SignalSpec:
    """Static metadata describing one orthogonal Gold TAA signal."""

    id: str
    name: str
    pillar: str
    mandate: str  # "L/S" or "L/F"
    description: str
    formula_summary: str
    indicator_label: str
    indicator_unit: str


SIGNAL_SPECS: Tuple[SignalSpec, ...] = (
    SignalSpec(
        id="TREND_MA_CROSS",
        name="Dual MA Regime (50/200)",
        pillar="Trend & Momentum",
        mandate="L/S",
        description="Golden/Death Cross trend filter requiring 1% MA separation and price confirmation vs. SMA200.",
        formula_summary="m = (SMA50 - SMA200)/SMA200; Long if m > +1% & Close > SMA200; Short if m < -1% & Close < SMA200.",
        indicator_label="MA(50/200) Spread",
        indicator_unit="pct_ratio",
    ),
    SignalSpec(
        id="TSMOM_BREAKOUT",
        name="55/20 Donchian + 6M TSMOM",
        pillar="Trend & Momentum",
        mandate="L/F",
        description="Turtle-style 55-day high breakout confirmed by positive 6-month time-series momentum; 20-day low trailing stop.",
        formula_summary="Long if Close > Prior 55D High & 126D Return > 0; Exit if Close < Prior 20D Low.",
        indicator_label="6M Time-Series Momentum",
        indicator_unit="pct_ratio",
    ),
    SignalSpec(
        id="RSI_REGIME",
        name="Wilder RSI(14) Trend Pullback",
        pillar="Mean-Reversion",
        mandate="L/F",
        description="Buys oversold pullbacks within structural uptrends (or extreme capitulation RSI < 25); exits overbought or stale underwater holds.",
        formula_summary="Long if (RSI14 < 35 & Close > 0.95*SMA200) or RSI14 < 25; Exit if RSI14 > 70 or (Hold >= 40D & Close < SMA200).",
        indicator_label="Wilder RSI(14)",
        indicator_unit="index_0_100",
    ),
    SignalSpec(
        id="ZSCORE_BBANDS",
        name="20-Day Z-Score Reversion",
        pillar="Mean-Reversion",
        mandate="L/S",
        description="Fades +/-2 sigma statistical extensions from 20-day mean with mean-reversion exit at Z=0 and hard tail stop at +/-3.5 sigma.",
        formula_summary="Z20 = (Close - SMA20)/Std20; Long <= -2.0; Short >= +2.0; Exit at Z=0 or |Z| >= 3.5.",
        indicator_label="20D Price Z-Score",
        indicator_unit="zscore",
    ),
    SignalSpec(
        id="USD_INVERSE",
        name="US Dollar Index Trend",
        pillar="Macro / Cross-Asset",
        mandate="L/S",
        description="Exploits Gold's structural inverse relationship with US Dollar momentum (DXY 20/60 MA spread + 20D ROC).",
        formula_summary="d = (SMA20(DXY) - SMA60(DXY))/SMA60(DXY); Long Gold if d < -0.5% & ROC20 < 0; Short if d > +0.5% & ROC20 > 0.",
        indicator_label="DXY 20/60 MA Spread",
        indicator_unit="pct_ratio",
    ),
    SignalSpec(
        id="REAL_YIELD_PROXY",
        name="Real-Yield Tailwind (TIP/IEF & 10Y)",
        pillar="Macro / Cross-Asset",
        mandate="L/S",
        description="Combines TIPS/Treasury breakeven momentum with declining nominal 10Y yields into a 252D Z-scored real-yield tailwind index.",
        formula_summary="RYT = 0.5*Z252(TIP/IEF vs SMA60) - 0.5*Z252(TNX - SMA60); Long > +0.5; Short < -0.5; Exit at 0.",
        indicator_label="Real-Yield Tailwind (RYT)",
        indicator_unit="zscore",
    ),
    SignalSpec(
        id="GOLD_SPX_RS",
        name="Gold vs. S&P 500 Relative Strength",
        pillar="Relative Strength & Risk",
        mandate="L/S",
        description="Captures cross-asset capital rotation between Gold and US Equities via GLD/SPY 20/100 MA relative-strength spread.",
        formula_summary="rs = (SMA20(GLD/SPY) - SMA100(GLD/SPY))/SMA100(GLD/SPY); Long > +1.5%; Short < -1.5%; Exit at 0.",
        indicator_label="GLD/SPY 20/100 RS Spread",
        indicator_unit="pct_ratio",
    ),
    SignalSpec(
        id="SAFE_HAVEN_STRESS",
        name="VIX & Gold/Silver Stress Regime",
        pillar="Relative Strength & Risk",
        mandate="L/F",
        description="Tactical safe-haven allocation triggered by elevated rising VIX or defensive Gold/Silver ratio expansion in an uptrend.",
        formula_summary="Long if (VIX > 22 & VIX > SMA20) or (VIX > 18 & Z60(GSR) > 1 & GLD > SMA50); Exit on calm or trend break.",
        indicator_label="CBOE VIX Index",
        indicator_unit="level",
    ),
)

SIGNAL_SPEC_MAP: Dict[str, SignalSpec] = {spec.id: spec for spec in SIGNAL_SPECS}
PILLAR_ORDER: Tuple[str, ...] = (
    "Trend & Momentum",
    "Mean-Reversion",
    "Macro / Cross-Asset",
    "Relative Strength & Risk",
)
