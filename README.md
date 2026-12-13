# Gold TAA Signals

A quantitative, strictly causal **Gold Tactical Asset Allocation (TAA)** research, backtesting, interactive visualization, and automated alerting platform built on 15 years of daily multi-asset Yahoo Finance market data.

## Overview & 5-Agent Architecture

This project combines **8 orthogonal quantitative signals** spanning four macro/technical pillars into a risk-managed **Composite Gold TAA Score** (`[-1.0, +1.0]`), evaluated on a unified 14-year out-of-warmup window against `GLD` Buy & Hold with realistic **5 bps one-way transaction costs**.

Built collaboratively by a 5-agent engineering & research team:

| Agent | Role | Core Deliverables |
|---|---|---|
| **RX** | Project Manager | Quantitative specification, system architecture, scheduling blueprint, integration |
| **Kuuga** | Data Analysis | Yahoo Finance ingestion, 8 causal signals + Composite engine, 5 bps backtester, CLI, GitHub Actions automation, pytest suite |
| **Agito** | Data Visualization | Interactive dark-luxury HTML dashboard (`dist/gold_taa_dashboard.html`) with ECharts / Chart.js visualizations & drilldowns |
| **Kiva** | Art Design | Visual design tokens, typography/color system, and institutional Jinja2 email templates (`email_weekly.html`, `email_alert.html`) |
| **Ex-Aid** | Checker / Review | Independent numerical audit, causality verification, UI/email visual QA, and release sign-off |

## Directory Structure

```text
gold-taa-signals/
├── .github/workflows/
│   ├── weekly_digest.yml        # Monday 07:30 AM HKT weekly briefing
│   └── daily_alerts.yml         # Daily 06:00 AM HKT dashboard refresh & event-driven alerts
├── data/
│   ├── raw/                     # Cached 15Y Yahoo Finance v8 JSON responses
│   ├── processed/               # dashboard_payload.json & HTML email previews
│   └── state/                   # Persisted alert deduplication state (*.json)
├── dist/
│   └── gold_taa_dashboard.html  # Standalone interactive TAA dashboard
├── src/gold_taa/
│   ├── config.py                # Tickers, lookbacks, thresholds, 5 bps cost, HKT config
│   ├── data_loader.py           # Yahoo v8 API loader, UTC dedup, GLD calendar alignment
│   ├── signals.py               # 8 orthogonal signals + Composite Gold TAA Score
│   ├── backtest.py              # Causal backtester, trade ledger, metrics, JSON payload
│   ├── alerts.py                # Jinja2 email rendering, deduplication, Gmail/SMTP dispatch
│   ├── cli.py                   # `gold-taa` CLI entrypoint
│   └── templates/               # Kiva's Jinja2 HTML email templates
├── tests/                       # Unit, reconciliation, and zero-look-ahead causality tests
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Quickstart

Activate the virtual environment and run the end-to-end quantitative pipeline, email dry-runs, or tests:

```bash
# Activate virtualenv (already provisioned at .venv)
source .venv/bin/activate

# 1. Run full 15Y data -> 8 signals -> Composite -> backtest -> dashboard_payload.json
gold-taa run
# Force fresh download from Yahoo Finance (ignoring local cache):
gold-taa run --refresh

# 2. Preview Monday Weekly Digest email (renders HTML locally, never sends)
gold-taa weekly --mode dry-run

# 3. Preview Event-Driven Signal Alert email (renders HTML locally, never sends)
gold-taa alert --mode dry-run

# 4. Run full automated unit & zero-look-ahead causality test suite
pytest -v
```

## Signal Methodology

All indicators and state machines are computed strictly from information available at or before bar $t$ (zero look-ahead bias, verified by end-truncation causality tests). Execution uses `GLD` adjusted close (`GC=F` is retained strictly as a display futures reference), with a shared **252-trading-day warm-up** dropped prior to evaluation and **5 bps (`0.0005`) one-way transaction costs** charged on weight turnover (`r_net[t] = w[t-1] * r_gld[t] - 0.0005 * |w[t] - w[t-1]|`).

### The 8 Orthogonal Signals

| Signal ID | Pillar | Mandate | Core Indicator & Entry / Exit Rules |
|---|---|---|---|
| `TREND_MA_CROSS` | Trend & Momentum | `L/S` | `m = (SMA50 - SMA200) / SMA200` on `GLD`. **BUY (+1)** if `m > +1%` & `Close > SMA200`; **SELL (-1)** if `m < -1%` & `Close < SMA200`; **EXIT (0)** on `SMA200` break or `m` crossing `0`. |
| `TSMOM_BREAKOUT` | Trend & Momentum | `L/F` | Prior 55D High (`H55.shift(1)`), Prior 20D Low (`L20.shift(1)`), 6M return `r126`. **BUY (+1)** if `Close > H55` & `r126 > 0`; **EXIT (0)** if `Close < L20`. |
| `RSI_REGIME` | Mean-Reversion | `L/F` | Wilder `RSI(14)` & `SMA200` on `GLD`. **BUY (+1)** if `(RSI < 35 & Close > 0.95*SMA200)` or `RSI < 25`; **EXIT (0)** if `RSI > 70` or `(holding_days >= 40 & Close < SMA200)`. |
| `ZSCORE_BBANDS` | Mean-Reversion | `L/S` | `Z20 = (Close - SMA20) / Std20` (`ddof=1`). **BUY (+1)** if `-3.5 < Z20 <= -2.0`; **SELL (-1)** if `+2.0 <= Z20 < +3.5`; **EXIT (0)** on mean reversion (`Z20` crosses `0`) or hard tail stop (`\|Z20\| >= 3.5`). |
| `USD_INVERSE` | Macro / Cross-Asset | `L/S` | `d = (SMA20(DXY) - SMA60(DXY)) / SMA60(DXY)` & `ROC20(DXY)`. **BUY (+1)** if `d < -0.5%` & `ROC20 < 0`; **SELL (-1)** if `d > +0.5%` & `ROC20 > 0`; **EXIT (0)** when `d` crosses `0`. |
| `REAL_YIELD_PROXY` | Macro / Cross-Asset | `L/S` | `RYT = 0.5*Z252(TIP/IEF vs SMA60) - 0.5*Z252(TNX - SMA60)` (`min_periods=126`). **BUY (+1)** if `RYT > +0.50`; **SELL (-1)** if `RYT < -0.50`; **EXIT (0)** when `RYT` crosses `0`. |
| `GOLD_SPX_RS` | Relative Strength & Risk | `L/S` | `RS = GLD / SPY`, `rs = (SMA20(RS) - SMA100(RS)) / SMA100(RS)`. **BUY (+1)** if `rs > +1.5%`; **SELL (-1)** if `rs < -1.5%`; **EXIT (0)** when `rs` crosses `0`. |
| `SAFE_HAVEN_STRESS` | Relative Strength & Risk | `L/F` | `VIX`, `SMA20(VIX)`, `Z60(GLD/SLV)`, `SMA50(GLD)`. **BUY (+1)** if `(VIX > 22 & VIX > SMA20)` or `(VIX > 18 & Z_GSR > 1.0 & GLD > SMA50)`; **EXIT (0)** if `(VIX < 18 & Z_GSR < 0.25)` or `(GLD < SMA50 & VIX < 25)`. |

### Composite Gold TAA Score

$$C_t = \frac{1}{8} \sum_{i=1}^{8} S_{i,t} \in [-1.000, +1.000]$$

| Composite Score $C_t$ | Tactical Tier | Target Weight $w_t$ | Regime | Stance |
|---|---|---:|---:|---|
| $C_t \ge +0.375$ | Strong Overweight | `+1.00` (+100%) | `+1` | `LONG` |
| $+0.125 \le C_t < +0.375$ | Overweight | `+0.50` (+50%) | `+1` | `LONG` |
| $-0.125 < C_t < +0.125$ | Neutral | `0.00` (0%) | `0` | `FLAT` |
| $-0.375 < C_t \le -0.125$ | Underweight | `-0.25` (-25%) | `-1` | `SHORT` |
| $C_t \le -0.375$ | Strong Underweight | `-0.50` (-50%) | `-1` | `SHORT` |

**Action Contract (All Signals & Composite Regime):**
- `BUY`: Transition into `+1` (`0 -> +1` or `-1 -> +1`)
- `SELL`: Transition into `-1` (`0 -> -1` or `+1 -> -1`; `L/S` and Composite only — `L/F` signals never emit `-1` or `SELL`)
- `EXIT`: Transition into `0` (`+1 -> 0` or `-1 -> 0`)
- `HOLD`: No regime change (`state_t == state_{t-1}`)

## Automated Weekly Digest & Event-Driven Signal Alerts

Two GitHub Actions workflows automate scheduled reporting and real-time transition alerts, backed by SHA-256 deduplication state in `data/state/`:

1. **Weekly Digest (`.github/workflows/weekly_digest.yml`)**
   - **Schedule**: Every **Monday at 07:30 AM HKT** (`cron: '30 23 * * 0'` UTC) + manual `workflow_dispatch`.
   - **Behavior**: Refreshes 15Y Yahoo Finance data, recalculates all signals and the static dashboard, sends the executive Monday Weekly Briefing (Composite stance, 8-signal scorecard, cross-asset macro context, and weekly changes), and commits updated `data/state/*.json` and `dist/gold_taa_dashboard.html`.

2. **Daily Dashboard Refresh & Event-Driven Alerts (`.github/workflows/daily_alerts.yml`)**
   - **Schedule**: **Daily at 06:00 AM HKT** (`cron: '0 22 * * *'` UTC — post-NYSE close & Yahoo Finance settlement) + manual `workflow_dispatch`.
   - **Behavior**: Refreshes 15Y market data, recalculates all 8 signals + Composite, rebuilds and commits `dist/gold_taa_dashboard.html` every morning at 06:00 AM HKT, and checks for newly triggered `BUY`, `SELL`, or `EXIT` transitions. **Only sends an email when at least one new, un-alerted transition occurs**, preventing alert fatigue and duplicate dispatches via persisted state fingerprints.

### Dispatch Modes: Local Gmail CLI vs. GitHub Actions SMTP

| Environment | Dispatch Mode | Configuration |
|---|---|---|
| **Local Preview** | `--mode dry-run` | Renders HTML locally to `data/processed/latest_*_preview.html`. Zero outbound network calls. |
| **Local Gmail CLI** | `--mode draft` / `--mode send` | Uses the authenticated `gmail` CLI (`gmail mutate create-draft` / `gmail mutate send`) with inline-CSS HTML (`--html`). Pass recipients via `--to` or `ALERT_TO_EMAIL`. |
| **GitHub Actions (SMTP)** | `--mode smtp` | Reads repository secrets `SMTP_HOST`, `SMTP_PORT` (default `587`), `SMTP_USER`, `SMTP_PASS` (or `GMAIL_APP_PASSWORD`), and `ALERT_TO_EMAIL`. If SMTP secrets are not yet configured, workflows automatically fall back to `--mode dry-run` without failing. |

#### Configuring GitHub Actions SMTP Secrets
In your GitHub repository go to **Settings → Secrets and variables → Actions** and add:
- `SMTP_HOST` (e.g., `smtp.gmail.com`)
- `SMTP_PORT` (e.g., `587`)
- `SMTP_USER` (sender email address)
- `SMTP_PASS` or `GMAIL_APP_PASSWORD` (Gmail App Password or SMTP credential)
- `ALERT_TO_EMAIL` (single email or comma/semicolon-separated list, e.g., `alice@example.com, bob@example.com`)

## Live Hosted Dashboard (GitHub Pages)
The self-contained interactive dashboard is automatically deployed to GitHub Pages on every push and every **06:00 AM HKT** daily refresh:
- **Live URL**: [https://msmwong.github.io/gold-taa-signals/](https://msmwong.github.io/gold-taa-signals/)

---
*Disclaimer: Quantitative research & educational software only — not financial or investment advice.*
