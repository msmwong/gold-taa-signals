# Gold TAA Signals — Visual Design Specification ("Bullion Institutional Terminal")

> **Author:** Kiva (Art Designer Agent)  
> **Target Consumer:** Agito (Data Visualization Agent — interactive HTML dashboard) & Email Templates (`email_weekly.html`, `email_alert.html`)  
> **Aesthetic Direction:** *Bullion Institutional Terminal* — authoritative institutional wealth-management desk meets precision bullion telemetry. Warm editorial serifs for titles, razor-sharp tabular monospaced figures for quant metrics, obsidian/alabaster architectural surfaces, and restrained burnished gold accents that guide the eye without visual clutter.

---

## 1. Critical CSP & Antigravity Generative UI Constraints

1. **Single External Dependency Only:**
   - The **ONLY** external script allowed in the dashboard HTML is:
     ```html
     <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
     ```
   - **NO** Google Fonts (`fonts.googleapis.com`), **NO** Chart.js, D3, Plotly, ApexCharts, ECharts, or FontAwesome CDNs.
   - All charts, sparklines, heatmaps, gauges, and icons MUST be rendered using **bespoke inline SVG** or **HTML5 Canvas** in vanilla JavaScript.
2. **Host Semantic CSS Variable Injection Rule (CRITICAL):**
   - When rendered inside Antigravity's artifact iframe, the host automatically injects semantic theme variables on `:root`:
     `--background`, `--content`, `--card`, `--sidebar`, `--card-border`, `--border`, `--foreground`, `--muted-foreground`, `--primary`, `--primary-foreground`, `--secondary`, `--accent`, `--link`, `--success`, `--warning`, `--error`, `--chart-1`, `--chart-2`, `--chart-3`, `--chart-4`, `--chart-5`, `--chart-6`.
   - **NEVER declare local color fallback values on `:root` in `<style>` CSS.** Doing so overrides Antigravity's injected host theme tokens.
   - Instead, use the **JavaScript Theme Bootstrap** in Section 3 below: detect at runtime whether `--background` is already injected by Antigravity; if unset (standalone browser / Chrome / Safari / email attachment), apply the standalone Bullion Dark or Light token map via `document.documentElement.style.setProperty(...)`, and allow the user's Light/Dark toggle button to switch modes cleanly in both environments.

---

## 2. Color System & Semantic Token Architecture

### 2.1 Standalone Palettes (Dark "Obsidian Vault" & Light "Alabaster Ledger")

| Semantic Token | Dark Mode (`dark`) | Light Mode (`light`) | Role & Usage |
|---|---|---|---|
| `--background` | `#0B0E14` | `#F8F7F4` | Page canvas / outer viewport backdrop |
| `--content` | `#0F131B` | `#F8F7F4` | Main content container background |
| `--card` | `#131822` | `#FFFFFF` | Primary KPI cards, chart panels, tables |
| `--sidebar` | `#1A2130` | `#F1EFE9` | Elevated surfaces, table headers (`<thead>`), segmented control tracks, filter bars |
| `--card-border` | `#222A38` | `#E5E2DA` | 1px hairline card & table dividers |
| `--border` | `#2D3748` | `#D6D1C4` | Interactive inputs, tabs, toggle buttons |
| `--foreground` | `#F1F5F9` | `#111827` | Primary headlines, data values, body copy |
| `--muted-foreground` | `#94A3B8` | `#64748B` | Secondary labels, axis ticks, captions, units |
| `--primary` | `#E0B84C` | `#A67C00` | Burnished Gold — brand accent, Composite TAA line, active tab underline, key callouts |
| `--primary-foreground` | `#0B0E14` | `#FFFFFF` | Text placed directly on `--primary` solid fills |
| `--secondary` | `#1A2130` | `#F1EFE9` | Neutral pill backgrounds, subtle secondary buttons |
| `--accent` | `#242E42` | `#EAE6DC` | Row hover state, active dropdown/filter highlight |
| `--link` | `#E0B84C` | `#A67C00` | Interactive links, expandable trade-log triggers |
| `--success` | `#22C55E` | `#15803D` | `BUY` action, `LONG` stance, positive returns, win indicators |
| `--warning` | `#F59E0B` | `#D97706` | `EXIT` action, regime transition alerts, caution markers |
| `--error` | `#EF4444` | `#DC2626` | `SELL` action, `SHORT` stance, drawdowns, negative returns |

### 2.2 Chart Series Mapping (`--chart-1` through `--chart-6`)

| Token | Dark Hex | Light Hex | Data Visualization Assignment |
|---|---|---|---|
| `--chart-1` | `#E0B84C` | `#A67C00` | **Composite Gold TAA** primary equity curve, composite score bar, primary highlight |
| `--chart-2` | `#94A3B8` | `#64748B` | **GLD Buy & Hold** benchmark line (render dashed `stroke-dasharray="5 4"` for instant visual distinction) |
| `--chart-3` | `#38BDF8` | `#0284C7` | **Trend & Momentum** pillar series & secondary MA overlays (`SMA50`/`SMA200`) |
| `--chart-4` | `#A78BFA` | `#7C3AED` | **Mean-Reversion** pillar series & oscillator lines (`RSI`, `Z-Score`) |
| `--chart-5` | `#F59E0B` | `#D97706` | **Macro / Cross-Asset** pillar series & threshold reference lines |
| `--chart-6` | `#2DD4BF` | `#0D9488` | **Relative Strength & Risk** pillar series & stress/volatility overlays |

### 2.3 Accessibility & Contrast Guardrails (WCAG AA / AAA)

- **Body & KPI text:** `--foreground` on `--card` achieves `15.7:1` (Dark) and `17.7:1` (Light) — WCAG AAA.
- **Secondary labels:** `--muted-foreground` on `--card` achieves `6.6:1` (Dark) and `4.76:1` (Light) — WCAG AA+. When placing muted text on Light `--sidebar` (`#F1EFE9`), use `font-weight: 600` or step ink to `#475569` for ≥5.0:1 contrast.
- **Gold accent legibility:** Burnished Gold `#E0B84C` on `#131822` is `9.8:1` (AAA). In Light mode, `#A67C00` on `#FFFFFF` is `4.55:1` (AA) — always use `font-weight: 600`+ for gold labels on white, and never put white text on light-tint gold fills (use `#7A5A00` ink on soft gold badges).
- **Color-blind redundancy:** Never encode signal direction by color alone. Always pair Emerald/Ruby/Amber/Slate with explicit uppercase text (`BUY`, `SELL`, `EXIT`, `HOLD`, `LONG`, `SHORT`, `FLAT`) and geometric chart markers (`▲` upward triangle for BUY, `▼` downward triangle for SELL, `◆` diamond for EXIT).

---

## 3. Standalone vs. Antigravity Theme Bootstrap (Drop-In JS)

Do **not** write `:root { --background: ... }` in CSS. Include this script at the top of `<script>` before rendering charts:

```js
const BULLION_THEMES = {
  dark: {
    "--background": "#0B0E14",
    "--content": "#0F131B",
    "--card": "#131822",
    "--sidebar": "#1A2130",
    "--card-border": "#222A38",
    "--border": "#2D3748",
    "--foreground": "#F1F5F9",
    "--muted-foreground": "#94A3B8",
    "--primary": "#E0B84C",
    "--primary-foreground": "#0B0E14",
    "--secondary": "#1A2130",
    "--accent": "#242E42",
    "--link": "#E0B84C",
    "--success": "#22C55E",
    "--warning": "#F59E0B",
    "--error": "#EF4444",
    "--chart-1": "#E0B84C",
    "--chart-2": "#94A3B8",
    "--chart-3": "#38BDF8",
    "--chart-4": "#A78BFA",
    "--chart-5": "#F59E0B",
    "--chart-6": "#2DD4BF",
  },
  light: {
    "--background": "#F8F7F4",
    "--content": "#F8F7F4",
    "--card": "#FFFFFF",
    "--sidebar": "#F1EFE9",
    "--card-border": "#E5E2DA",
    "--border": "#D6D1C4",
    "--foreground": "#111827",
    "--muted-foreground": "#64748B",
    "--primary": "#A67C00",
    "--primary-foreground": "#FFFFFF",
    "--secondary": "#F1EFE9",
    "--accent": "#EAE6DC",
    "--link": "#A67C00",
    "--success": "#15803D",
    "--warning": "#D97706",
    "--error": "#DC2626",
    "--chart-1": "#A67C00",
    "--chart-2": "#64748B",
    "--chart-3": "#0284C7",
    "--chart-4": "#7C3AED",
    "--chart-5": "#D97706",
    "--chart-6": "#0D9488",
  },
};

function applyThemeTokens(mode) {
  const palette = BULLION_THEMES[mode] || BULLION_THEMES.dark;
  const root = document.documentElement;
  for (const [k, v] of Object.entries(palette)) {
    root.style.setProperty(k, v);
  }
  root.dataset.theme = mode;
  try { localStorage.setItem("gold_taa_theme", mode); } catch (_) {}
  window.dispatchEvent(new CustomEvent("bullion-theme-change", { detail: { mode } }));
}

function initBullionTheme() {
  const root = document.documentElement;
  const hostBg = getComputedStyle(root).getPropertyValue("--background").trim();
  if (hostBg) {
    // Antigravity iframe injected host tokens — detect luminance for badge contrast helpers
    root.dataset.hostInjected = "true";
    const isLight = /^#?[e-fE-F]/.test(hostBg) || hostBg.includes("255") || hostBg.includes("248");
    root.dataset.theme = isLight ? "light" : "dark";
    return;
  }
  // Standalone browser / email attachment — apply institutional dark by default unless saved
  let saved = null;
  try { saved = localStorage.getItem("gold_taa_theme"); } catch (_) {}
  applyThemeTokens(saved === "light" ? "light" : "dark");
}

function toggleBullionTheme() {
  const current = document.documentElement.dataset.theme || "dark";
  applyThemeTokens(current === "dark" ? "light" : "dark");
}

// Helper for SVG/Canvas renderers to always read live resolved CSS variables
function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}
```

> **Chart Repaint Rule:** Listen to `window.addEventListener("bullion-theme-change", renderAllCharts)` so every SVG/Canvas chart immediately adapts when the user clicks the Light/Dark toggle.

---

## 4. Typography System (Zero External Fonts)

| Role | Font Stack | Size / Line-Height | Weight & Tracking |
|---|---|---|---|
| **Editorial Title (`h1`)** | `Georgia, "Times New Roman", serif` | `24px`–`28px` / `1.2` (`text-2xl`–`text-3xl`) | `700`, `-0.015em` |
| **Section Heading (`h2`)** | `Georgia, "Times New Roman", serif` | `18px` / `1.3` (`text-lg`) | `700`, `-0.01em` |
| **Card / Panel Title (`h3`)** | `system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif` | `14px` / `1.35` (`text-sm`) | `600`, `0` |
| **Eyebrow / Kicker** | `system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif` | `12px` / `1.2` (`text-xs`) | `700`, `uppercase`, `+0.08em` |
| **Body / Table Text** | `system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif` | `13px`–`14px` / `1.45` | `400`–`500` |
| **KPI Hero Number** | `ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace` | `24px`–`30px` / `1.1` | `700`, `font-variant-numeric: tabular-nums` |
| **Table / Axis / Badge Data** | `ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace` | `12px`–`13px` / `1.3` (`text-xs`) | `500`–`600`, `font-variant-numeric: tabular-nums` |

**Hard Floor:** **Minimum font size is `12px` (`text-xs`) everywhere** — including SVG axis tick labels, badge pills, table headers, and footnotes. Never use `10px` or `11px` text in the interactive dashboard.

---

## 5. Badge, Stance & Pillar Hierarchy System

### 5.1 Action Badges (High-Visual-Weight Solid/Tinted Pills)

Use translucent `color-mix(in srgb, var(--token) 16%, transparent)` backgrounds with `1px solid color-mix(in srgb, var(--token) 45%, transparent)` borders and `var(--token)` text so badges look crisp in **both** Dark, Light, and Antigravity-injected themes without hardcoding hex!

| Action | Semantic Token | Visual Treatment | Icon / Prefix |
|---|---|---|---|
| `BUY` | `--success` (Emerald) | Tinted emerald fill (16%) + 1px emerald border + bold `--success` ink | `▲ BUY` |
| `SELL` | `--error` (Ruby) | Tinted ruby fill (16%) + 1px ruby border + bold `--error` ink | `▼ SELL` |
| `EXIT` | `--warning` (Amber) | Tinted amber fill (16%) + 1px amber border + bold `--warning` ink | `◆ EXIT` |
| `HOLD` | `--muted-foreground` (Slate) | `--secondary` fill + 1px `--border` + `--muted-foreground` ink — **ALWAYS paired alongside a Stance Chip** (`LONG` / `SHORT` / `FLAT`) so the user immediately knows *what* is being held | `HOLD` |

### 5.2 Directional Stance Chips (Compact Monospace Indicator)

| Stance | Semantic Token | Style |
|---|---|---|
| `LONG` | `--success` | 6px filled dot (`--success`) + bold `--success` label (`LONG`) |
| `SHORT` | `--error` | 6px filled dot (`--error`) + bold `--error` label (`SHORT`) |
| `FLAT` | `--muted-foreground` | 6px hollow/muted dot (`--muted-foreground`) + `--muted-foreground` label (`FLAT`) |

### 5.3 Four Pillar Pills (Subtle Category Tags)

| Pillar (`signal.pillar`) | Accent Token | Short Label (Mobile/Compact) |
|---|---|---|
| `Trend & Momentum` | `--chart-3` | `Trend` |
| `Mean-Reversion` | `--chart-4` | `Mean-Rev` |
| `Macro / Cross-Asset` | `--chart-5` | `Macro` |
| `Relative Strength & Risk` | `--chart-6` | `Rel. Strength` |

Styling: `font-size: 12px`, `padding: 2px 8px`, `border-radius: 9999px`, `background: color-mix(in srgb, var(--chart-N) 14%, transparent)`, `border: 1px solid color-mix(in srgb, var(--chart-N) 32%, transparent)`, `color: var(--chart-N)`, `font-weight: 600`.

### 5.4 Mandate Tags (`L/S` vs `L/F`)

- `L/S` (Long / Short): subtle outline pill (`1px solid var(--border)`, `color: var(--foreground)`).
- `L/F` (Long / Flat): subtle outline pill (`1px solid var(--card-border)`, `color: var(--muted-foreground)`).

---

## 6. Layout Architecture, Spacing Rhythm & Mobile Reflow (`360px`+)

### 6.1 Spacing & Radius Tokens

- **Max Content Width:** `1360px` centered (`mx-auto px-4 sm:px-6 lg:px-8`).
- **Vertical Section Rhythm:** `24px` (`space-y-6`) between major sections; `16px` (`gap-4`) between cards in a grid; `20px` (`p-5`) interior card padding (`p-4` on mobile `< 640px`).
- **Border Radius:** Cards `10px` (`rounded-[10px]`), inner KPI sub-cards `8px` (`rounded-lg`), action badges `6px` (`rounded-md`), pillar pills `9999px` (`rounded-full`).
- **Elevation:** Flat architectural hierarchy — rely on `1px solid var(--card-border)` hairlines and `--background` → `--card` → `--sidebar` luminance steps rather than heavy drop shadows.

### 6.2 Information Hierarchy (Top-to-Bottom Dashboard Flow)

1. **Institutional Masthead Bar (Sticky Top or Clean Header):**
   - Left: Serif title *"Gold Tactical Asset Allocation"* + subtle burnished gold rule + `As-Of: meta.as_of_date` & `meta.eval_start_date → meta.eval_end_date` badge.
   - Right: Live Alert Status pill (flashes subtle amber/emerald dot if `latest_alerts.any_action_today === true`, showing count of active transitions) + Light/Dark Mode toggle button.
2. **Market Telemetry Strip (5-column responsive ticker bar):**
   - `GLD` (`gld_close`, `gld_1d_pct`, `gld_ytd_pct`), `GC=F` (`gc_f_close`, `gc_f_1d_pct`), `DXY` (`dxy_close`, `dxy_1d_pct`), `US10Y` (`tnx_close`, `tnx_1d_chg_bps`), `VIX` (`vix_close`, `vix_1d_chg`).
   - Reflow: 2 columns on `360px`, 3 columns on `640px`, 5 columns on `1024px`+.
3. **Hero Executive Row (12-column grid: 5 + 7 on desktop, stacked on mobile):**
   - **Left (5 cols) — Composite TAA Gauge & Allocation Card:**
     - Semicircular or horizontal segmented score gauge (`-1.0` to `+1.0`) with burnished gold needle at `composite.score`.
     - Allocation Tier (`composite.tier`), Target Weight (`composite.weight * 100%`), Stance + Action badges, Signal Breadth bar (`bullish_count` / `neutral_count` / `bearish_count`), and 4-pillar breakdown mini bars (`composite.pillar_breakdown`).
     - Open Trade telemetry pill (if `composite.open_trade`).
   - **Right (7 cols) — Equity Curve & Drawdown Panel (Composite TAA vs GLD Buy & Hold):**
     - Dual stacked SVG chart (top 72%: equity curves starting at `$10,000`, bottom 28%: underwater drawdown area).
     - Timeframe selector pills (`1Y`, `3Y`, `5Y`, `Full 14Y`) + interactive crosshair tooltip displaying date, Composite equity, GLD equity, and drawdown %.
4. **Active Alerts & Recent Signal Transitions Banner (Conditional High-Visibility Strip):**
   - When `latest_alerts.any_action_today` is `true`, render an elevated accent-bordered banner highlighting `latest_alerts.active_actions` with quick-jump links to each signal's deep-dive drawer/card.
5. **8-Signal Quantitative Scorecard Table (Sortable & Filterable):**
   - Filter chips: `All (8)` + 4 Pillar pills + `Active Signals Only`.
   - Columns: Signal Name & Pillar | Mandate | Action | Stance | Indicator Value | Hit Rate % | CAGR % | Sharpe | MaxDD % | Profit Factor | Last Signal Date.
   - Sticky Composite TAA + GLD Benchmark comparison rows at bottom of table.
   - Clicking any row opens/scrolls to the **Signal Deep-Dive Inspector** below.
   - Mobile (`< 768px`): wrap table in `overflow-x-auto` with sticky first column (`Signal`) and subtle right-edge fade hint so `360px` never clips or breaks layout.
6. **Interactive Signal Deep-Dive Inspector (8-Signal Tab / Selector):**
   - Selector pills for all 8 signals (marked with action dots for active signals).
   - Displays full description, `formula_summary`, 6 KPI mini-cards (Hit Rate, CAGR, Sharpe, Sortino, MaxDD, Avg Hold Days), **2-panel synchronized SVG chart** (Top: 5Y `GLD` Close with `BUY ▲` / `SELL ▼` / `EXIT ◆` markers from `indicator_history.markers`; Bottom: `indicator_history.indicator` + `thresholds` dashed reference lines + state background shading), and **Recent Completed Trades** table (`recent_trades` + `open_trade`).
7. **Portfolio Analytics Row (2-column desktop, stacked mobile):**
   - **Monthly Returns Heatmap:** Year × Month grid (`2012`–`2026` + `YTD` column) with toggle between `Composite TAA`, `GLD Benchmark`, and any individual signal. Diverging emerald/ruby cell opacity calibrated for legibility in both themes.
   - **8×8 Signal Return Correlation Matrix:** Heatmap from `signal_correlation_matrix` with crisp numeric values inside cells and hover tooltip.
8. **Methodology & Data Quality Footer:**
   - Collapsible or compact card summarizing `data_quality` (3,772 bars, 9 tickers, `eval_window_nulls: 0`, 5 bps one-way cost, 252-day warm-up, strictly causal next-bar execution).

---

## 7. SVG Chart Styling Rules for Agito

- **Gridlines:** `1px`, `stroke: var(--card-border)`, `stroke-dasharray="3 3"`, horizontal only (avoid vertical gridline noise).
- **Axes:** No heavy black axis spines; use subtle `1px solid var(--card-border)` baseline only. Tick labels `12px` monospace (`var(--muted-foreground)`).
- **Line Weights:** Primary Composite / Indicator curve `2.2px` solid; Benchmark `1.6px` dashed (`5 4`); Threshold lines `1.2px` dashed (`4 4`) with right-aligned inline label pill.
- **Hover Crosshair:** Vertical `1px dashed var(--muted-foreground)` guideline + floating card (`background: var(--card)`, `border: 1px solid var(--border)`, `border-radius: 8px`, `padding: 10px 12px`) constrained within chart viewport bounds so it never overflows on mobile.
- **Number Formatting Convention (Matching `dashboard_payload.json`):**
  - `pct_ratio` (e.g., `-0.0932`): multiply by 100 → `"-9.32%"`
  - `zscore` (e.g., `+0.1284`): `"+0.13σ"`
  - `index_0_100` (e.g., `45.3341`): `"45.3"`
  - `level` (e.g., `23.25`): `"23.25"`
  - Prices: `"$340.79"`, Returns: `"+5.36%"` / `"-21.23%"`, Ratios: `"0.35"`, BPS: `"-4.6 bps"`.
