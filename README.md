# ICE Sugar No. 11 (`SB=F`) — Forecasting & Paper Trading Desk

Live, leak-free **multi-horizon (`5d + 20d`) forecasting pipeline** and **$100,000 paper-trading desk** for **ICE Raw Sugar No. 11 futures (`SB=F`)**, built to understand the real-world drivers of global sugar prices and compare disciplined systematic models head-to-head against **Buy & Hold `SB`**.

- **Live Dashboard:** [https://adamclausen.github.io/sugar-sb-forecast/](https://adamclausen.github.io/sugar-sb-forecast/)
- **Contract Spec:** `112,000 lbs` (50 long tons) · `$1,120` per `1.00¢/lb` move · `$11.20` per `0.01¢` tick · Settles **1:00 PM ET**
- **Friction Modeled:** `$15.00` round-turn commission + `2 ticks` (`$22.40`) slippage = **`$37.40` per round-turn contract**

> **Research & paper-trading only — not investment advice.** Futures carry substantial leverage and overnight gap risk.

---

## 1. Inputs & Data Sources (Zero API Keys)

All raw data is fetched incrementally (merge & deduplicate onto Parquet — never overwriting full history) from free public sources:

| Category | Source | Series / Regions | Role |
|---|---|---|---|
| **Target** | Yahoo Finance (`yfinance`) | `SB=F` — ICE Sugar No. 11 continuous front-month | Modeled as **forward returns** (`5d` & `20d`), never raw price levels |
| **Energy / Ethanol Parity** | `yfinance` | `RB=F` (RBOB Gasoline), `BZ=F` (Brent Crude), `CL=F` (WTI), `ZC=F` (Corn) | Proxy for Brazil's sugar-vs-ethanol mill mix incentive |
| **FX & Macro** | `yfinance` | `USDBRL=X` (Brazilian Real), `DX-Y.NYB` (US Dollar Index) | Weak BRL encourages Brazilian sugar exports (bearish `SB`) |
| **Brazil Weather** | Open-Meteo Archive & Forecast | Ribeirão Preto (40%), Piracicaba (30%), Uberaba (30%) | Center-South cane belt (~80% of seaborne exports) |
| **India Weather** | Open-Meteo Archive & Forecast | Kolhapur / MH (50%), Lucknow / UP (50%) | Monsoon deficits & harvest rain → export-quota/ban risk |
| **Thailand Weather** | Open-Meteo Archive & Forecast | Nakhon Sawan (100%) | #2 global seaborne exporter |
| **Positioning** | CFTC Disaggregated COT (`080732`) | Managed Money net % OI & 52-week percentile | Crowding / squeeze risk filter (**lagged strictly post-Friday 3:30 PM ET release**) |
| **Local Brazil Ethanol** | CEPEA/ESALQ via `agrobr` | Weekly São Paulo hydrous ethanol (`BRL/L` & `USD/L`) | **Context monitor** — true Brazilian sugar-vs-ethanol parity floor (`~32 × USD/L` in `¢/lb`) |
| **Qualitative News** | Google News RSS (+ optional Gemini Flash) | `UNICA`, Brazil crush, India export quotas, Thailand harvest, ethanol parity | Daily `GREEN / AMBER / RED` tail-risk brief |

### Month-Specific Seasonal Crop Stress
Because the three major origins have different crop calendars, raw year-round rainfall blurs opposite effects. Weather features are signed so **positive = bullish supply stress for `SB=F`**:
- **Brazil Center-South:** Harvest `Apr–Nov` (wet = crush delay) · Growing `Dec–Mar` (dry = yield stress)
- **India (MH + UP):** Monsoon `Jun–Sep` (dry = crop loss / export-ban risk) · Harvest `Nov–Apr` (wet = crush delay)
- **Thailand (Nakhon Sawan):** Growing `May–Oct` (dry = yield stress) · Harvest `Nov–Apr` (wet = crush delay)

### Exact Model Feature Sets
- **`Model_A` (Live Champion — 9 features):** `sb_ret_5d`, `sb_ret_20d`, `rb_ret_5d`, `rb_ret_20d`, `bz_ret_5d`, `usdbrl_ret_5d`, `sb_rb_ratio_zscore_60d`, `wx_in_stress`, `wx_th_grow_dry`
- **`ENS_ABC` (Premium Shadow Model — 12 features):** Adds `wx_br_stress` (Brazil CS seasonal stress) + `cot_mm_net_pct_oi` & `cot_mm_pct_oi_pctile_52w` (Friday-lagged CFTC positioning)
- **Context Monitors (dashboard only):** `CEPEA` hydrous ethanol parity floor, `India/Thailand/Brazil` 45d observed + 14d forecast rainfall charts, `RSS` headlines

---

## 2. Analysis & Modeling Methodology

### Strict Anti-Leakage Rules
1. **Decision cutoff (`1:00 PM ET`):** Every feature on row `t` uses only data available at or before day `t` close.
2. **Weather lag:** Historical weather observations are lagged to `<= t - 1 day` to avoid UTC settlement overlap.
3. **COT lag:** Tuesday's positioning snapshot is released **Friday 3:30 PM ET** (after ICE settles), so it first enters Monday's close (`available_date = release_date + 1 day`).
4. **Walk-forward CV with embargo:** Expanding-window walk-forward (`min 504` training days, refit every `63` trading days) with a strict **`horizon`-day embargo gap** (`5d` / `20d`) so forward labels never overlap across train/test splits.
5. **Live gate:** Every logged paper trade records `before_cutoff == True` against `target_date 1:00 PM ET`.

### Why `5d + 20d` Multi-Horizon Ridge (and Why `1d` GBDTs Were Retired)
- **Signal & friction alignment:** The original `1-day` GBDT flipped `476` times over `7.7` years, burning **`-$17,802`** in friction (`-$16,940` net, Sharpe `-0.47`). Moving to **`5d + 20d` weekly/monthly swings** with a **`20-day` hold** and **`±0.25` z-score conviction deadzone** slashes turnover by **~93%**.
- **Regularization beats complexity:** Strongly regularized **Ridge (`alpha=500`)** outperformed shallow GBDTs at both `5d` and `20d` horizons and exposes interpretable **bps-per-`+1σ` feature weights** directly on the dashboard.
- **Blend formula:** `0.4 × z(pred_5d) + 0.6 × z(pred_20d)` using strictly causal expanding z-scores (`LONG` if `z > +0.25`, `SHORT` if `z < -0.25`, else `FLAT`).

---

## 3. Out-of-Sample Results (`2019-03-27` → `2026-12-22`, `1,950` Days)

| Model | Role | Features | Net P&L | Return | Sharpe | Max DD | Round-Turns | Friction |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| *Retired `1d` GBDT* | *Removed* | *46* | *`-$16,940`* | *-16.94%* | *-0.47* | *`-$26,154`* | *476* | *`-$17,802`* |
| **`Model_A`** | **Live Champion** | **9** | **`+$10,283`** | **+10.28%** | **+0.31** | **`-$12,970`** | **34** | **`-$1,253`** |
| **`ENS_ABC`** | **Premium (Shadow)** | **12** | **`+$14,204`** | **+14.20%** | **+0.39** | **`-$11,843`** | **23** | **`-$860`** |
| **`Buy & Hold SB`** | Benchmark | — | `+$5,705` | +5.70% | +0.13 | `-$16,397` | 0 | `-$19` |

### Rejected Tests (Kept Out of Live Model for Discipline)
- **`USD/INR` & `USD/THB`:** Degraded OOS P&L and Sharpe across all hold windows (`10d/15d/20d`).
- **`NOAA ONI` (El Niño / La Niña):** Lowered Max DD (`-$9,909`) but reduced Net P&L (`+$7,898`) and Sharpe (`+0.23`).
- **`CEPEA` replacing `RBOB`:** Strong standalone 20d IC (`-0.0730`) and lifted 20d IC (`+0.0073 → +0.0134`), but was choppier across hold windows than `Model_A` — kept live as a dashboard context monitor.

---

## 4. Automation & Repository Layout

- **Daily (`Mon–Fri 21:30 UTC` / `~4:30 PM ET`):** [`.github/workflows/daily_run.yml`](.github/workflows/daily_run.yml) refreshes market/weather/COT/news data, builds leak-free features, settles matured trades, logs next-day `Model_A` & `ENS_ABC` signals, updates the `GREEN/AMBER/RED` risk brief, rebuilds `docs/index.html`, and pushes to `main`.
- **Weekly (`Sundays 16:00 UTC`):** [`.github/workflows/weekly_retrain.yml`](.github/workflows/weekly_retrain.yml) retrains the walk-forward Ridge models and updates ablation reports.

```text
src/
  config.py                      # Paths, SB=F contract spec, friction & station weights
  ingest_market.py               # Incremental yfinance pull (SB, BZ, CL, RB, ZC, USDBRL, DXY)
  ingest_weather.py              # Open-Meteo archive + 16d forecast (BR/IN/TH)
  ingest_cot.py                  # Weekly CFTC COT (080732), Friday-lagged
  ingest_cepea.py                # CEPEA/ESALQ São Paulo hydrous ethanol (via agrobr)
  ingest_news.py                 # Targeted Google News RSS headlines
  features.py                    # Leak-free returns, parity, seasonal weather stress & COT
  train.py                       # Embargoed walk-forward 5d+20d Ridge & saved models
  predict_daily.py               # Daily Model_A & ENS_ABC signals + before_cutoff flag
  paper_trade_live.py            # $100K ledger settlement w/ $37.40 round-turn friction
  shadow_challenger.py           # Live Champion vs. Challenger tracking
  ai_risk_brief.py               # Gemini Flash GREEN/AMBER/RED brief (rule-based fallback)
  build_dashboard.py             # Standalone HTML dashboard -> docs/index.html (inline Plotly)
```

---

## Local Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python src/features.py
.venv/bin/python src/build_dashboard.py
open docs/index.html
```

*Data attributions: CEPEA/ESALQ ethanol series accessed via `agrobr` (CC BY-NC 4.0); weather data from Open-Meteo; positioning from CFTC Commitments of Traders; market bars via Yahoo Finance.*
