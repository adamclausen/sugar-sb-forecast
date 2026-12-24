# ICE Sugar No. 11 (`SB`) — Forecasting & Paper Trading Desk

## Objective
Build a leak-free, automated daily directional/return forecasting pipeline for ICE Raw Sugar No. 11 futures (`SB=F`), paired with a $100,000 paper-trading ledger and a live GitHub Pages institutional desk dashboard (`docs/index.html`).

## Key Design Contracts
- **Target:** Forward 1-day (`r_fwd_1d`) and 5-day (`r_fwd_5d`) simple/log returns on `SB=F` (never raw price levels).
- **Contract Spec:** 112,000 lbs (`$1,120` per `1.00¢/lb` move). Minimum tick `0.01¢/lb` (`$11.20`).
- **Decision Cutoff:** 1:00 PM ET settlement (features strictly `<= t` close; CFTC COT lagged strictly to Friday 3:30 PM ET release date).
- **Models & Shadow Race:**
  - `Model A (Baseline)`: Price, momentum, volatility, energy/ethanol parity (`CL`/`BZ`, `RB`, `ZC`), and FX (`USDBRL`, `DXY`).
  - `Model B (+ Weather)`: Adds Brazil Center-South, India, and Thailand rolling rainfall/temp/soil-moisture/ET0 anomalies.
  - `Model C (+ COT)`: Adds strictly lagged Managed Money net positioning & % OI percentile.
  - `Challenger (ENS_ABC)`: Ensemble averaging predictions and tail-risk probability across A, B, and C.
- **Paper Trading Rules:**
  - `$100,000.00` starting equity (clean live ledger starts at `0` settled days).
  - Friction: `$15.00` round-turn commission + `2 ticks` (`$22.40`) slippage = `$37.40` per round-turn contract.
  - Position sizing: max 1 contract (`SB=F` is 112,000 lbs), volatility/uncertainty scaled via `P90 - P10` quantile width and tail-risk filter.
  - `before_cutoff == True` strictly validated on every live trade.
- **Automation:**
  - `.github/workflows/daily_run.yml`: Daily ~21:30 UTC (4:30 PM ET) Mon–Fri.
  - `.github/workflows/weekly_retrain.yml`: Sundays champion-vs-challenger retrain gate.

## Phases
1. **Setup & Data Ingestion** — `.venv`, incremental merge/dedupe Parquet ingesters for market (`yfinance`), weather (`Open-Meteo`), CFTC COT CSV, and Google News RSS.
2. **Feature Pipeline & Baselines** — Cutoff-aligned features (`<= t`), ethanol parity (`SB/RBOB`), BRL revenue (`SB*USDBRL`), weather anomalies, Friday-lagged COT; naive baselines (Flat, Buy & Hold, 20d Trend).
3. **Walk-Forward Modeling & Shadow Race** — Expanding-window quantile GBDTs (`P10/P50/P90`) + tail-move classifier (`|r_{t+1}| > 2σ`), threshold stability sweep, A/B/C/D ablation JSON.
4. **Paper Trading, Risk Brief & Dashboard** — `$100K` ledger settlement, Gemini Flash `GREEN/AMBER/RED` brief with rule-based fallback, dark institutional HTML dashboard (`docs/index.html`).
5. **Automation & Verification** — GitHub Actions workflows, full end-to-end test run, wipe offline dry-run rows from live ledger so account starts cleanly at `$100,000.00` (`0` settled days).
