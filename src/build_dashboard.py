"""Build standalone institutional dark-desk HTML dashboard -> docs/index.html."""

from __future__ import annotations

from datetime import datetime, timezone
import html
import json
import numpy as np
import pandas as pd
import plotly.offline as py_offline

from config import (
    ABLATION_JSON,
    BACKTEST_PARQUET,
    BACKTEST_SUMMARY_JSON,
    DASHBOARD_HTML,
    DOCS_DIR,
    FEATURES_PARQUET,
    INITIAL_EQUITY,
    LIVE_CHALLENGER,
    LIVE_CHAMPION,
    NEWS_PARQUET,
    PAPER_LEDGER_CSV,
    RISK_BRIEF_JSON,
    SHADOW_RACE_JSON,
    SIGNALS_LOG_CSV,
    WEATHER_FCST_PARQUET,
    WEATHER_HIST_PARQUET,
)


def _load_json(path) -> dict:
    if path.exists():
        with open(path) as fh:
            return json.load(fh)
    return {}


def _safe_float(v, default=0.0) -> float:
    try:
        f = float(v)
        return f if np.isfinite(f) else default
    except Exception:
        return default


def _fmt_money(v: float) -> str:
    sign = "+" if v > 0 else ""
    return f"{sign}${v:,.2f}"


def _esc(s: object) -> str:
    return html.escape(str(s if s is not None else ""))


def build_dashboard() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    feat = pd.read_parquet(FEATURES_PARQUET)
    feat["date"] = pd.to_datetime(feat["date"]).dt.normalize()
    feat = feat.sort_values("date").reset_index(drop=True)
    latest = feat.iloc[-1]
    recent7 = feat.tail(7)
    recent90 = feat.tail(90)

    ablation = _load_json(ABLATION_JSON)
    summary = _load_json(BACKTEST_SUMMARY_JSON)
    risk = _load_json(RISK_BRIEF_JSON)
    shadow = _load_json(SHADOW_RACE_JSON)

    sigs = pd.read_csv(SIGNALS_LOG_CSV) if SIGNALS_LOG_CSV.exists() else pd.DataFrame()
    ledger = pd.read_csv(PAPER_LEDGER_CSV) if PAPER_LEDGER_CSV.exists() else pd.DataFrame()
    wf = pd.read_parquet(BACKTEST_PARQUET) if BACKTEST_PARQUET.exists() else pd.DataFrame()
    news = pd.read_parquet(NEWS_PARQUET) if NEWS_PARQUET.exists() else pd.DataFrame()

    # Latest signals
    sig_champ = {}
    sig_chall = {}
    if not sigs.empty:
        latest_sig_date = sigs["signal_date"].max()
        ls = sigs.loc[sigs["signal_date"] == latest_sig_date]
        c1 = ls.loc[ls["model"] == LIVE_CHAMPION]
        c2 = ls.loc[ls["model"] == LIVE_CHALLENGER]
        if not c1.empty:
            sig_champ = c1.iloc[-1].to_dict()
        if not c2.empty:
            sig_chall = c2.iloc[-1].to_dict()

    # Chart 1: SB 90d close + next-day P10/P50/P90 fan
    sb_dates = [d.strftime("%Y-%m-%d") for d in recent90["date"]]
    sb_closes = [round(float(x), 2) for x in recent90["sb_close"]]
    fcst_date = str(sig_champ.get("target_date", ""))
    sb_ref = _safe_float(sig_champ.get("sb_ref_close", sb_closes[-1]))
    p10_px = round(sb_ref * (1.0 + _safe_float(sig_champ.get("pred_p10_bps", 0.0)) / 10_000.0), 2)
    p50_px = round(sb_ref * (1.0 + _safe_float(sig_champ.get("pred_p50_bps", 0.0)) / 10_000.0), 2)
    p90_px = round(sb_ref * (1.0 + _safe_float(sig_champ.get("pred_p90_bps", 0.0)) / 10_000.0), 2)

    # Chart 2: Brazil CS rainfall (last 45d archive + next 14d forecast)
    br_wx_dates, br_wx_vals, br_wx_type = [], [], []
    frames = []
    if WEATHER_HIST_PARQUET.exists():
        wh = pd.read_parquet(WEATHER_HIST_PARQUET)
        wh = wh.loc[wh["region"] == "brazil_cs"].copy()
        wh["date"] = pd.to_datetime(wh["date"]).dt.normalize()
        wh = wh.sort_values("date").groupby("date", as_index=False)["precipitation_sum"].mean().tail(45)
        wh["kind"] = "Observed"
        frames.append(wh)
    if WEATHER_FCST_PARQUET.exists():
        wf_df = pd.read_parquet(WEATHER_FCST_PARQUET)
        wf_df = wf_df.loc[wf_df["region"] == "brazil_cs"].copy()
        wf_df["date"] = pd.to_datetime(wf_df["date"]).dt.normalize()
        last_obs = frames[0]["date"].max() if frames else pd.Timestamp("1900-01-01")
        wf_df = wf_df.loc[wf_df["date"] > last_obs].groupby("date", as_index=False)["precipitation_sum"].mean().head(16)
        wf_df["kind"] = "Forecast"
        frames.append(wf_df)
    if frames:
        br_all = pd.concat(frames, ignore_index=True).sort_values("date")
        br_wx_dates = [d.strftime("%Y-%m-%d") for d in br_all["date"]]
        br_wx_vals = [round(_safe_float(x), 1) for x in br_all["precipitation_sum"]]
        br_wx_type = br_all["kind"].tolist()

    # Chart 3: SB/RBOB ethanol-parity ratio & SB*USDBRL
    parity_dates = [d.strftime("%Y-%m-%d") for d in recent90["date"]]
    sb_rb_series = [round(_safe_float(x), 4) for x in recent90["sb_rb_ratio"]]
    sb_brl_series = [round(_safe_float(x), 2) for x in recent90["sb_brl"]]

    # Chart 4: $100K Walk-Forward Equity Curves
    eq_dates, eq_a, eq_ens, eq_bh, eq_trend = [], [], [], [], []
    if not wf.empty:
        wf = wf.sort_values("date").reset_index(drop=True)
        eq_dates = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in wf["date"]]
        eq_a = [round(float(x), 2) for x in (INITIAL_EQUITY + wf["Model_A_pnl"].cumsum())]
        eq_ens = [round(float(x), 2) for x in (INITIAL_EQUITY + wf["ENS_ABC_pnl"].cumsum())]
        eq_bh = [round(float(x), 2) for x in (INITIAL_EQUITY + wf["baseline_bh_pnl"].cumsum())]
        eq_trend = [round(float(x), 2) for x in (INITIAL_EQUITY + wf["baseline_trend_pnl"].cumsum())]

    # KPI values + modal payloads
    sb_close = _safe_float(latest.get("sb_close"))
    sb_1d_bps = _safe_float(latest.get("sb_ret_1d")) * 10_000.0
    sb_rb_val = _safe_float(latest.get("sb_rb_ratio"))
    sb_brl_val = _safe_float(latest.get("sb_brl"))
    usdbrl_val = _safe_float(latest.get("usdbrl_close"))
    cot_pct = _safe_float(latest.get("cot_mm_net_pct_oi"), np.nan)
    cot_pctile = _safe_float(latest.get("cot_mm_pct_oi_pctile_52w"), np.nan)
    br_p30 = _safe_float(latest.get("wx_brazil_cs_precip_30d"), np.nan)
    br_p30_anom = _safe_float(latest.get("wx_brazil_cs_precip_30d_anom"), np.nan)

    champ_eq = _safe_float(shadow.get("champion", {}).get("equity", INITIAL_EQUITY))
    champ_days = int(shadow.get("champion", {}).get("settled_days", 0))
    champ_pnl = _safe_float(shadow.get("champion", {}).get("net_pnl", 0.0))

    kpi_modals = {
        "sb_price": {
            "title": "ICE Sugar No. 11 (SB=F) Front-Month Close",
            "desc": "Continuous front-month raw sugar futures traded on ICE Futures US. Contract size: 112,000 lbs ($1,120 per 1.00 ¢/lb move, $11.20 per 0.01¢ tick). Settles 1:00 PM ET.",
            "source": "yfinance (SB=F)",
            "source_url": "https://finance.yahoo.com/quote/SB%3DF/",
            "rows": [
                {"date": pd.Timestamp(r["date"]).strftime("%Y-%m-%d"), "val": f"{r['sb_close']:.2f} ¢/lb ({r['sb_ret_1d']*100:+.2f}%)"}
                for _, r in recent7.iterrows()
            ],
        },
        "paper_acct": {
            "title": "$100,000 Paper Trading Account (Model_A Live)",
            "desc": "Strict out-of-sample live ledger. Counts ONLY trades where before_cutoff == True. Deducts $15.00 round-turn commission + 2 ticks ($22.40) slippage = $37.40 per round-turn contract. Starts cleanly at $100,000.00 (0 settled days).",
            "source": "reports/paper_ledger.csv",
            "source_url": "https://www.ice.com/products/23/Sugar-No-11-Futures",
            "rows": [
                {"date": "Starting Equity", "val": "$100,000.00"},
                {"date": "Settled Live Days", "val": str(champ_days)},
                {"date": "Net Live P&L", "val": _fmt_money(champ_pnl)},
                {"date": "Round-Turn Friction", "val": "$37.40 / contract"},
            ],
        },
        "signal_p50": {
            "title": "Next-Day Forecast (Model_A P50 Return)",
            "desc": "Quantile LightGBM median (P50) forward 1-day return forecast trained on returns, momentum, energy/ethanol parity (RBOB, Brent, WTI, ZC), and FX (USD/BRL, DXY). Never trained on raw price levels.",
            "source": "models/Model_A.joblib",
            "source_url": "https://lightgbm.readthedocs.io/",
            "rows": [
                {"date": "Target Date", "val": str(sig_champ.get("target_date", "—"))},
                {"date": "P10 / P50 / P90", "val": f"{_safe_float(sig_champ.get('pred_p10_bps')):+.0f} / {_safe_float(sig_champ.get('pred_p50_bps')):+.0f} / {_safe_float(sig_champ.get('pred_p90_bps')):+.0f} bps"},
                {"date": "Tail-Move Prob (>2σ)", "val": f"{_safe_float(sig_champ.get('tail_prob'))*100:.1f}%"},
                {"date": "Before Cutoff", "val": str(sig_champ.get("before_cutoff", "—"))},
            ],
        },
        "ethanol_parity": {
            "title": "SB / RBOB Ethanol-Parity Proxy",
            "desc": "Ratio of Sugar No. 11 (¢/lb) to RBOB Gasoline (¢/gal). Higher RBOB boosts hydrous ethanol profitability in Brazil Center-South, pulling cane away from sugar toward ethanol (bullish SB).",
            "source": "yfinance (SB=F / RB=F)",
            "source_url": "https://finance.yahoo.com/quote/RB%3DF/",
            "rows": [
                {"date": pd.Timestamp(r["date"]).strftime("%Y-%m-%d"), "val": f"{_safe_float(r['sb_rb_ratio']):.4f} | RB ${_safe_float(r['rb_close']):.3f}"}
                for _, r in recent7.iterrows()
            ],
        },
        "usdbrl": {
            "title": "USD/BRL & Brazilian Mill Revenue (SB × BRL)",
            "desc": "Weaker Brazilian Real (higher USD/BRL) raises local-currency sugar prices received by Center-South mills, incentivizing exports and pressuring USD-denominated SB=F lower.",
            "source": "yfinance (USDBRL=X)",
            "source_url": "https://finance.yahoo.com/quote/USDBRL%3DX/",
            "rows": [
                {"date": pd.Timestamp(r["date"]).strftime("%Y-%m-%d"), "val": f"BRL {_safe_float(r['usdbrl_close']):.4f} | SB×BRL {_safe_float(r['sb_brl']):.2f}"}
                for _, r in recent7.iterrows()
            ],
        },
        "cot_pos": {
            "title": "CFTC Managed Money Net Positioning (Lagged)",
            "desc": "Weekly CFTC Disaggregated COT futures-only Managed Money net % of Open Interest. Strictly lagged to Saturday following Friday 3:30 PM ET release so it never leaks into Friday's 1:00 PM ET SB settlement.",
            "source": "CFTC Disaggregated COT (080732)",
            "source_url": "https://www.cftc.gov/MarketReports/CommitmentsofTraders/index.htm",
            "rows": [
                {"date": "Latest Release Date", "val": str(latest["cot_release_date"].date()) if pd.notna(latest.get("cot_release_date")) else "—"},
                {"date": "MM Net % OI", "val": f"{cot_pct*100:+.1f}%" if np.isfinite(cot_pct) else "—"},
                {"date": "52-Week Percentile", "val": f"{cot_pctile*100:.0f}th" if np.isfinite(cot_pctile) else "—"},
                {"date": "Brazil 30d Rain Anom", "val": f"{br_p30_anom:+.0f} mm" if np.isfinite(br_p30_anom) else "—"},
            ],
        },
    }

    # Ablation rows HTML
    ablation_rows_html = ""
    for mname, label in [
        ("Model_A", "Model A (Baseline: Price+Energy+FX)"),
        ("Model_B", "Model B (+ Cane-Belt Weather)"),
        ("Model_C", "Model C (+ Lagged CFTC COT)"),
        ("ENS_ABC", "Challenger (ENS_ABC Ensemble)"),
    ]:
        m = ablation.get("models", {}).get(mname, {})
        tr = m.get("trading", {})
        if not m:
            continue
        ablation_rows_html += (
            f"<tr>"
            f"<td>{_esc(label)}</td>"
            f"<td class='num'>{m.get('n_features', 0)}</td>"
            f"<td class='num'>{m.get('mae_bps', 0):.1f}</td>"
            f"<td class='num'>{m.get('avg_pinball_bps', 0):.2f}</td>"
            f"<td class='num'>{m.get('dir_acc_pct', 0):.1f}%</td>"
            f"<td class='num'>{m.get('coverage_80_pct', 0):.1f}%</td>"
            f"<td class='num'>{_fmt_money(_safe_float(tr.get('net_pnl', 0)))}</td>"
            f"<td class='num'>{_safe_float(tr.get('sharpe', 0)):.2f}</td>"
            f"<td class='num'>{_fmt_money(_safe_float(tr.get('max_drawdown', 0)))}</td>"
            f"</tr>"
        )
    for bkey, blabel in [
        ("Always_Flat", "Naive: Always Flat (Cash)"),
        ("Buy_and_Hold", "Naive: Buy & Hold SB"),
        ("Trend_20d", "Naive: 20d Trend Follow"),
    ]:
        b = ablation.get("baselines", {}).get(bkey, {})
        if not b:
            continue
        ablation_rows_html += (
            f"<tr class='muted-row'>"
            f"<td>{_esc(blabel)}</td>"
            f"<td class='num'>—</td><td class='num'>—</td><td class='num'>—</td><td class='num'>—</td><td class='num'>—</td>"
            f"<td class='num'>{_fmt_money(_safe_float(b.get('net_pnl', 0)))}</td>"
            f"<td class='num'>{_safe_float(b.get('sharpe', 0)):.2f}</td>"
            f"<td class='num'>{_fmt_money(_safe_float(b.get('max_drawdown', 0)))}</td>"
            f"</tr>"
        )

    # Monthly P&L drawer HTML
    monthly_rows_html = ""
    for rec in reversed(summary.get("monthly_pnl", [])[-24:]):
        monthly_rows_html += (
            f"<tr>"
            f"<td>{_esc(rec.get('month'))}</td>"
            f"<td class='num'>{_fmt_money(_safe_float(rec.get('Model_A_pnl')))}</td>"
            f"<td class='num'>{_fmt_money(_safe_float(rec.get('ENS_ABC_pnl')))}</td>"
            f"<td class='num'>{_fmt_money(_safe_float(rec.get('baseline_bh_pnl')))}</td>"
            f"<td class='num'>{_fmt_money(_safe_float(rec.get('baseline_trend_pnl')))}</td>"
            f"</tr>"
        )

    # Shadow race table rows
    shadow_rows_html = ""
    for side_key in ("champion", "challenger"):
        s = shadow.get(side_key, {})
        badge = "badge-blue" if side_key == "champion" else "badge-purple"
        shadow_rows_html += (
            f"<tr>"
            f"<td><span class='badge {badge}'>{_esc(s.get('role', ''))}</span> <strong>{_esc(s.get('model', ''))}</strong></td>"
            f"<td class='num'>{int(s.get('settled_days', 0))}</td>"
            f"<td class='num'>{int(s.get('active_trades', 0))}</td>"
            f"<td class='num'>{_fmt_money(_safe_float(s.get('net_pnl', 0)))}</td>"
            f"<td class='num'>{_safe_float(s.get('return_pct', 0)):+.2f}%</td>"
            f"<td class='num'>{_safe_float(s.get('win_rate_pct', 0)):.1f}%</td>"
            f"<td class='num'>{_safe_float(s.get('sharpe', 0)):.2f}</td>"
            f"<td class='num'>${_safe_float(s.get('equity', INITIAL_EQUITY)):,.2f}</td>"
            f"</tr>"
        )

    # Pending/live signals & expandable 2-row-per-day ledger
    ledger_rows_html = ""
    if not ledger.empty:
        for _, r in ledger.sort_values(["target_date", "model"], ascending=[False, True]).head(60).iterrows():
            pos_lbl = str(r.get("signal_label", "FLAT"))
            pcls = "sig-long" if pos_lbl == "LONG" else ("sig-short" if pos_lbl == "SHORT" else "sig-flat")
            ledger_rows_html += (
                f"<tr>"
                f"<td>{_esc(r.get('target_date'))}</td>"
                f"<td>{_esc(r.get('model'))}</td>"
                f"<td><span class='sig-pill {pcls}'>{_esc(pos_lbl)}</span></td>"
                f"<td class='num'>{_safe_float(r.get('entry_close')):.2f} → {_safe_float(r.get('exit_close')):.2f}</td>"
                f"<td class='num'>{_safe_float(r.get('pred_p50_bps')):+.1f} bps</td>"
                f"<td class='num'>{_safe_float(r.get('realized_ret_bps')):+.1f} bps</td>"
                f"<td class='num'>{_fmt_money(_safe_float(r.get('net_pnl')))}</td>"
                f"<td>{'✅' if str(r.get('before_cutoff')).lower() in ('true', '1') else '⚠️'}</td>"
                f"</tr>"
                f"<tr class='rationale-row'><td colspan='8'><em>Why:</em> {_esc(r.get('rationale', ''))}</td></tr>"
            )
    elif not sigs.empty:
        for _, r in sigs.sort_values(["signal_date", "model"], ascending=[False, True]).head(10).iterrows():
            pos_lbl = str(r.get("signal_label", "FLAT"))
            pcls = "sig-long" if pos_lbl == "LONG" else ("sig-short" if pos_lbl == "SHORT" else "sig-flat")
            ledger_rows_html += (
                f"<tr>"
                f"<td>{_esc(r.get('target_date'))} <span class='muted'>(Pending)</span></td>"
                f"<td>{_esc(r.get('model'))}</td>"
                f"<td><span class='sig-pill {pcls}'>{_esc(pos_lbl)}</span></td>"
                f"<td class='num'>{_safe_float(r.get('sb_ref_close')):.2f} → —</td>"
                f"<td class='num'>{_safe_float(r.get('pred_p50_bps')):+.1f} bps</td>"
                f"<td class='num'>—</td>"
                f"<td class='num'>—</td>"
                f"<td>{'✅' if str(r.get('before_cutoff')).lower() in ('true', '1') else '⚠️'}</td>"
                f"</tr>"
                f"<tr class='rationale-row'><td colspan='8'><em>Why:</em> {_esc(r.get('rationale', ''))}</td></tr>"
            )
    else:
        ledger_rows_html = "<tr><td colspan='8' class='muted' style='text-align:center;padding:18px;'>Clean live ledger — $100,000.00 equity, 0 settled days. Waiting for next daily signal.</td></tr>"

    # Risk brief styling
    r_status = str(risk.get("status", "GREEN")).upper()
    r_cls = "risk-green" if r_status == "GREEN" else ("risk-amber" if r_status == "AMBER" else "risk-red")
    r_drivers = "".join(f"<li>{_esc(d)}</li>" for d in risk.get("drivers", []))

    headlines_html = ""
    if not news.empty:
        for _, hrow in news.head(8).iterrows():
            headlines_html += (
                f"<li><a href='{_esc(hrow.get('link', '#'))}' target='_blank' rel='noopener'>{_esc(hrow.get('title'))}</a> "
                f"<span class='muted'>({_esc(hrow.get('source', ''))})</span></li>"
            )

    sig_lbl = str(sig_champ.get("signal_label", "FLAT"))
    sig_cls = "sig-long" if sig_lbl == "LONG" else ("sig-short" if sig_lbl == "SHORT" else "sig-flat")
    cutoff_ok = str(sig_champ.get("before_cutoff", True)).lower() in ("true", "1")
    updated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    plotly_js = py_offline.get_plotlyjs()

    page_html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>ICE Sugar No. 11 (SB) — Quantitative Desk</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  <script>{plotly_js}</script>
  <style>
    :root {{
      --bg: #0b0f14;
      --surface: #121821;
      --surface-2: #17202b;
      --border: #222d3c;
      --text: #e6edf3;
      --muted: #8b9bb0;
      --green: #22c55e;
      --amber: #f59e0b;
      --red: #ef4444;
      --blue: #38bdf8;
      --purple: #a78bfa;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
      font-size: 14px;
    }}
    .mono, .num {{
      font-family: 'JetBrains Mono', ui-monospace, monospace;
      font-variant-numeric: tabular-nums;
    }}
    .status-strip {{
      background: #0e141c;
      border-bottom: 1px solid var(--border);
      padding: 8px 20px;
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      align-items: center;
      justify-content: space-between;
      font-size: 12px;
      color: var(--muted);
    }}
    .status-strip strong {{ color: var(--text); }}
    .wrap {{ max-width: 1360px; margin: 0 auto; padding: 18px 20px 44px; }}
    .risk-banner {{
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 18px;
      margin-bottom: 16px;
      background: var(--surface);
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      align-items: flex-start;
      justify-content: space-between;
    }}
    .risk-green {{ border-left: 4px solid var(--green); }}
    .risk-amber {{ border-left: 4px solid var(--amber); }}
    .risk-red {{ border-left: 4px solid var(--red); }}
    .risk-pill {{
      display: inline-block;
      padding: 2px 10px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.05em;
    }}
    .risk-green .risk-pill {{ background: rgba(34,197,94,0.16); color: var(--green); }}
    .risk-amber .risk-pill {{ background: rgba(245,158,11,0.16); color: var(--amber); }}
    .risk-red .risk-pill {{ background: rgba(239,68,68,0.16); color: var(--red); }}
    .risk-banner ul {{ margin: 6px 0 0 18px; padding: 0; color: var(--muted); font-size: 12.5px; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(6, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 18px;
    }}
    @media (max-width: 1180px) {{ .kpi-grid {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }} }}
    @media (max-width: 680px) {{ .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
    .kpi {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 13px 14px;
      cursor: pointer;
      transition: border-color .15s, background .15s;
      text-align: left;
      width: 100%;
      color: inherit;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
    }}
    .kpi:hover {{ border-color: var(--blue); background: var(--surface-2); }}
    .kpi-label {{ font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
    .kpi-val {{ font-size: 20px; font-weight: 600; margin-top: 6px; }}
    .kpi-sub {{ font-size: 11px; color: var(--muted); margin-top: 5px; }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px 18px;
      margin-bottom: 16px;
    }}
    .card h2 {{
      margin: 0 0 10px;
      font-size: 14.5px;
      font-weight: 600;
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 8px;
    }}
    .chart-box {{ width: 100%; min-height: 320px; }}
    .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
    @media (max-width: 960px) {{ .two-col {{ grid-template-columns: 1fr; }} }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
    th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
    th {{ color: var(--muted); font-weight: 500; font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.03em; }}
    td.num, th.num {{ text-align: right; }}
    .muted {{ color: var(--muted); }}
    .muted-row td {{ color: var(--muted); }}
    .rationale-row td {{ background: rgba(255,255,255,0.015); color: var(--muted); font-size: 11.8px; padding: 5px 10px 9px; }}
    .badge {{ padding: 2px 7px; border-radius: 5px; font-size: 10.5px; font-weight: 600; margin-right: 4px; }}
    .badge-blue {{ background: rgba(56,189,248,0.16); color: var(--blue); }}
    .badge-purple {{ background: rgba(167,139,250,0.16); color: var(--purple); }}
    .sig-pill {{ padding: 2px 8px; border-radius: 5px; font-size: 11px; font-weight: 700; }}
    .sig-long {{ background: rgba(34,197,94,0.18); color: var(--green); }}
    .sig-short {{ background: rgba(239,68,68,0.18); color: var(--red); }}
    .sig-flat {{ background: rgba(139,155,176,0.18); color: var(--muted); }}
    details summary {{ cursor: pointer; color: var(--blue); font-size: 12.5px; font-weight: 500; margin-top: 8px; }}
    .table-scroll {{ overflow-x: auto; }}
    .modal-bg {{
      display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.72);
      z-index: 1000; align-items: center; justify-content: center; padding: 20px;
    }}
    .modal-bg.open {{ display: flex; }}
    .modal {{
      background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
      max-width: 540px; width: 100%; padding: 20px;
    }}
    .modal h3 {{ margin: 0 0 8px; font-size: 16px; }}
    .modal p {{ color: var(--muted); font-size: 13px; margin: 0 0 12px; }}
    .modal-close {{
      float: right; background: transparent; border: 1px solid var(--border);
      color: var(--text); border-radius: 6px; padding: 3px 9px; cursor: pointer;
    }}
    .news-list {{ margin: 8px 0 0; padding-left: 18px; font-size: 12.5px; }}
    .news-list a {{ color: var(--blue); text-decoration: none; }}
    .news-list a:hover {{ text-decoration: underline; }}
    footer {{ text-align: center; color: var(--muted); font-size: 11.5px; margin-top: 24px; }}
  </style>
</head>
<body>
  <div class="status-strip">
    <div><strong>ICE Sugar No. 11 (SB=F)</strong> &nbsp;|&nbsp; Paper Trading &amp; Forecasting Desk &nbsp;|&nbsp; 112,000 lbs ($1,120 / 1.00¢)</div>
    <div class="mono">As of <strong>{_esc(str(latest['date'].date()))}</strong> &nbsp;|&nbsp; Cutoff 13:00 ET: <strong>{'PASS ✅' if cutoff_ok else 'LATE ⚠️'}</strong> &nbsp;|&nbsp; Built {updated_utc}</div>
  </div>

  <div class="wrap">
    <div class="risk-banner {r_cls}">
      <div style="flex:1;min-width:260px;">
        <div><span class="risk-pill">{_esc(r_status)} RISK REGIME</span> &nbsp;<strong>{_esc(risk.get('headline', 'Monitoring market regime.'))}</strong></div>
        <ul>{r_drivers}</ul>
        <details>
          <summary>Recent Sugar / Brazil / India / Ethanol Headlines</summary>
          <ul class="news-list">{headlines_html or '<li class="muted">No RSS headlines cached yet.</li>'}</ul>
        </details>
      </div>
      <div class="muted mono" style="font-size:11px;">Source: {_esc(risk.get('source', 'rule_based_fallback'))}</div>
    </div>

    <div class="kpi-grid">
      <button class="kpi" onclick="openModal('sb_price')">
        <div class="kpi-label">SB=F Front-Month</div>
        <div class="kpi-val mono">{sb_close:.2f} ¢/lb</div>
        <div class="kpi-sub mono">{sb_1d_bps:+.0f} bps (1d)</div>
      </button>
      <button class="kpi" onclick="openModal('paper_acct')">
        <div class="kpi-label">$100K Paper Account</div>
        <div class="kpi-val mono">${champ_eq:,.2f}</div>
        <div class="kpi-sub mono">{champ_days} settled days · {_fmt_money(champ_pnl)}</div>
      </button>
      <button class="kpi" onclick="openModal('signal_p50')">
        <div class="kpi-label">Next-Day Signal</div>
        <div class="kpi-val"><span class="sig-pill {sig_cls}" style="font-size:14px;">{_esc(sig_lbl)}</span></div>
        <div class="kpi-sub mono">P50 {_safe_float(sig_champ.get('pred_p50_bps')):+.1f} bps · Tail {_safe_float(sig_champ.get('tail_prob'))*100:.0f}%</div>
      </button>
      <button class="kpi" onclick="openModal('ethanol_parity')">
        <div class="kpi-label">SB / RBOB Parity Proxy</div>
        <div class="kpi-val mono">{sb_rb_val:.4f}</div>
        <div class="kpi-sub mono">RBOB 5d {_safe_float(latest.get('rb_ret_5d'))*100:+.1f}%</div>
      </button>
      <button class="kpi" onclick="openModal('usdbrl')">
        <div class="kpi-label">USD/BRL &amp; SB×BRL</div>
        <div class="kpi-val mono">{usdbrl_val:.4f}</div>
        <div class="kpi-sub mono">Mill rev proxy: {sb_brl_val:.2f}</div>
      </button>
      <button class="kpi" onclick="openModal('cot_pos')">
        <div class="kpi-label">COT Managed Money</div>
        <div class="kpi-val mono">{f'{cot_pct*100:+.1f}%' if np.isfinite(cot_pct) else '—'}</div>
        <div class="kpi-sub mono">{f'{cot_pctile*100:.0f}th 52w pctile' if np.isfinite(cot_pctile) else 'Friday-lagged'}</div>
      </button>
    </div>

    <div class="card">
      <h2>
        <span>SB=F Recent Close &amp; Forward P10 / P50 / P90 Forecast</span>
        <span class="muted mono" style="font-size:11.5px;">Target: {_esc(fcst_date or 'Next Session')} · Model_A</span>
      </h2>
      <div id="chart-sb" class="chart-box"></div>
    </div>

    <div class="two-col">
      <div class="card">
        <h2><span>Brazil Center-South Cane-Belt Rainfall (mm/day)</span><span class="muted mono" style="font-size:11px;">Ribeirão · Piracicaba · Uberaba</span></h2>
        <div id="chart-wx" class="chart-box"></div>
      </div>
      <div class="card">
        <h2><span>Ethanol Parity Proxy (SB/RBOB) &amp; SB×USDBRL</span><span class="muted mono" style="font-size:11px;">90d History</span></h2>
        <div id="chart-parity" class="chart-box"></div>
      </div>
    </div>

    <div class="card">
      <h2>
        <span>Live Shadow Race: Champion (Model_A) vs. Challenger (ENS_ABC)</span>
        <span class="muted mono" style="font-size:11.5px;">{_esc(shadow.get('verdict', 'HOLD_COLLECTING'))}</span>
      </h2>
      <p class="muted" style="margin:0 0 10px;font-size:12.5px;">{_esc(shadow.get('verdict_detail', ''))}</p>
      <div class="table-scroll">
        <table>
          <thead><tr><th>Model</th><th class="num">Settled Days</th><th class="num">Active Trades</th><th class="num">Net P&amp;L</th><th class="num">Return %</th><th class="num">Win Rate</th><th class="num">Sharpe</th><th class="num">Equity</th></tr></thead>
          <tbody>{shadow_rows_html}</tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <h2><span>Paper-Trading Ledger &amp; Trade Rationales</span><span class="muted mono" style="font-size:11px;">$37.40 round-turn friction · Max 1 contract</span></h2>
      <div class="table-scroll">
        <table>
          <thead><tr><th>Target Date</th><th>Model</th><th>Signal</th><th class="num">Entry → Exit</th><th class="num">Pred P50</th><th class="num">Realized</th><th class="num">Net P&amp;L</th><th>Cutoff</th></tr></thead>
          <tbody>{ledger_rows_html}</tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <h2><span>$100K Walk-Forward Backtest &amp; A/B/C/D Ablation</span><span class="muted mono" style="font-size:11px;">{_esc(ablation.get('oos_window', ''))} ({ablation.get('n_oos_days', 0)} OOS days)</span></h2>
      <div id="chart-eq" class="chart-box"></div>
      <div class="table-scroll" style="margin-top:12px;">
        <table>
          <thead><tr><th>Model / Baseline</th><th class="num">Feats</th><th class="num">MAE (bps)</th><th class="num">Pinball</th><th class="num">Dir Acc</th><th class="num">80% Cov</th><th class="num">Net P&amp;L</th><th class="num">Sharpe</th><th class="num">Max DD</th></tr></thead>
          <tbody>{ablation_rows_html}</tbody>
        </table>
      </div>
      <details>
        <summary>Monthly Backtest P&amp;L Breakdown (last 24 months)</summary>
        <div class="table-scroll" style="margin-top:8px;">
          <table>
            <thead><tr><th>Month</th><th class="num">Model_A</th><th class="num">ENS_ABC</th><th class="num">Buy &amp; Hold</th><th class="num">20d Trend</th></tr></thead>
            <tbody>{monthly_rows_html}</tbody>
          </table>
        </div>
      </details>
    </div>

    <footer>
      Research &amp; paper-trading desk only — not investment advice. Futures carry substantial leverage and overnight gap risk.<br/>
      Data sources: Yahoo Finance (`yfinance`), Open-Meteo Archive &amp; Forecast, CFTC Disaggregated COT, Google News RSS.
    </footer>
  </div>

  <div class="modal-bg" id="kpi-modal" onclick="if(event.target===this) closeModal()">
    <div class="modal">
      <button class="modal-close" onclick="closeModal()">✕</button>
      <h3 id="modal-title"></h3>
      <p id="modal-desc"></p>
      <table><tbody id="modal-rows"></tbody></table>
      <p style="margin-top:12px;font-size:11.5px;">Source: <a id="modal-src" href="#" target="_blank" rel="noopener" style="color:var(--blue);"></a></p>
    </div>
  </div>

  <script>
    const KPI_MODALS = {json.dumps(kpi_modals)};
    function openModal(key) {{
      const d = KPI_MODALS[key];
      if (!d) return;
      document.getElementById('modal-title').textContent = d.title;
      document.getElementById('modal-desc').textContent = d.desc;
      document.getElementById('modal-rows').innerHTML = d.rows.map(r =>
        `<tr><td class="muted">${{r.date}}</td><td class="num mono">${{r.val}}</td></tr>`
      ).join('');
      const s = document.getElementById('modal-src');
      s.textContent = d.source; s.href = d.source_url;
      document.getElementById('kpi-modal').classList.add('open');
    }}
    function closeModal() {{ document.getElementById('kpi-modal').classList.remove('open'); }}

    const baseLayout = {{
      paper_bgcolor: '#121821', plot_bgcolor: '#121821',
      font: {{ family: 'Inter, sans-serif', color: '#cbd5e1', size: 11 }},
      margin: {{ l: 52, r: 28, t: 20, b: 36 }},
      xaxis: {{ gridcolor: '#1f2937', linecolor: '#222d3c' }},
      yaxis: {{ gridcolor: '#1f2937', linecolor: '#222d3c' }},
      legend: {{ orientation: 'h', y: 1.12, x: 0 }},
      hovermode: 'x unified',
    }};
    const cfg = {{ responsive: true, displayModeBar: false }};

    // 1. SB close + forward P10/P50/P90
    const sbDates = {json.dumps(sb_dates)};
    const sbCloses = {json.dumps(sb_closes)};
    const fcstDate = {json.dumps(fcst_date)};
    const sbTraces = [{{
      x: sbDates, y: sbCloses, type: 'scatter', mode: 'lines',
      name: 'SB=F Close (¢/lb)', line: {{ color: '#38bdf8', width: 2 }}
    }}];
    if (fcstDate && sbDates.length > 0) {{
      const lastD = sbDates[sbDates.length - 1], lastP = sbCloses[sbCloses.length - 1];
      sbTraces.push({{ x: [lastD, fcstDate], y: [lastP, {p50_px}], type: 'scatter', mode: 'lines+markers', name: 'P50 Forecast', line: {{ color: '#22c55e', width: 2, dash: 'dash' }} }});
      sbTraces.push({{ x: [fcstDate, fcstDate], y: [{p10_px}, {p90_px}], type: 'scatter', mode: 'lines+markers', name: 'P10–P90 Band', line: {{ color: '#f59e0b', width: 4 }} }});
    }}
    Plotly.newPlot('chart-sb', sbTraces, {{ ...baseLayout, height: 310, yaxis: {{ ...baseLayout.yaxis, title: '¢/lb' }} }}, cfg);

    // 2. Brazil rainfall
    const wxDates = {json.dumps(br_wx_dates)};
    const wxVals = {json.dumps(br_wx_vals)};
    const wxColors = {json.dumps(['#38bdf8' if t == 'Observed' else '#a78bfa' for t in br_wx_type])};
    Plotly.newPlot('chart-wx', [{{
      x: wxDates, y: wxVals, type: 'bar', name: 'Rain (mm)', marker: {{ color: wxColors }}
    }}], {{ ...baseLayout, height: 300, yaxis: {{ ...baseLayout.yaxis, title: 'mm/day' }} }}, cfg);

    // 3. Parity ratio & SB*BRL
    Plotly.newPlot('chart-parity', [
      {{ x: {json.dumps(parity_dates)}, y: {json.dumps(sb_rb_series)}, type: 'scatter', mode: 'lines', name: 'SB/RBOB Ratio', line: {{ color: '#22c55e', width: 2 }} }},
      {{ x: {json.dumps(parity_dates)}, y: {json.dumps(sb_brl_series)}, type: 'scatter', mode: 'lines', name: 'SB × USD/BRL', yaxis: 'y2', line: {{ color: '#f59e0b', width: 1.8 }} }},
    ], {{
      ...baseLayout, height: 300,
      margin: {{ l: 52, r: 52, t: 20, b: 36 }},
      yaxis: {{ ...baseLayout.yaxis, title: 'SB/RB' }},
      yaxis2: {{ overlaying: 'y', side: 'right', title: 'BRL', showgrid: false, tickfont: {{ color: '#f59e0b' }} }}
    }}, cfg);

    // 4. Equity Curve
    Plotly.newPlot('chart-eq', [
      {{ x: {json.dumps(eq_dates)}, y: {json.dumps(eq_a)}, type: 'scatter', mode: 'lines', name: 'Model_A', line: {{ color: '#38bdf8', width: 2 }} }},
      {{ x: {json.dumps(eq_dates)}, y: {json.dumps(eq_ens)}, type: 'scatter', mode: 'lines', name: 'ENS_ABC', line: {{ color: '#a78bfa', width: 2 }} }},
      {{ x: {json.dumps(eq_dates)}, y: {json.dumps(eq_bh)}, type: 'scatter', mode: 'lines', name: 'Buy & Hold SB', line: {{ color: '#64748b', width: 1.3, dash: 'dot' }} }},
      {{ x: {json.dumps(eq_dates)}, y: {json.dumps(eq_trend)}, type: 'scatter', mode: 'lines', name: '20d Trend', line: {{ color: '#f59e0b', width: 1.3, dash: 'dash' }} }},
    ], {{ ...baseLayout, height: 340, yaxis: {{ ...baseLayout.yaxis, title: 'Equity ($)', tickprefix: '$' }} }}, cfg);
  </script>
</body>
</html>
"""
    DASHBOARD_HTML.write_text(page_html, encoding="utf-8")
    print(f"[dashboard] Built standalone institutional desk -> {DASHBOARD_HTML} ({len(page_html):,} bytes)")


def main() -> None:
    build_dashboard()


if __name__ == "__main__":
    main()
