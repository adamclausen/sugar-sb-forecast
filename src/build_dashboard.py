"""Build the 3-page institutional ICE Sugar No. 11 (SB=F) desk:

  - docs/index.html     -> Live Cockpit (production only: forecast, risk brief, curve, race, live P&L)
  - docs/research.html  -> Research Lab (backtests, excl-best-month gate, 3-origin rain, experiments feed)
  - docs/models.html    -> Model Guide & Changelog (intuition, exact inputs/math, weights, evolution log)

Strictly embeds Plotly inline so all 3 pages render identically on GitHub Pages, Safari, Chrome, and offline.
"""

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
    DATA_DIR,
    DOCS_DIR,
    FEATURES_PARQUET,
    INITIAL_EQUITY,
    LIVE_CHAMPION,
    NEWS_PARQUET,
    PAPER_LEDGER_CSV,
    REPORTS_DIR,
    RISK_BRIEF_JSON,
    SHADOW_RACE_JSON,
    SIGNALS_LOG_CSV,
    WEATHER_FCST_PARQUET,
    WEATHER_HIST_PARQUET,
)

CURVE_JSON = DATA_DIR / "raw" / "market" / "sb_forward_curve.json"
CEPEA_PARQUET = DATA_DIR / "raw" / "cepea" / "cepea_ethanol_weekly.parquet"
EXP_DIR = REPORTS_DIR / "experiments"

FEATURE_LABELS = {
    "sb_ret_5d": "SB 5d Return (short momentum)",
    "sb_ret_20d": "SB 20d Return (mean reversion)",
    "rb_ret_5d": "RBOB Gasoline 5d Return",
    "rb_ret_20d": "RBOB Gasoline 20d Return",
    "bz_ret_5d": "Brent Crude 5d Return",
    "usdbrl_ret_5d": "USD/BRL 5d Return (FX export)",
    "sb_rb_ratio_zscore_60d": "SB/RBOB Parity Z-Score (60d)",
    "wx_in_stress": "India Seasonal Stress (Monsoon/Harvest)",
    "wx_th_grow_dry": "Thailand Growing Dryness (May–Oct)",
    "wx_br_stress": "Brazil CS Seasonal Stress",
    "cot_mm_net_pct_oi": "COT Managed Money Net % OI",
    "cot_mm_pct_oi_pctile_52w": "COT Managed Money 52w Pctile",
}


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
    sign = "+" if v > 0 else ("-" if v < 0 else "")
    return f"{sign}${abs(v):,.2f}"


def _esc(s: object) -> str:
    return html.escape(str(s if s is not None else ""))


def _shared_css() -> str:
    return """
    :root {
      --bg: #0b0f14; --surface: #121821; --surface-2: #17202b; --border: #222d3c;
      --text: #e6edf3; --muted: #8b9bb0; --green: #22c55e; --amber: #f59e0b;
      --red: #ef4444; --blue: #38bdf8; --purple: #a78bfa;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; background: var(--bg); color: var(--text); line-height: 1.45; font-size: 14px; }
    .mono, .num { font-family: 'JetBrains Mono', ui-monospace, monospace; font-variant-numeric: tabular-nums; }
    .topnav { background: #0e141c; border-bottom: 1px solid var(--border); padding: 0 20px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; }
    .nav-links { display: flex; gap: 4px; }
    .nav-link { color: var(--muted); text-decoration: none; padding: 11px 14px; font-size: 12.5px; font-weight: 500; border-bottom: 2px solid transparent; transition: all .15s; }
    .nav-link:hover { color: var(--text); }
    .nav-link.active { color: var(--text); border-bottom-color: var(--blue); }
    .nav-meta { font-size: 11.5px; color: var(--muted); padding: 8px 0; }
    .wrap { max-width: 1320px; margin: 0 auto; padding: 18px 20px 44px; }
    .risk-banner { border: 1px solid var(--border); border-radius: 10px; padding: 13px 18px; margin-bottom: 16px; background: var(--surface); display: flex; flex-wrap: wrap; gap: 14px; justify-content: space-between; }
    .risk-green { border-left: 4px solid var(--green); } .risk-amber { border-left: 4px solid var(--amber); } .risk-red { border-left: 4px solid var(--red); }
    .risk-pill { display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 11px; font-weight: 700; letter-spacing: 0.05em; }
    .risk-green .risk-pill { background: rgba(34,197,94,0.16); color: var(--green); }
    .risk-amber .risk-pill { background: rgba(245,158,11,0.16); color: var(--amber); }
    .risk-red .risk-pill { background: rgba(239,68,68,0.16); color: var(--red); }
    .risk-banner ul { margin: 5px 0 0 18px; padding: 0; color: var(--muted); font-size: 12.5px; }
    .kpi-grid { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 12px; margin-bottom: 16px; }
    @media (max-width: 1160px) { .kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
    @media (max-width: 640px) { .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
    .kpi { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; text-align: left; color: inherit; display: flex; flex-direction: column; justify-content: space-between; }
    .kpi-label { font-size: 10.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .kpi-val { font-size: 19px; font-weight: 600; margin-top: 5px; }
    .kpi-sub { font-size: 11px; color: var(--muted); margin-top: 4px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px; margin-bottom: 16px; }
    .card h2 { margin: 0 0 10px; font-size: 14px; font-weight: 600; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }
    .two-col { display: grid; grid-template-columns: 1.45fr 1fr; gap: 16px; }
    .two-even { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
    .three-col { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; }
    @media (max-width: 960px) { .two-col, .two-even, .three-col { grid-template-columns: 1fr; } }
    table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
    th, td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }
    th { color: var(--muted); font-weight: 500; font-size: 11px; text-transform: uppercase; letter-spacing: 0.03em; }
    td.num, th.num { text-align: right; }
    .muted { color: var(--muted); }
    .rationale-row td { background: rgba(255,255,255,0.02); color: var(--muted); font-size: 11.8px; padding: 6px 10px 9px; }
    .badge { padding: 2px 7px; border-radius: 4px; font-size: 10px; font-weight: 700; display: inline-block; }
    .badge-blue { background: rgba(56,189,248,0.18); color: var(--blue); }
    .badge-amber { background: rgba(245,158,11,0.18); color: var(--amber); }
    .badge-green { background: rgba(34,197,94,0.18); color: var(--green); }
    .badge-red { background: rgba(239,68,68,0.18); color: var(--red); }
    .badge-muted { background: rgba(139,155,176,0.18); color: var(--muted); }
    .sig-pill { padding: 2px 8px; border-radius: 5px; font-size: 11px; font-weight: 700; display: inline-block; }
    .sig-long { background: rgba(34,197,94,0.18); color: var(--green); }
    .sig-short { background: rgba(239,68,68,0.18); color: var(--red); }
    .sig-flat { background: rgba(139,155,176,0.18); color: var(--muted); }
    .tab-bar { display: flex; gap: 8px; flex-wrap: wrap; margin: 8px 0 8px; }
    .tab-btn { background: var(--surface-2); border: 1px solid var(--border); color: var(--muted); padding: 6px 12px; border-radius: 7px; cursor: pointer; font-family: inherit; font-size: 12px; font-weight: 500; }
    .tab-btn.active { border-color: #3b82f6; color: var(--text); background: rgba(59,130,246,0.15); }
    .expand-btn { background: transparent; border: 0; color: var(--blue); cursor: pointer; font-family: inherit; font-size: 12px; padding: 0; }
    .clickable-row { cursor: pointer; }
    .clickable-row:hover td { background: rgba(255,255,255,0.025); }
    details summary { cursor: pointer; color: var(--blue); font-size: 12.5px; font-weight: 500; margin-top: 8px; }
    .table-scroll { overflow-x: auto; }
    .gate-banner { border: 1px solid var(--border); border-left: 4px solid var(--blue); background: var(--surface); border-radius: 10px; padding: 13px 16px; margin-bottom: 16px; font-size: 12.5px; }
    .news-list { margin: 8px 0 0; padding-left: 18px; font-size: 12.5px; }
    .news-list a { color: var(--blue); text-decoration: none; }
    code { background: var(--surface-2); padding: 1px 5px; border-radius: 4px; font-family: 'JetBrains Mono', monospace; font-size: 11.5px; }
    footer { text-align: center; color: var(--muted); font-size: 11.5px; margin-top: 24px; }
    """


def _page_shell(title: str, active: str, meta_right: str, body: str, plotly_js: str | None = None, extra_js: str = "") -> str:
    links = [
        ("index.html", "Live Cockpit", active == "cockpit"),
        ("research.html", "Research Lab", active == "research"),
        ("models.html", "Model Guide &amp; Log", active == "models"),
    ]
    nav_html = "".join(
        f"<a class='nav-link {'active' if is_act else ''}' href='{href}'>{lbl}</a>"
        for href, lbl, is_act in links
    )
    plotly_tag = f"<script>{plotly_js}</script>" if plotly_js else ""
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{_esc(title)}</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  {plotly_tag}
  <style>{_shared_css()}</style>
</head>
<body>
  <header class="topnav">
    <div style="display:flex;align-items:center;gap:14px;flex-wrap:wrap;">
      <strong style="font-size:13.5px;white-space:nowrap;">ICE Sugar No. 11 <span class="mono muted">(SB=F)</span></strong>
      <nav class="nav-links">{nav_html}</nav>
    </div>
    <div class="nav-meta mono">{meta_right}</div>
  </header>
  <main class="wrap">
    {body}
    <footer>
      Research &amp; paper-trading desk only — not investment advice. Futures carry leverage and overnight gap risk.<br/>
      Sources: Yahoo Finance, Open-Meteo, CFTC Disaggregated COT, CEPEA/ESALQ (via <code>agrobr</code>), Google News RSS.
    </footer>
  </main>
  <script>{extra_js}</script>
</body>
</html>
"""


def _best_month_stats(wf: pd.DataFrame, col: str) -> tuple[float, float]:
    """Return (net_excl_best_month, calmar) for a P&L column."""
    if wf.empty or col not in wf.columns:
        return 0.0, 0.0
    pnl = wf[col].to_numpy(dtype=float)
    net = float(pnl.sum())
    ym = pd.to_datetime(wf["date"]).dt.strftime("%Y-%m")
    monthly = pd.Series(pnl).groupby(ym).sum()
    ex_best = float(net - monthly.max()) if not monthly.empty else net
    eq = INITIAL_EQUITY + np.cumsum(pnl)
    peak = np.maximum.accumulate(np.concatenate([[INITIAL_EQUITY], eq]))[1:]
    max_dd = float(np.min(eq - peak))
    years = max(len(pnl) / 252.0, 0.1)
    calmar = float(((net / INITIAL_EQUITY) / years) / (abs(max_dd) / INITIAL_EQUITY)) if max_dd < 0 else 0.0
    return ex_best, calmar


def build_dashboard() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    feat = pd.read_parquet(FEATURES_PARQUET)
    feat["date"] = pd.to_datetime(feat["date"]).dt.normalize()
    feat = feat.sort_values("date").reset_index(drop=True)
    latest = feat.iloc[-1]
    recent90 = feat.tail(90)

    ablation = _load_json(ABLATION_JSON)
    summary = _load_json(BACKTEST_SUMMARY_JSON)
    risk = _load_json(RISK_BRIEF_JSON)
    shadow = _load_json(SHADOW_RACE_JSON)
    curve = _load_json(CURVE_JSON)

    sigs = pd.read_csv(SIGNALS_LOG_CSV) if SIGNALS_LOG_CSV.exists() else pd.DataFrame()
    ledger = pd.read_csv(PAPER_LEDGER_CSV) if PAPER_LEDGER_CSV.exists() else pd.DataFrame()
    wf = pd.read_parquet(BACKTEST_PARQUET) if BACKTEST_PARQUET.exists() else pd.DataFrame()
    news = pd.read_parquet(NEWS_PARQUET) if NEWS_PARQUET.exists() else pd.DataFrame()

    cepea_brl, cepea_usd, cepea_eq = np.nan, np.nan, np.nan
    if CEPEA_PARQUET.exists():
        cdf = pd.read_parquet(CEPEA_PARQUET).sort_values("date")
        if not cdf.empty:
            cepea_brl = _safe_float(cdf["ethanol_brl_l"].iloc[-1], np.nan)
            cepea_usd = _safe_float(cdf["ethanol_usd_l"].iloc[-1], np.nan)
            cepea_eq = cepea_usd * 32.0 if np.isfinite(cepea_usd) else np.nan

    as_of_str = str(latest["date"].date())
    updated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    latest_sig_dt = str(sigs["signal_date"].max()) if not sigs.empty else as_of_str
    sig_champ = {}
    if not sigs.empty:
        c1 = sigs.loc[(sigs["signal_date"] == latest_sig_dt) & (sigs["model"] == LIVE_CHAMPION)]
        if not c1.empty:
            sig_champ = c1.iloc[-1].to_dict()

    cutoff_ok = str(sig_champ.get("before_cutoff", True)).lower() in ("true", "1")
    n_settled = int(ledger.loc[ledger["model"] == LIVE_CHAMPION].shape[0]) if not ledger.empty else 0
    meta_right = f"As of <strong>{_esc(as_of_str)}</strong> · Cutoff 13:00 ET: <strong>{'PASS ✅' if cutoff_ok else 'LATE ⚠️'}</strong> · Frozen OOS: <strong>{n_settled}/30d</strong> · {updated_utc}"
    plotly_js = py_offline.get_plotlyjs()

    # Shared live metrics
    sb_close = _safe_float(latest.get("sb_close"))
    sb_1d_bps = _safe_float(latest.get("sb_ret_1d")) * 10_000.0
    usdbrl_val = _safe_float(latest.get("usdbrl_close"))
    usdbrl_5d = _safe_float(latest.get("usdbrl_ret_5d"))
    rb_5d = _safe_float(latest.get("rb_ret_5d"))
    bz_5d = _safe_float(latest.get("bz_ret_5d"))
    cot_pct = _safe_float(latest.get("cot_mm_net_pct_oi"), np.nan)
    cot_pctile = _safe_float(latest.get("cot_mm_pct_oi_pctile_52w"), np.nan)
    in_anom = _safe_float(latest.get("wx_india_precip_30d_anom"), np.nan)
    th_anom = _safe_float(latest.get("wx_thailand_precip_30d_anom"), np.nan)
    br_anom = _safe_float(latest.get("wx_brazil_cs_precip_30d_anom"), np.nan)
    champ_eq = _safe_float(shadow.get("champion", {}).get("equity", INITIAL_EQUITY))
    champ_pnl = _safe_float(shadow.get("champion", {}).get("net_pnl", 0.0))

    sig_lbl = str(sig_champ.get("signal_label", "FLAT"))
    sig_cls = "sig-long" if sig_lbl == "LONG" else ("sig-short" if sig_lbl == "SHORT" else "sig-flat")
    sig_z = _safe_float(sig_champ.get("blend_z"))
    sig_5d_bps = _safe_float(sig_champ.get("pred_p50_bps"))
    sig_20d_bps = _safe_float(sig_champ.get("pred_p50_20d_bps"))
    sb_ref = _safe_float(sig_champ.get("sb_ref_close", sb_close))

    # =========================================================================
    # PAGE 1: LIVE COCKPIT (docs/index.html) — Production ONLY
    # =========================================================================
    r_status = str(risk.get("status", "GREEN")).upper()
    r_cls = "risk-green" if r_status == "GREEN" else ("risk-amber" if r_status == "AMBER" else "risk-red")
    r_drivers = "".join(f"<li>{_esc(d)}</li>" for d in risk.get("drivers", []))
    headlines_html = "".join(
        f"<li><a href='{_esc(h.get('link', '#'))}' target='_blank' rel='noopener'>{_esc(h.get('title'))}</a> <span class='muted'>({_esc(h.get('source', ''))})</span></li>"
        for _, h in news.head(6).iterrows()
    ) if not news.empty else "<li class='muted'>No RSS headlines cached yet.</li>"

    # Forward curve summary
    curve_pts = curve.get("contracts", [])
    curve_labels = [p["label"] for p in curve_pts]
    curve_vals = [p["close"] for p in curve_pts]
    curve_struct = str(curve.get("structure", "N/A"))
    curve_spr = curve.get("front_minus_second_cent")
    curve_spr_s = f"{curve_spr:+.2f}¢" if curve_spr is not None else "—"

    # SB 90d close + 5d/20d forecast fan
    sb_dates = [d.strftime("%Y-%m-%d") for d in recent90["date"]]
    sb_closes = [round(float(x), 2) for x in recent90["sb_close"]]
    last_dt = pd.Timestamp(recent90["date"].iloc[-1])
    fcst_5d_date = (last_dt + pd.tseries.offsets.BDay(5)).strftime("%Y-%m-%d")
    fcst_20d_date = (last_dt + pd.tseries.offsets.BDay(20)).strftime("%Y-%m-%d")
    p50_5d = round(sb_ref * (1.0 + sig_5d_bps / 10_000.0), 2)
    p10_5d = round(sb_ref * (1.0 + _safe_float(sig_champ.get("pred_p10_bps")) / 10_000.0), 2)
    p90_5d = round(sb_ref * (1.0 + _safe_float(sig_champ.get("pred_p90_bps")) / 10_000.0), 2)
    p50_20d = round(sb_ref * (1.0 + sig_20d_bps / 10_000.0), 2)
    p10_20d = round(sb_ref * (1.0 + _safe_float(sig_champ.get("pred_p10_20d_bps")) / 10_000.0), 2)
    p90_20d = round(sb_ref * (1.0 + _safe_float(sig_champ.get("pred_p90_20d_bps")) / 10_000.0), 2)

    # Live Model Race rows
    race_rows_html = ""
    any_settled = False
    for mkey, mlabel, mcolor in [
        ("Model_A", "Model A (Live, +IN/TH)", "#38bdf8"),
        ("ENS_ABC", "ENS_ABC (Premium: BR+IN+TH+COT)", "#f59e0b"),
        ("Buy_and_Hold", "Buy & Hold SB (Benchmark)", "#94a3b8"),
    ]:
        if mkey == "Buy_and_Hold":
            race_rows_html += (
                f"<tr><td><span style='color:{mcolor};font-weight:600;'>{_esc(mlabel)}</span></td>"
                f"<td class='mono'>{n_settled}</td><td class='mono muted'>—</td><td class='muted'>—</td>"
                f"<td class='mono'>LONG</td><td class='mono muted'>—</td></tr>"
            )
            continue
        sub = ledger.loc[ledger["model"] == mkey] if not ledger.empty else pd.DataFrame()
        n_s = int(len(sub))
        if n_s > 0:
            any_settled = True
        live_net = float(sub["net_pnl"].sum()) if n_s > 0 else 0.0
        wr = f"{(sub['net_pnl'] > 0).mean() * 100:.1f}%" if n_s > 0 else "—"
        sr_df = sigs.loc[(sigs["model"] == mkey) & (sigs["signal_date"] == latest_sig_dt)] if not sigs.empty else pd.DataFrame()
        if not sr_df.empty:
            sr = sr_df.iloc[-1]
            sl = str(sr.get("signal_label", "FLAT"))
            sig_disp = f"{sl} (z={_safe_float(sr.get('blend_z')):+.2f})"
            est = _fmt_money(_safe_float(sr.get("expected_move_usd"))) if sl != "FLAT" else "$0.00"
        else:
            sig_disp, est = "FLAT", "$0.00"
        race_rows_html += (
            f"<tr><td><span style='color:{mcolor};font-weight:600;'>{_esc(mlabel)}</span></td>"
            f"<td class='mono'>{n_s}</td><td class='mono'>{_fmt_money(live_net) if live_net != 0 else '$0.00'}</td>"
            f"<td class='mono muted'>{wr}</td><td class='mono'>{_esc(sig_disp)}</td><td class='mono'>{est}</td></tr>"
        )
    race_leader = "Live P&L leader tracking" if any_settled else "Pending live settlement"

    # Tabbed P&L records
    pnl_records = []
    if not sigs.empty:
        settled_keys = set(zip(ledger["target_date"].astype(str), ledger["model"].astype(str))) if not ledger.empty else set()
        for _, sr in sigs.sort_values(["target_date", "model"], ascending=[False, True]).iterrows():
            td, mk = str(sr.get("target_date", "")), str(sr.get("model", ""))
            if (td, mk) in settled_keys:
                continue
            sl = str(sr.get("signal_label", "FLAT"))
            est_u = _safe_float(sr.get("expected_move_usd")) if sl != "FLAT" else 0.0
            pnl_records.append({
                "date": td, "model": mk,
                "label": "Model A (Live)" if mk == "Model_A" else "ENS_ABC (Premium)",
                "color": "#38bdf8" if mk == "Model_A" else "#f59e0b",
                "status": "Pending", "signal": f"{sl} (z={_safe_float(sr.get('blend_z')):+.2f})",
                "est_pnl": _fmt_money(est_u) if est_u != 0 else "$0.00", "actual_pnl": "Pending",
                "rationale": str(sr.get("rationale", "")), "bucket": "pending",
            })
    if not ledger.empty:
        latest_td = str(ledger["target_date"].max())
        for _, r in ledger.sort_values(["target_date", "model"], ascending=[False, True]).head(80).iterrows():
            td, mk = str(r.get("target_date", "")), str(r.get("model", ""))
            pnl_records.append({
                "date": td, "model": mk,
                "label": "Model A (Live)" if mk == "Model_A" else "ENS_ABC (Premium)",
                "color": "#38bdf8" if mk == "Model_A" else "#f59e0b",
                "status": "Settled", "signal": str(r.get("signal_label", "FLAT")),
                "est_pnl": f"{_safe_float(r.get('pred_p50_bps')):+.0f} bps",
                "actual_pnl": _fmt_money(_safe_float(r.get("net_pnl"))),
                "rationale": str(r.get("rationale", "")),
                "bucket": "latest_settled" if td == latest_td else "settled",
            })

    # Top 3 Key Drivers
    def _lean(d: str) -> str:
        return {
            "BULL": "<span class='sig-pill sig-long'>BULLISH SB</span>",
            "BEAR": "<span class='sig-pill sig-short'>BEARISH SB</span>",
        }.get(d, "<span class='sig-pill sig-flat'>NEUTRAL</span>")

    parity_note = (
        f"SB ({sb_close:.2f}¢) is right near Brazil's hydrous ethanol floor (~{cepea_eq:.1f}¢ eq)."
        if np.isfinite(cepea_eq) and abs(sb_close - cepea_eq) <= 1.0
        else (f"SB ({sb_close:.2f}¢) is {'above' if sb_close > cepea_eq else 'below'} Brazil's ethanol floor (~{cepea_eq:.1f}¢ eq)." if np.isfinite(cepea_eq) else "")
    )
    top3_rows = "".join([
        f"<tr><td><strong>CEPEA Ethanol Parity</strong></td><td class='mono'>{f'R${cepea_brl:.2f}/L · ~{cepea_eq:.1f}¢ eq' if np.isfinite(cepea_eq) else '—'}</td><td>{_lean('BULL' if np.isfinite(cepea_eq) and cepea_eq > sb_close + 0.5 else ('BEAR' if np.isfinite(cepea_eq) and cepea_eq < sb_close - 0.5 else 'NEUTRAL'))}</td><td class='muted'>Real São Paulo ethanol floor; limits sugar downside when near/above SB.</td></tr>",
        f"<tr><td><strong>USD/BRL (Brazil FX)</strong></td><td class='mono'>{usdbrl_val:.4f} (5d {usdbrl_5d*100:+.1f}%)</td><td>{_lean('BEAR' if usdbrl_5d > 0.01 else ('BULL' if usdbrl_5d < -0.01 else 'NEUTRAL'))}</td><td class='muted'>Weaker Real boosts mill export revenues → bearish USD-priced SB.</td></tr>",
        f"<tr><td><strong>CFTC Managed Money</strong></td><td class='mono'>{f'{cot_pct*100:+.1f}% OI ({cot_pctile*100:.0f}th)' if np.isfinite(cot_pct) else '—'}</td><td>{_lean('BEAR' if np.isfinite(cot_pctile) and cot_pctile >= 0.90 else ('BULL' if np.isfinite(cot_pctile) and cot_pctile <= 0.10 else 'NEUTRAL'))}</td><td class='muted'>Lagged fund crowding (post-Fri 3:30 PM ET); extremes flag squeeze risk.</td></tr>",
    ])

    cockpit_body = f"""
    <div class="risk-banner {r_cls}">
      <div style="flex:1;min-width:260px;">
        <div><span class="risk-pill">{_esc(r_status)} RISK REGIME</span> &nbsp;<strong>{_esc(risk.get('headline', ''))}</strong></div>
        <ul>{r_drivers}</ul>
        <details><summary>Latest Sugar Headlines (RSS)</summary><ul class="news-list">{headlines_html}</ul></details>
      </div>
      <div class="muted mono" style="font-size:11px;">{_esc(risk.get('source', 'fallback'))}</div>
    </div>

    <div class="kpi-grid">
      <div class="kpi"><div class="kpi-label">SB=F Close</div><div class="kpi-val mono">{sb_close:.2f}¢</div><div class="kpi-sub mono">{sb_1d_bps:+.0f} bps (1d)</div></div>
      <div class="kpi"><div class="kpi-label">$100K Live Acct</div><div class="kpi-val mono">${champ_eq:,.2f}</div><div class="kpi-sub mono">{n_settled} settled · {_fmt_money(champ_pnl)}</div></div>
      <div class="kpi"><div class="kpi-label">Model A Signal</div><div class="kpi-val"><span class="sig-pill {sig_cls}" style="font-size:14px;">{_esc(sig_lbl)}</span></div><div class="kpi-sub mono">z={sig_z:+.2f} · 20d Hold</div></div>
      <div class="kpi"><div class="kpi-label">Forward Curve</div><div class="kpi-val mono">{curve_spr_s}</div><div class="kpi-sub">{'Backwardation' if (curve_spr or 0) > 0.05 else ('Contango' if (curve_spr or 0) < -0.05 else 'Flat')}</div></div>
      <div class="kpi"><div class="kpi-label">CEPEA Ethanol</div><div class="kpi-val mono">{f'~{cepea_eq:.1f}¢' if np.isfinite(cepea_eq) else '—'}</div><div class="kpi-sub mono">{f'R${cepea_brl:.2f}/L' if np.isfinite(cepea_brl) else 'parity floor'}</div></div>
      <div class="kpi"><div class="kpi-label">COT Managed $</div><div class="kpi-val mono">{f'{cot_pct*100:+.1f}%' if np.isfinite(cot_pct) else '—'}</div><div class="kpi-sub mono">{f'{cot_pctile*100:.0f}th 52w pctile' if np.isfinite(cot_pctile) else 'Fri-lagged'}</div></div>
    </div>

    <div class="two-col">
      <div class="card">
        <h2><span>SB=F 90-Day Price &amp; 5d / 20d Forecast</span><span class="muted mono" style="font-size:11px;">5d: {p50_5d:.2f}¢ · 20d: {p50_20d:.2f}¢</span></h2>
        <div id="chart-sb" style="width:100%;height:265px;"></div>
      </div>
      <div class="card">
        <h2><span>Live ICE SB Forward Curve</span><span class="muted mono" style="font-size:11px;">{_esc(curve_struct)}</span></h2>
        <div id="chart-curve" style="width:100%;height:265px;"></div>
      </div>
    </div>

    <div class="card">
      <h2 style="text-transform:uppercase;letter-spacing:0.04em;font-size:13px;"><span>Live Model Race: Model A vs. ENS_ABC (Premium) vs. Buy &amp; Hold SB</span></h2>
      <p class="muted" style="margin:-4px 0 8px;font-size:12px;">Leader: <strong style="color:var(--text);">{_esc(race_leader)}</strong> &middot; Latest signal: {_esc(latest_sig_dt)}</p>
      <div class="table-scroll">
        <table>
          <thead><tr><th>Model</th><th>Settled Days</th><th>Live Net P&amp;L</th><th>Win Rate</th><th>Latest Signal</th><th>Est. 20d P&amp;L</th></tr></thead>
          <tbody>{race_rows_html}</tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <h2 style="text-transform:uppercase;letter-spacing:0.04em;font-size:13px;"><span>Paper-Trade Profit &amp; Loss</span></h2>
      <div class="tab-bar">
        <button class="tab-btn active" onclick="filterPnl('pending', this)">Active / Pending</button>
        <button class="tab-btn" onclick="filterPnl('latest_settled', this)">Latest Settled</button>
        <button class="tab-btn" onclick="filterPnl('all', this)">All History</button>
      </div>
      <p class="muted" style="margin:2px 0 8px;font-size:12px;">1 SB contract (112,000 lbs) · $18.70 open/close fee ($0 hold, $37.40 flip) · Click any row for rationale</p>
      <div class="table-scroll">
        <table>
          <thead><tr><th>Date</th><th>Model</th><th>Status</th><th>Signal</th><th>Est. P&amp;L</th><th>Actual P&amp;L</th><th>Details</th></tr></thead>
          <tbody id="pnl-tbody"></tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <h2><span>Key Drivers Today</span><span class="muted mono" style="font-size:11px;">Top 3 · See <a href="research.html" style="color:var(--blue);text-decoration:none;">Research Lab</a> for full rain &amp; history</span></h2>
      <p style="margin:0 0 8px;color:#cbd5e1;font-size:12.5px;">{_esc(parity_note)} RBOB 5d: <strong>{rb_5d*100:+.1f}%</strong> · Brent 5d: <strong>{bz_5d*100:+.1f}%</strong> · Rain anom (30d): IN {in_anom:+.0f}mm / TH {th_anom:+.0f}mm / BR {br_anom:+.0f}mm.</p>
      <div class="table-scroll">
        <table><thead><tr><th>Factor</th><th>Live Reading</th><th>Lean</th><th>Why It Matters</th></tr></thead><tbody>{top3_rows}</tbody></table>
      </div>
    </div>
    """

    cockpit_js = f"""
    const baseLayout = {{
      paper_bgcolor: '#121821', plot_bgcolor: '#121821',
      font: {{ family: 'Inter, sans-serif', color: '#cbd5e1', size: 11 }},
      margin: {{ l: 50, r: 18, t: 26, b: 34 }},
      xaxis: {{ gridcolor: '#1f2937', linecolor: '#222d3c' }},
      yaxis: {{ gridcolor: '#1f2937', linecolor: '#222d3c' }},
      legend: {{ orientation: 'h', y: 1.15, x: 0 }}, hovermode: 'x unified',
    }};
    const cfg = {{ responsive: true, displayModeBar: false }};
    const sbDates = {json.dumps(sb_dates)}, sbCloses = {json.dumps(sb_closes)};
    const lastD = sbDates[sbDates.length - 1], lastP = sbCloses[sbCloses.length - 1];
    Plotly.newPlot('chart-sb', [
      {{ x: sbDates, y: sbCloses, type: 'scatter', mode: 'lines', name: 'SB=F Close', line: {{ color: '#38bdf8', width: 2 }} }},
      {{ x: [lastD, {json.dumps(fcst_5d_date)}, {json.dumps(fcst_20d_date)}], y: [lastP, {p50_5d}, {p50_20d}], type: 'scatter', mode: 'lines+markers', name: 'P50 Path', line: {{ color: '#22c55e', width: 2, dash: 'dash' }} }},
      {{ x: [{json.dumps(fcst_5d_date)}, {json.dumps(fcst_5d_date)}], y: [{p10_5d}, {p90_5d}], type: 'scatter', mode: 'lines+markers', name: '5d Band', line: {{ color: '#f59e0b', width: 3 }} }},
      {{ x: [{json.dumps(fcst_20d_date)}, {json.dumps(fcst_20d_date)}], y: [{p10_20d}, {p90_20d}], type: 'scatter', mode: 'lines+markers', name: '20d Band', line: {{ color: '#a78bfa', width: 3 }} }},
    ], {{ ...baseLayout, height: 265, yaxis: {{ ...baseLayout.yaxis, title: '¢/lb', tickformat: '.2f' }} }}, cfg);

    Plotly.newPlot('chart-curve', [{{
      x: {json.dumps(curve_labels)}, y: {json.dumps(curve_vals)},
      type: 'scatter', mode: 'lines+markers+text', text: {json.dumps([f"{v:.2f}¢" for v in curve_vals])},
      textposition: 'top center', textfont: {{ size: 10, color: '#cbd5e1' }},
      name: 'Settle (¢/lb)', line: {{ color: '#f59e0b', width: 2.3 }}, marker: {{ size: 7 }}
    }}], {{ ...baseLayout, height: 265, margin: {{ l: 48, r: 22, t: 30, b: 34 }}, yaxis: {{ ...baseLayout.yaxis, title: '¢/lb', tickformat: '.2f' }} }}, cfg);

    const PNL_RECORDS = {json.dumps(pnl_records)};
    function toggleRat(i) {{ const el = document.getElementById('rat-'+i); if (el) el.style.display = el.style.display === 'table-row' ? 'none' : 'table-row'; }}
    function filterPnl(tab, btn) {{
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      if (btn) btn.classList.add('active');
      const rows = PNL_RECORDS.filter(r => tab === 'pending' ? r.bucket === 'pending' : (tab === 'latest_settled' ? r.bucket === 'latest_settled' : true));
      const tb = document.getElementById('pnl-tbody');
      if (!rows.length) {{ tb.innerHTML = '<tr><td colspan="7" class="muted" style="text-align:center;padding:16px;">No matching trades in this view.</td></tr>'; return; }}
      tb.innerHTML = rows.map((r, i) => `
        <tr class="clickable-row" onclick="toggleRat(${{i}})">
          <td class="mono">${{r.date}}</td>
          <td><span style="color:${{r.color}};font-weight:600;">${{r.label}}</span></td>
          <td>${{r.status}}</td><td class="mono">${{r.signal}}</td>
          <td class="mono">${{r.est_pnl}}</td><td class="mono">${{r.actual_pnl}}</td>
          <td><button class="expand-btn" onclick="event.stopPropagation();toggleRat(${{i}})">View rationale &#9662;</button></td>
        </tr>
        <tr id="rat-${{i}}" class="rationale-row" style="display:none;"><td colspan="7"><em>Why:</em> ${{r.rationale}}</td></tr>
      `).join('');
    }}
    filterPnl('pending', document.querySelector('.tab-btn.active'));
    """
    (DOCS_DIR / "index.html").write_text(
        _page_shell("SB=F Live Cockpit", "cockpit", meta_right, cockpit_body, plotly_js, cockpit_js),
        encoding="utf-8",
    )

    # =========================================================================
    # PAGE 2: RESEARCH LAB (docs/research.html)
    # =========================================================================
    eq_dates, eq_a, eq_ens, eq_bh = [], [], [], []
    if not wf.empty:
        wf = wf.sort_values("date").reset_index(drop=True)
        eq_dates = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in wf["date"]]
        eq_a = [round(float(x), 2) for x in (INITIAL_EQUITY + wf["Model_A_pnl"].cumsum())]
        eq_ens = [round(float(x), 2) for x in (INITIAL_EQUITY + wf["ENS_ABC_pnl"].cumsum())]
        eq_bh = [round(float(x), 2) for x in (INITIAL_EQUITY + wf["baseline_bh_pnl"].cumsum())]

    bt_rows = ""
    for mkey, lbl, badge, col in [
        ("Model_A", "Model_A (+IN/TH Seasonal, 20d)", "<span class='badge badge-blue'>LIVE</span>", "Model_A_pnl"),
        ("ENS_ABC", "ENS_ABC (BR+IN+TH+COT, 20d)", "<span class='badge badge-amber'>PREMIUM</span>", "ENS_ABC_pnl"),
        ("Buy_and_Hold", "Buy & Hold SB", "<span class='badge badge-muted'>BENCHMARK</span>", "baseline_bh_pnl"),
    ]:
        tr = ablation.get("baselines", {}).get(mkey, {}) if mkey == "Buy_and_Hold" else ablation.get("models", {}).get(mkey, {}).get("trading", {})
        ex_best, calmar = _best_month_stats(wf, col)
        bt_rows += (
            f"<tr><td>{_esc(lbl)} {badge}</td>"
            f"<td class='num'>{_fmt_money(_safe_float(tr.get('net_pnl')))}</td>"
            f"<td class='num'>{_fmt_money(ex_best)}</td>"
            f"<td class='num'>{_safe_float(tr.get('sharpe')):+.2f}</td>"
            f"<td class='num'>{calmar:+.2f}</td>"
            f"<td class='num'>{_fmt_money(_safe_float(tr.get('max_drawdown')))}</td>"
            f"<td class='num'>{_safe_float(tr.get('round_turns')):.0f}</td>"
            f"<td class='num'>-${_safe_float(tr.get('friction_usd')):,.0f}</td></tr>"
        )

    # 3-Origin rainfall data
    def _load_rain(reg: str) -> dict:
        od, ov, fd, fv = [], [], [], []
        lo = pd.Timestamp("1900-01-01")
        if WEATHER_HIST_PARQUET.exists():
            wh = pd.read_parquet(WEATHER_HIST_PARQUET)
            wg = wh.loc[wh["region"] == reg].copy()
            wg["date"] = pd.to_datetime(wg["date"]).dt.normalize()
            wg = wg.groupby("date", as_index=False)["precipitation_sum"].mean().dropna().sort_values("date").tail(45)
            if not wg.empty:
                lo = wg["date"].max()
                od, ov = [d.strftime("%Y-%m-%d") for d in wg["date"]], [round(float(x), 1) for x in wg["precipitation_sum"]]
        if WEATHER_FCST_PARQUET.exists():
            wfc = pd.read_parquet(WEATHER_FCST_PARQUET)
            wfg = wfc.loc[wfc["region"] == reg].copy()
            wfg["date"] = pd.to_datetime(wfg["date"]).dt.normalize()
            wfg = wfg.loc[wfg["date"] > lo].groupby("date", as_index=False)["precipitation_sum"].mean().dropna().sort_values("date").head(14)
            if not wfg.empty:
                fd, fv = [d.strftime("%Y-%m-%d") for d in wfg["date"]], [round(float(x), 1) for x in wfg["precipitation_sum"]]
        return {"od": od, "ov": ov, "fd": fd, "fv": fv}

    wx_br, wx_in, wx_th = _load_rain("brazil_cs"), _load_rain("india"), _load_rain("thailand")

    # Auto-load reports/experiments/*.json feed
    exp_cards_html = ""
    if EXP_DIR.exists():
        for jp in sorted(EXP_DIR.glob("*.json"), reverse=True):
            try:
                ed = json.loads(jp.read_text())
            except Exception:
                continue
            st = str(ed.get("status", "LOGGED")).upper()
            bcls = "badge-green" if st == "PROMOTED" else ("badge-red" if st == "REJECTED" else "badge-amber")
            summ = ed.get("summary") or ed.get("hypothesis", "")
            rows_html = ""
            for rr in ed.get("results", []):
                vname = rr.get("variant") or rr.get("strategy", "—")
                net = rr.get("net_pnl")
                exb = rr.get("net_excl_best_month")
                sh = rr.get("sharpe")
                cal = rr.get("calmar")
                pg = rr.get("promotion_gate", "")
                if net is None and "h20" in rr:
                    net, sh = rr["h20"].get("net_pnl"), rr["h20"].get("sharpe")
                rows_html += (
                    f"<tr><td>{_esc(vname)}</td>"
                    f"<td class='num'>{_fmt_money(_safe_float(net)) if net is not None else '—'}</td>"
                    f"<td class='num'>{_fmt_money(_safe_float(exb)) if exb is not None else '—'}</td>"
                    f"<td class='num'>{f'{_safe_float(sh):+.2f}' if sh is not None else '—'}</td>"
                    f"<td class='num'>{f'{_safe_float(cal):+.2f}' if cal is not None else '—'}</td>"
                    f"<td>{_esc(pg or '—')}</td></tr>"
                )
            exp_cards_html += (
                f"<details style='border-top:1px solid var(--border);padding:8px 0;'>"
                f"<summary><span class='badge {bcls}'>{_esc(st)}</span> &nbsp;<strong>{_esc(ed.get('title', jp.stem))}</strong> <span class='muted mono' style='font-size:11px;'>({jp.name} · {_esc(ed.get('date', ''))})</span></summary>"
                f"<p class='muted' style='margin:6px 0 8px;font-size:12.5px;'>{_esc(summ)}</p>"
                f"<div class='table-scroll'><table><thead><tr><th>Variant</th><th class='num'>Net P&amp;L</th><th class='num'>Excl. Best Mo</th><th class='num'>Sharpe</th><th class='num'>Calmar</th><th>Gate</th></tr></thead><tbody>{rows_html}</tbody></table></div>"
                f"</details>"
            )

    research_body = f"""
    <div class="gate-banner">
      <strong>Hard Promotion Gate (Live Models Frozen):</strong> All experiments stay isolated in <code>reports/experiments/*.json</code>. A candidate can ONLY replace live <code>Model_A</code> after beating it on <strong>Net P&amp;L + Sharpe + Net Excl. Single Best Month</strong> (or Calmar efficiency hurdle) — and only after collecting <strong>30–60+ true OOS live days</strong> (currently <code>{n_settled}/30</code>).
    </div>

    <div class="card">
      <h2><span>$100K Embargoed Walk-Forward Backtest (2019–2026)</span><span class="muted mono" style="font-size:11px;">Dynamic $18.70 open/close friction</span></h2>
      <div id="chart-eq" style="width:100%;height:280px;"></div>
      <div class="table-scroll" style="margin-top:10px;">
        <table>
          <thead><tr><th>Model</th><th class="num">Net P&amp;L</th><th class="num">Excl. Best Mo</th><th class="num">Sharpe</th><th class="num">Calmar</th><th class="num">Max DD</th><th class="num">RT</th><th class="num">Friction</th></tr></thead>
          <tbody>{bt_rows}</tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <h2><span>Global Cane-Belt Rainfall (Observed 45d + Forecast 14d, mm/day)</span><span class="muted mono" style="font-size:11px;">Month-Specific Season Stress</span></h2>
      <div class="three-col">
        <div><div style="font-size:12px;margin-bottom:4px;"><strong>Brazil Center-South</strong> <span class="muted">(Apr–Nov Harvest / Dec–Mar Grow)</span></div><div id="wx-br" style="height:220px;"></div></div>
        <div><div style="font-size:12px;margin-bottom:4px;"><strong>India (MH + UP)</strong> <span class="muted">(Jun–Sep Monsoon / Nov–Apr Harvest)</span></div><div id="wx-in" style="height:220px;"></div></div>
        <div><div style="font-size:12px;margin-bottom:4px;"><strong>Thailand (Nakhon Sawan)</strong> <span class="muted">(May–Oct Grow / Nov–Apr Harvest)</span></div><div id="wx-th" style="height:220px;"></div></div>
      </div>
    </div>

    <div class="card">
      <h2><span>Rejected &amp; Pending-Gate Ideas</span><span class="muted mono" style="font-size:11px;">Disciplined Research Log</span></h2>
      <div class="table-scroll">
        <table>
          <thead><tr><th>Idea / Feature</th><th>Status</th><th>Key Finding (OOS)</th></tr></thead>
          <tbody>
            <tr><td>1-Day GBDT (46–68 feats)</td><td><span class="badge badge-red">RETIRED</span></td><td class="muted">476 round-turns burned -$17,802 in fees (-$16,940 net, Sharpe -0.47).</td></tr>
            <tr><td>Raw Year-Round Weather</td><td><span class="badge badge-red">REJECTED</span></td><td class="muted">Blurred opposite harvest vs. growing seasons (-$2,020 vs +$8,403 base).</td></tr>
            <tr><td>USD/INR &amp; USD/THB FX</td><td><span class="badge badge-red">REJECTED</span></td><td class="muted">Hurt across all hold windows (10d/15d/20d); redundant with USD/BRL.</td></tr>
            <tr><td>NOAA ONI (El Niño / La Niña)</td><td><span class="badge badge-red">REJECTED</span></td><td class="muted">Cut Max DD (-$9.9K) but reduced Net P&amp;L (+$7,898) &amp; Sharpe (+0.23).</td></tr>
            <tr><td>CEPEA Ethanol Replacing RBOB</td><td><span class="badge badge-amber">MONITOR</span></td><td class="muted">Huge 20d IC (-0.0730) &amp; lifted model IC to +0.0134; kept as live parity floor.</td></tr>
            <tr><td><strong>+ BR ET0 Heat Stress</strong></td><td><span class="badge badge-green">PROMOTED (ENS_ABC)</span></td><td class="muted">Promoted into ENS_ABC v2.5 (+$14.2K → +$15.8K at 1 ct, Sh +0.39 → +0.44). Model_A remains frozen.</td></tr>
            <tr><td><strong>+ TH Soil Moisture Deficit</strong></td><td><span class="badge badge-red">REJECTED (ENS_ABC)</span></td><td class="muted">Verified 2,519/2,519 non-null (156 active May–Oct drought days), but added $0.00 P&amp;L and hurt IC5/IC20 (-0.0029 → -0.0058) inside ENS_ABC v2.6.</td></tr>
          </tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <h2><span>Experiments Feed (<code>reports/experiments/*.json</code>)</span><span class="muted mono" style="font-size:11px;">Auto-loaded on build</span></h2>
      {exp_cards_html or '<p class="muted">No experiment JSONs found.</p>'}
    </div>
    """

    research_js = f"""
    const baseLayout = {{
      paper_bgcolor: '#121821', plot_bgcolor: '#121821',
      font: {{ family: 'Inter, sans-serif', color: '#cbd5e1', size: 11 }},
      margin: {{ l: 52, r: 18, t: 24, b: 34 }},
      xaxis: {{ gridcolor: '#1f2937', linecolor: '#222d3c' }},
      yaxis: {{ gridcolor: '#1f2937', linecolor: '#222d3c' }},
      legend: {{ orientation: 'h', y: 1.14, x: 0 }}, hovermode: 'x unified',
    }};
    const cfg = {{ responsive: true, displayModeBar: false }};
    Plotly.newPlot('chart-eq', [
      {{ x: {json.dumps(eq_dates)}, y: {json.dumps(eq_a)}, type: 'scatter', mode: 'lines', name: 'Model_A (Live)', line: {{ color: '#38bdf8', width: 2.2 }} }},
      {{ x: {json.dumps(eq_dates)}, y: {json.dumps(eq_ens)}, type: 'scatter', mode: 'lines', name: 'ENS_ABC (Premium)', line: {{ color: '#f59e0b', width: 2.2 }} }},
      {{ x: {json.dumps(eq_dates)}, y: {json.dumps(eq_bh)}, type: 'scatter', mode: 'lines', name: 'Buy & Hold SB', line: {{ color: '#8b9bb0', width: 1.5, dash: 'dash' }} }},
    ], {{ ...baseLayout, height: 280, yaxis: {{ ...baseLayout.yaxis, title: 'Equity ($)', tickprefix: '$', tickformat: ',.0f' }} }}, cfg);

    function plotRain(id, d) {{
      Plotly.newPlot(id, [
        {{ x: d.od, y: d.ov, type: 'bar', name: 'Observed', marker: {{ color: '#38bdf8' }} }},
        {{ x: d.fd, y: d.fv, type: 'bar', name: 'Forecast', marker: {{ color: '#a78bfa' }} }},
      ], {{ ...baseLayout, height: 220, barmode: 'overlay', margin: {{ l: 38, r: 10, t: 24, b: 30 }}, yaxis: {{ ...baseLayout.yaxis, title: 'mm', rangemode: 'tozero' }}, legend: {{ orientation: 'h', y: 1.16, x: 0, font: {{ size: 10 }} }} }}, cfg);
    }}
    plotRain('wx-br', {json.dumps(wx_br)});
    plotRain('wx-in', {json.dumps(wx_in)});
    plotRain('wx-th', {json.dumps(wx_th)});
    """
    (DOCS_DIR / "research.html").write_text(
        _page_shell("SB=F Research Lab", "research", meta_right, research_body, plotly_js, research_js),
        encoding="utf-8",
    )

    # =========================================================================
    # PAGE 3: MODEL GUIDE & CHANGELOG (docs/models.html)
    # =========================================================================
    coefs_raw = ablation.get("learned_coefs_bps", {}).get(LIVE_CHAMPION, {}).get("20d", {})
    sorted_coefs = sorted(coefs_raw.items(), key=lambda kv: kv[1])
    coef_labels = [FEATURE_LABELS.get(k, k) for k, _ in sorted_coefs]
    coef_vals = [round(float(v), 1) for _, v in sorted_coefs]
    coef_colors = ["#22c55e" if v >= 0 else "#ef4444" for v in coef_vals]

    models_body = """
    <div class="two-even">
      <div class="card">
        <h2><span>Model_A — Live Champion (9 Features)</span><span class="badge badge-blue">FROZEN LIVE</span></h2>
        <p class="muted" style="font-size:13px;">Plain-English intuition: Captures swing momentum, energy/ethanol parity (<code>RBOB</code>, <code>Brent</code>), Brazil export FX (<code>USD/BRL</code>), and month-specific crop stress in India and Thailand. Strongly regularized Ridge prevents chasing noisy regimes.</p>
        <p style="font-size:12px;"><code>sb_ret_5d</code> · <code>sb_ret_20d</code> · <code>rb_ret_5d</code> · <code>rb_ret_20d</code> · <code>bz_ret_5d</code> · <code>usdbrl_ret_5d</code> · <code>sb_rb_ratio_zscore_60d</code> · <code>wx_in_stress</code> · <code>wx_th_grow_dry</code></p>
      </div>
      <div class="card">
        <h2><span>ENS_ABC — Premium Shadow (13 Feats · 1–4 ct Vol-Cap)</span><span class="badge badge-amber">v2.6 · SIZED</span></h2>
        <p class="muted" style="font-size:13px;">Plain-English intuition: Everything in <code>Model_A</code> plus Brazil CS seasonal stress, growing-season <strong>ET0 heat/evaporation stress</strong>, Friday-lagged CFTC COT, and <strong>Conviction + Vol-Cap sizing (1–4 ct, 10% ann vol target)</strong>. Backtest <strong>+$34,467</strong>, Sharpe <strong>+0.63</strong>, Calmar <strong>+0.36</strong>, Max DD <strong>-$12,474</strong>.</p>
        <p style="font-size:12px;">Adds: <code>wx_br_stress</code> · <code>wx_br_et0_stress</code> · <code>cot_mm_net_pct_oi</code> · <code>cot_mm_pct_oi_pctile_52w</code> · <code>conv_vol_cap(1–4)</code></p>
      </div>
    </div>

    <div class="card">
      <h2><span>Exact Signal Math, Anti-Leakage Rules &amp; Fee Model</span></h2>
      <div class="two-even" style="font-size:12.5px;color:#cbd5e1;">
        <div>
          <ul style="margin:4px 0 0 18px;">
            <li><strong>Targets:</strong> Forward <code>5d</code> &amp; <code>20d</code> simple returns (never raw price levels).</li>
            <li><strong>Regularization:</strong> <code>Ridge(alpha=500)</code> with median imputation + standard scaling.</li>
            <li><strong>Signal Blend:</strong> <code>blend_z = 0.4 × z(pred_5d) + 0.6 × z(pred_20d)</code> (causal expanding z-scores).</li>
            <li><strong>Decision Rule:</strong> <code>LONG</code> if <code>z &gt; +0.25</code>, <code>SHORT</code> if <code>z &lt; -0.25</code>, else <code>FLAT</code>. <strong>20d hold</strong> cadence.</li>
          </ul>
        </div>
        <div>
          <ul style="margin:4px 0 0 18px;">
            <li><strong>Cutoff:</strong> ICE settles <strong>1:00 PM ET</strong>. Every live row checks <code>before_cutoff == True</code>.</li>
            <li><strong>Lags:</strong> Weather strictly <code>&lt;= t - 1d</code>; CFTC COT strictly Saturday post-Friday 3:30 PM ET release.</li>
            <li><strong>Embargoed CV:</strong> Train end excludes last <code>5d</code> / <code>20d</code> before each OOS fold.</li>
            <li><strong>Dynamic Fees:</strong> <code>$18.70</code> half-turn on open/close · <code>$0.00</code> hold · <code>$37.40</code> flip.</li>
          </ul>
        </div>
      </div>
    </div>

    <div class="card">
      <h2><span>Learned Feature Weights (Model_A, 20d Horizon, bps per +1σ)</span><span class="muted mono" style="font-size:11px;">Green = bullish SB · Red = bearish SB</span></h2>
      <div id="chart-weights" style="width:100%;height:280px;"></div>
    </div>

    <div class="card">
      <h2><span>Evolution &amp; Changelog</span></h2>
      <div class="table-scroll">
        <table>
          <thead><tr><th>Date</th><th>Version</th><th>Change</th><th>OOS Impact</th></tr></thead>
          <tbody>
            <tr><td class="mono">2026-12-23</td><td><span class="badge badge-muted">v1.0</span></td><td>Initial 1-day GBDT pipeline (`Model_A/B/C/ENS_ABC`)</td><td class="muted">-$16,940 net (476 RT bled -$17.8K fees) → retired</td></tr>
            <tr><td class="mono">2026-12-23</td><td><span class="badge badge-blue">v2.0</span></td><td>Retired 1d GBDT; switched to embargoed 5d+20d Ridge (`Base_7`)</td><td class="muted">+$8,403 net, Sharpe +0.23 (61 RT)</td></tr>
            <tr><td class="mono">2026-12-23</td><td><span class="badge badge-green">v2.1</span></td><td>Promoted month-specific IN/TH seasonal weather stress (`Model_A`, 20d hold)</td><td class="muted">+$10,283 net, Sharpe +0.31, DD -$12,970, 5/8 yrs &gt; B&amp;H</td></tr>
            <tr><td class="mono">2026-12-23</td><td><span class="badge badge-amber">v2.2</span></td><td>Ingested 10y CEPEA hydrous ethanol parity; tested FX/ENSO/parity</td><td class="muted">Kept live champion frozen; CEPEA added as monitor</td></tr>
            <tr><td class="mono">2026-12-25</td><td><span class="badge badge-blue">v2.3</span></td><td>Fixed live ledger fee math ($18.70 half-turn open/close, $0 hold)</td><td class="muted">Day 1 ENS_ABC corrected -$250.20 → -$231.50</td></tr>
            <tr><td class="mono">2026-12-25</td><td><span class="badge badge-green">v2.4</span></td><td>3-page split (Cockpit / Research Lab / Models), Forward Curve, Soil/ET0 test</td><td class="muted">BR ET0 passed gate; live Model_A kept frozen</td></tr>
            <tr><td class="mono">2026-12-25</td><td><span class="badge badge-amber">v2.5</span></td><td>Promoted <code>wx_br_et0_stress</code> into <code>ENS_ABC</code> (13 feats); <code>Model_A</code> untouched</td><td class="muted">ENS_ABC +$14,204 → <strong>+$15,839</strong>, Sh +0.39 → <strong>+0.44</strong>, DD -$10,711</td></tr>
            <tr><td class="mono">2026-12-29</td><td><span class="badge badge-green">v2.6</span></td><td>Enabled <strong>Conviction + Vol-Cap (1–4 ct)</strong> sizing on <code>ENS_ABC</code> only; <code>Model_A</code> stays Fixed 1 ct</td><td class="muted">ENS_ABC +$15,839 → <strong>+$34,467</strong>, Sh +0.44 → <strong>+0.63</strong>, Cal <strong>+0.36</strong>, worst day unchanged (-$2,195)</td></tr>
          </tbody>
        </table>
      </div>
    </div>
    """

    models_js = f"""
    Plotly.newPlot('chart-weights', [{{
      type: 'bar', orientation: 'h',
      y: {json.dumps(coef_labels)}, x: {json.dumps(coef_vals)},
      marker: {{ color: {json.dumps(coef_colors)} }},
      hovertemplate: '%{{y}}: %{{x:+.1f}} bps per +1σ<extra></extra>'
    }}], {{
      paper_bgcolor: '#121821', plot_bgcolor: '#121821',
      font: {{ family: 'Inter, sans-serif', color: '#cbd5e1', size: 11 }},
      height: 280, margin: {{ l: 235, r: 28, t: 16, b: 38 }},
      xaxis: {{ gridcolor: '#1f2937', linecolor: '#222d3c', title: 'Expected 20d Return Impact (bps per +1σ)', zeroline: true, zerolinecolor: '#64748b' }},
      yaxis: {{ gridcolor: '#1f2937', linecolor: '#222d3c' }},
    }}, {{ responsive: true, displayModeBar: false }});
    """
    (DOCS_DIR / "models.html").write_text(
        _page_shell("SB=F Model Guide & Changelog", "models", meta_right, models_body, plotly_js, models_js),
        encoding="utf-8",
    )

    print(
        f"[dashboard] Built 3-page desk -> "
        f"index.html ({(DOCS_DIR / 'index.html').stat().st_size:,} B), "
        f"research.html ({(DOCS_DIR / 'research.html').stat().st_size:,} B), "
        f"models.html ({(DOCS_DIR / 'models.html').stat().st_size:,} B)"
    )


def main() -> None:
    build_dashboard()


if __name__ == "__main__":
    main()
