"""Build clean, focused institutional desk dashboard -> docs/index.html.

Focuses strictly on:
  - MIX Ridge (5d + 20d blend, 10d hold, ±0.25 z deadzone)
  - Buy & Hold SB benchmark
Removes clutter from retired 1-day GBDTs and competing strategy curves.
Embeds Plotly inline so charts render identically in GitHub Pages, Safari, Chrome, and offline previews.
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
    DASHBOARD_HTML,
    DOCS_DIR,
    FEATURES_PARQUET,
    INITIAL_EQUITY,
    LIVE_CHAMPION,
    NEWS_PARQUET,
    PAPER_LEDGER_CSV,
    RISK_BRIEF_JSON,
    SHADOW_RACE_JSON,
    SIGNALS_LOG_CSV,
    WEATHER_FCST_PARQUET,
    WEATHER_HIST_PARQUET,
)

# Plain-English labels for learned Ridge coefficients
FEATURE_LABELS = {
    "sb_ret_5d": "SB 5d Return (short momentum)",
    "sb_ret_20d": "SB 20d Return (mean reversion)",
    "rb_ret_5d": "RBOB Gasoline 5d Return",
    "rb_ret_20d": "RBOB Gasoline 20d Return",
    "bz_ret_5d": "Brent Crude 5d Return",
    "usdbrl_ret_5d": "USD/BRL 5d Return (FX export)",
    "sb_rb_ratio_zscore_60d": "SB/RBOB Parity Z-Score (60d)",
    "wx_brazil_cs_precip_30d_anom": "Brazil CS 30d Rain Anomaly",
    "wx_india_precip_30d_anom": "India 30d Rain Anomaly",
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

    # Latest live signal (focus strictly on LIVE_CHAMPION = Model_A = MIX Ridge 5d+20d)
    sig_champ = {}
    if not sigs.empty:
        latest_sig_date = sigs["signal_date"].max()
        c1 = sigs.loc[(sigs["signal_date"] == latest_sig_date) & (sigs["model"] == LIVE_CHAMPION)]
        if not c1.empty:
            sig_champ = c1.iloc[-1].to_dict()

    # Chart 1: SB 90d close + clean 5d / 20d P50 forecast + P10-P90 range
    sb_dates = [d.strftime("%Y-%m-%d") for d in recent90["date"]]
    sb_closes = [round(float(x), 2) for x in recent90["sb_close"]]
    last_dt = pd.Timestamp(recent90["date"].iloc[-1])
    fcst_5d_date = (last_dt + pd.tseries.offsets.BDay(5)).strftime("%Y-%m-%d")
    fcst_20d_date = (last_dt + pd.tseries.offsets.BDay(20)).strftime("%Y-%m-%d")
    sb_ref = _safe_float(sig_champ.get("sb_ref_close", sb_closes[-1]))
    p50_5d = round(sb_ref * (1.0 + _safe_float(sig_champ.get("pred_p50_bps", 0.0)) / 10_000.0), 2)
    p10_5d = round(sb_ref * (1.0 + _safe_float(sig_champ.get("pred_p10_bps", 0.0)) / 10_000.0), 2)
    p90_5d = round(sb_ref * (1.0 + _safe_float(sig_champ.get("pred_p90_bps", 0.0)) / 10_000.0), 2)
    p50_20d = round(sb_ref * (1.0 + _safe_float(sig_champ.get("pred_p50_20d_bps", 0.0)) / 10_000.0), 2)
    p10_20d = round(sb_ref * (1.0 + _safe_float(sig_champ.get("pred_p10_20d_bps", 0.0)) / 10_000.0), 2)
    p90_20d = round(sb_ref * (1.0 + _safe_float(sig_champ.get("pred_p90_20d_bps", 0.0)) / 10_000.0), 2)

    # Chart 2: All 3 Origin Rainfalls (Brazil CS, India, Thailand — Observed 45d + Forecast 14d, zero NaN bars)
    def _load_region_rain(region_key: str) -> dict:
        o_d, o_v, f_d, f_v = [], [], [], []
        last_o = pd.Timestamp("1900-01-01")
        if WEATHER_HIST_PARQUET.exists():
            wh = pd.read_parquet(WEATHER_HIST_PARQUET)
            wh = wh.loc[wh["region"] == region_key].copy()
            wh["date"] = pd.to_datetime(wh["date"]).dt.normalize()
            wg = wh.groupby("date", as_index=False)["precipitation_sum"].mean().dropna(subset=["precipitation_sum"]).sort_values("date").tail(45)
            if not wg.empty:
                last_o = wg["date"].max()
                o_d = [d.strftime("%Y-%m-%d") for d in wg["date"]]
                o_v = [round(float(x), 1) for x in wg["precipitation_sum"]]
        if WEATHER_FCST_PARQUET.exists():
            wfc = pd.read_parquet(WEATHER_FCST_PARQUET)
            wfc = wfc.loc[wfc["region"] == region_key].copy()
            wfc["date"] = pd.to_datetime(wfc["date"]).dt.normalize()
            wfg = wfc.loc[wfc["date"] > last_o].groupby("date", as_index=False)["precipitation_sum"].mean().dropna(subset=["precipitation_sum"]).sort_values("date").head(14)
            if not wfg.empty:
                f_d = [d.strftime("%Y-%m-%d") for d in wfg["date"]]
                f_v = [round(float(x), 1) for x in wfg["precipitation_sum"]]
        return {"obs_d": o_d, "obs_v": o_v, "fc_d": f_d, "fc_v": f_v}

    wx_br = _load_region_rain("brazil_cs")
    wx_in = _load_region_rain("india")
    wx_th = _load_region_rain("thailand")

    cur_mo = int(pd.Timestamp(latest["date"]).month)
    br_phase = "Harvest (Apr–Nov): Wet = Delay" if cur_mo in range(4, 12) else "Growing (Dec–Mar): Dry = Stress"
    in_phase = "Monsoon (Jun–Sep): Dry = Ban Risk" if cur_mo in (6, 7, 8, 9) else ("Harvest (Nov–Apr): Wet = Delay" if cur_mo in (11, 12, 1, 2, 3, 4) else "Transition Month")
    th_phase = "Growing (May–Oct): Dry = Stress" if cur_mo in (5, 6, 7, 8, 9, 10) else "Harvest (Nov–Apr): Wet = Delay"

    # Load seasonal weather ablation results
    wx_abl = _load_json(ABLATION_JSON.parent / "seasonal_weather_ablation.json")
    wx_abl_rows = ""
    for wr in wx_abl.get("results", []):
        ic5_s = f"{wr['ic_5d']:+.4f}" if wr.get("ic_5d") is not None else "—"
        ic20_s = f"{wr['ic_20d']:+.4f}" if wr.get("ic_20d") is not None else "—"
        hl = " style='background:rgba(34,197,94,0.08);font-weight:600;'" if wr.get("variant") == "+ India Seasonal" else ""
        wx_abl_rows += (
            f"<tr{hl}><td>{_esc(wr.get('variant'))}</td>"
            f"<td class='num'>{ic5_s}</td><td class='num'>{ic20_s}</td>"
            f"<td class='num'>{_safe_float(wr.get('round_turns')):.0f}</td>"
            f"<td class='num'>{_fmt_money(_safe_float(wr.get('net_pnl')))}</td>"
            f"<td class='num'>{_safe_float(wr.get('sharpe')):+.2f}</td>"
            f"<td class='num'>{_fmt_money(_safe_float(wr.get('max_dd')))}</td></tr>"
        )

    # Chart 3: SB/RBOB parity proxy & SB*USDBRL (90d)
    parity_dates = [d.strftime("%Y-%m-%d") for d in recent90["date"]]
    sb_rb_series = [round(_safe_float(x), 4) for x in recent90["sb_rb_ratio"]]
    sb_brl_series = [round(_safe_float(x), 2) for x in recent90["sb_brl"]]

    # Chart 4: $100K Walk-Forward — CLEAN 3 LINES: Model_A (Live), ENS_ABC (Premium), Buy & Hold SB
    eq_dates, eq_mix, eq_ens, eq_bh, eq_spread = [], [], [], [], []
    yearly_rows_html = ""
    win_years = 0
    total_years = 0
    if not wf.empty:
        wf = wf.sort_values("date").reset_index(drop=True)
        eq_dates = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in wf["date"]]
        mix_cum = INITIAL_EQUITY + wf["Model_A_pnl"].cumsum()
        ens_cum = INITIAL_EQUITY + wf["ENS_ABC_pnl"].cumsum() if "ENS_ABC_pnl" in wf.columns else mix_cum
        bh_cum = INITIAL_EQUITY + wf["baseline_bh_pnl"].cumsum()
        eq_mix = [round(float(x), 2) for x in mix_cum]
        eq_ens = [round(float(x), 2) for x in ens_cum]
        eq_bh = [round(float(x), 2) for x in bh_cum]
        eq_spread = [round(float(a - b), 2) for a, b in zip(mix_cum, bh_cum)]

        wf["year"] = pd.to_datetime(wf["date"]).dt.year
        yr_grp = wf.groupby("year", as_index=False)[["Model_A_pnl", "baseline_bh_pnl"]].sum().sort_values("year", ascending=False)
        total_years = int(len(yr_grp))
        for _, yr in yr_grp.iterrows():
            mp = float(yr["Model_A_pnl"])
            bp = float(yr["baseline_bh_pnl"])
            sp = mp - bp
            if sp > 0:
                win_years += 1
                wbadge = "<span class='sig-pill sig-long'>WIN</span>"
            else:
                wbadge = "<span class='sig-pill sig-short'>LOSE</span>"
            yearly_rows_html += (
                f"<tr><td class='mono'><strong>{int(yr['year'])}</strong></td>"
                f"<td class='num'>{_fmt_money(mp)}</td>"
                f"<td class='num'>{_fmt_money(bp)}</td>"
                f"<td class='num'>{_fmt_money(sp)}</td>"
                f"<td>{wbadge}</td></tr>"
            )

    # Chart 5: Learned Ridge weights (Model_A 20d — clean, full-width horizontal bars)
    coefs_raw = ablation.get("learned_coefs_bps", {}).get(LIVE_CHAMPION, {}).get("20d", {})
    sorted_coefs = sorted(coefs_raw.items(), key=lambda kv: kv[1])
    coef_labels = [FEATURE_LABELS.get(k, k) for k, _ in sorted_coefs]
    coef_vals = [round(float(v), 1) for _, v in sorted_coefs]
    coef_colors = ["#22c55e" if v >= 0 else "#ef4444" for v in coef_vals]

    # Head-to-head comparison rows (MIX Ridge vs Buy & Hold SB)
    mix_m = ablation.get("models", {}).get(LIVE_CHAMPION, {})
    mix_tr = mix_m.get("trading", {})
    bh_tr = ablation.get("baselines", {}).get("Buy_and_Hold", {})

    excess_pnl = _safe_float(mix_tr.get("net_pnl")) - _safe_float(bh_tr.get("net_pnl"))
    excess_ret = _safe_float(mix_tr.get("return_pct")) - _safe_float(bh_tr.get("return_pct"))
    sharpe_delta = _safe_float(mix_tr.get("sharpe")) - _safe_float(bh_tr.get("sharpe"))
    dd_delta = _safe_float(mix_tr.get("max_drawdown")) - _safe_float(bh_tr.get("max_drawdown"))
    verdict_color = "var(--green)" if excess_pnl > 0 else "var(--red)"
    verdict_text = "BEATING BUY & HOLD" if excess_pnl > 0 else "TRAILING BUY & HOLD"

    def _comp_row(label: str, tr: dict, extra: str = "", highlight: bool = False) -> str:
        st = " style='background:rgba(56,189,248,0.08);font-weight:600;'" if highlight else ""
        return (
            f"<tr{st}>"
            f"<td>{_esc(label)} {extra}</td>"
            f"<td class='num'>{_fmt_money(_safe_float(tr.get('net_pnl')))}</td>"
            f"<td class='num'>{_safe_float(tr.get('return_pct')):+.2f}%</td>"
            f"<td class='num'>{_safe_float(tr.get('sharpe')):+.2f}</td>"
            f"<td class='num'>{_fmt_money(_safe_float(tr.get('max_drawdown')))}</td>"
            f"<td class='num'>{_safe_float(tr.get('round_turns')):.0f}</td>"
            f"<td class='num'>{_fmt_money(_safe_float(tr.get('gross_pnl')))}</td>"
            f"<td class='num'>-${_safe_float(tr.get('friction_usd')):,.0f}</td>"
            f"<td class='num'>{_safe_float(tr.get('win_rate_pct')):.1f}%</td>"
            f"</tr>"
        )

    h2h_rows = (
        _comp_row("Model_A (+IN/TH Seasonal, 20d Hold)", ablation.get("models", {}).get("Model_A", {}).get("trading", {}), "<span class='badge badge-blue'>LIVE</span>", highlight=True)
        + _comp_row("ENS_ABC (BR+IN+TH + CFTC COT, 20d Hold)", ablation.get("models", {}).get("ENS_ABC", {}).get("trading", {}), "<span class='badge' style='background:rgba(167,139,250,0.22);color:var(--purple);'>PREMIUM</span>", highlight=False)
        + _comp_row("Buy & Hold SB", bh_tr, "<span class='badge badge-muted'>BENCHMARK</span>", highlight=False)
    )

    # Monthly P&L breakdown (MIX Ridge vs Buy & Hold only)
    monthly_rows_html = ""
    for rec in reversed(summary.get("monthly_pnl", [])[-24:]):
        a_pnl = _safe_float(rec.get("Model_A_pnl"))
        b_pnl = _safe_float(rec.get("baseline_bh_pnl"))
        monthly_rows_html += (
            f"<tr>"
            f"<td class='mono'>{_esc(rec.get('month'))}</td>"
            f"<td class='num'>{_fmt_money(a_pnl)}</td>"
            f"<td class='num'>{_fmt_money(b_pnl)}</td>"
            f"<td class='num'>{_fmt_money(a_pnl - b_pnl)}</td>"
            f"</tr>"
        )

    # KPI values
    sb_close = _safe_float(latest.get("sb_close"))
    sb_1d_bps = _safe_float(latest.get("sb_ret_1d")) * 10_000.0
    sb_rb_val = _safe_float(latest.get("sb_rb_ratio"))
    sb_brl_val = _safe_float(latest.get("sb_brl"))
    usdbrl_val = _safe_float(latest.get("usdbrl_close"))
    cot_pct = _safe_float(latest.get("cot_mm_net_pct_oi"), np.nan)
    cot_pctile = _safe_float(latest.get("cot_mm_pct_oi_pctile_52w"), np.nan)
    br_p30 = _safe_float(latest.get("wx_brazil_cs_precip_30d"), np.nan)
    br_p30_anom = _safe_float(latest.get("wx_brazil_cs_precip_30d_anom"), np.nan)
    in_p30_anom = _safe_float(latest.get("wx_india_precip_30d_anom"), np.nan)
    th_p30_anom = _safe_float(latest.get("wx_thailand_precip_30d_anom"), np.nan)

    champ_eq = _safe_float(shadow.get("champion", {}).get("equity", INITIAL_EQUITY))
    champ_days = int(shadow.get("champion", {}).get("settled_days", 0))
    champ_pnl = _safe_float(shadow.get("champion", {}).get("net_pnl", 0.0))

    sig_lbl = str(sig_champ.get("signal_label", "FLAT"))
    sig_cls = "sig-long" if sig_lbl == "LONG" else ("sig-short" if sig_lbl == "SHORT" else "sig-flat")
    cutoff_ok = str(sig_champ.get("before_cutoff", True)).lower() in ("true", "1")
    sig_z = _safe_float(sig_champ.get("blend_z"))
    sig_5d_bps = _safe_float(sig_champ.get("pred_p50_bps"))
    sig_20d_bps = _safe_float(sig_champ.get("pred_p50_20d_bps"))

    # KPI Modals (clean, zero stale 1d references)
    kpi_modals = {
        "sb_price": {
            "title": "ICE Sugar No. 11 (SB=F) Front-Month Close",
            "desc": "Continuous front-month raw sugar futures (112,000 lbs; $1,120 per 1.00 ¢/lb; settles 1:00 PM ET).",
            "source": "yfinance (SB=F)",
            "source_url": "https://finance.yahoo.com/quote/SB%3DF/",
            "rows": [
                {"date": pd.Timestamp(r["date"]).strftime("%Y-%m-%d"), "val": f"{r['sb_close']:.2f} ¢/lb ({r['sb_ret_1d']*100:+.2f}%)"}
                for _, r in recent7.iterrows()
            ],
        },
        "paper_acct": {
            "title": "$100,000 Live Paper Account",
            "desc": "Counts ONLY live trades where before_cutoff == True. Max 1 contract, $37.40 round-turn friction ($15 commission + 2 ticks slippage). Starts cleanly at $100,000.00 (0 settled days).",
            "source": "reports/paper_ledger.csv",
            "source_url": "https://www.ice.com/products/23/Sugar-No-11-Futures",
            "rows": [
                {"date": "Starting Equity", "val": "$100,000.00"},
                {"date": "Settled Live Days", "val": str(champ_days)},
                {"date": "Net Live P&L", "val": _fmt_money(champ_pnl)},
                {"date": "Strategy", "val": "MIX Ridge (5d+20d, +IN/TH, 20d Hold)"},
            ],
        },
        "signal_mix": {
            "title": "MIX Ridge Signal (5d + 20d Blend, 20d Hold)",
            "desc": "Combines standardized 5-day (40% weight) and 20-day (60% weight) Ridge return forecasts across 9 core price/energy/FX + IN/TH seasonal stress drivers. Holds for 20 trading days unless conviction flips outside ±0.25 z-score.",
            "source": "models/Model_A_5d.joblib & _20d.joblib",
            "source_url": "https://scikit-learn.org/stable/modules/linear_model.html#ridge-regression",
            "rows": [
                {"date": "Signal / Target Date", "val": f"{sig_champ.get('signal_date', '—')} → {sig_champ.get('target_date', '—')}"},
                {"date": "Position / Blend z", "val": f"{sig_lbl} (z = {sig_z:+.2f})"},
                {"date": "5d Expected Return", "val": f"{sig_5d_bps:+.0f} bps (→ {p50_5d:.2f} ¢/lb)"},
                {"date": "20d Expected Return", "val": f"{sig_20d_bps:+.0f} bps (→ {p50_20d:.2f} ¢/lb)"},
            ],
        },
        "ethanol_parity": {
            "title": "SB / RBOB Ethanol-Parity Proxy",
            "desc": "Ratio of Sugar No. 11 (¢/lb) to RBOB Gasoline (¢/gal). Higher RBOB raises Brazil hydrous ethanol profitability, pulling cane from sugar toward ethanol (bullish SB).",
            "source": "yfinance (SB=F / RB=F)",
            "source_url": "https://finance.yahoo.com/quote/RB%3DF/",
            "rows": [
                {"date": pd.Timestamp(r["date"]).strftime("%Y-%m-%d"), "val": f"{_safe_float(r['sb_rb_ratio']):.4f} | RB ${_safe_float(r['rb_close']):.3f}"}
                for _, r in recent7.iterrows()
            ],
        },
        "usdbrl": {
            "title": "USD/BRL & Brazilian Mill Revenue (SB × BRL)",
            "desc": "A weaker Brazilian Real (higher USD/BRL) boosts local-currency revenue for Brazil Center-South mills, encouraging sugar exports (bearish USD-priced SB).",
            "source": "yfinance (USDBRL=X)",
            "source_url": "https://finance.yahoo.com/quote/USDBRL%3DX/",
            "rows": [
                {"date": pd.Timestamp(r["date"]).strftime("%Y-%m-%d"), "val": f"BRL {_safe_float(r['usdbrl_close']):.4f} | SB×BRL {_safe_float(r['sb_brl']):.2f}"}
                for _, r in recent7.iterrows()
            ],
        },
        "cot_pos": {
            "title": "CFTC Managed Money Net Positioning (Lagged)",
            "desc": "Weekly CFTC Disaggregated COT futures-only Managed Money net % of Open Interest, lagged strictly to Saturday post-Friday 3:30 PM ET release.",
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

    # Latest CEPEA/ESALQ Brazil hydrous ethanol reading (if cached)
    cepea_path = BACKTEST_PARQUET.parent.parent / "data" / "raw" / "cepea" / "cepea_ethanol_weekly.parquet"
    cepea_brl, cepea_usd, cepea_eq_cent = np.nan, np.nan, np.nan
    if cepea_path.exists():
        cdf = pd.read_parquet(cepea_path).sort_values("date")
        if not cdf.empty:
            cepea_brl = _safe_float(cdf["ethanol_brl_l"].iloc[-1], np.nan)
            cepea_usd = _safe_float(cdf["ethanol_usd_l"].iloc[-1], np.nan)
            cepea_eq_cent = cepea_usd * 32.0 if np.isfinite(cepea_usd) else np.nan

    # Live Input-Factor Signal Board
    def _lean_badge(direction: str) -> str:
        if direction == "BULL":
            return "<span class='sig-pill sig-long'>BULLISH SB</span>"
        if direction == "BEAR":
            return "<span class='sig-pill sig-short'>BEARISH SB</span>"
        if direction == "VOL":
            return "<span class='sig-pill' style='background:rgba(245,158,11,0.18);color:var(--amber);'>VOL / RISK</span>"
        return "<span class='sig-pill sig-flat'>NEUTRAL</span>"

    rb_5d = _safe_float(latest.get("rb_ret_5d"))
    bz_5d = _safe_float(latest.get("bz_ret_5d"))
    usdbrl_5d = _safe_float(latest.get("usdbrl_ret_5d"))
    sb_ret_5d = _safe_float(latest.get("sb_ret_5d"))
    sb_ret_20d = _safe_float(latest.get("sb_ret_20d"))
    sb_rb_z60 = _safe_float(latest.get("sb_rb_ratio_zscore_60d"))

    factors = [
        ("RBOB Gasoline (Ethanol Parity)", f"5d {rb_5d*100:+.1f}% · SB/RB {sb_rb_val:.4f} (z60 {sb_rb_z60:+.2f})",
         "BULL" if rb_5d > 0.015 else ("BEAR" if rb_5d < -0.015 else "NEUTRAL"),
         "Higher gasoline makes hydrous ethanol more profitable in Brazil → mills divert cane away from sugar → bullish SB.", "IN MODEL"),
        ("Brent Crude Oil", f"5d {bz_5d*100:+.1f}%",
         "BULL" if bz_5d > 0.02 else ("BEAR" if bz_5d < -0.02 else "NEUTRAL"),
         "Sets the global energy/biofuel floor that anchors Brazil ethanol pricing.", "IN MODEL"),
        ("Brazilian Real (USD/BRL)", f"{usdbrl_val:.4f} (5d {usdbrl_5d*100:+.1f}%)",
         "BEAR" if usdbrl_5d > 0.01 else ("BULL" if usdbrl_5d < -0.01 else "NEUTRAL"),
         "Weaker Real (USD/BRL ↑) increases BRL sugar price received by mills → incentivizes heavier exports → bearish SB.", "IN MODEL"),
        ("SB Momentum & Mean Reversion", f"5d {sb_ret_5d*100:+.1f}% · 20d {sb_ret_20d*100:+.1f}%",
         "BULL" if sb_ret_20d > 0.03 else ("BEAR" if sb_ret_20d < -0.03 else "NEUTRAL"),
         "Captures multi-day swing momentum vs. overextension mean-reversion (returns only, never raw price levels).", "IN MODEL"),
        ("Brazil CS Cane-Belt Rain (30d)", f"{br_p30:.0f} mm (anom {br_p30_anom:+.0f} mm)" if np.isfinite(br_p30) and np.isfinite(br_p30_anom) else "—",
         "BULL" if np.isfinite(br_p30_anom) and abs(br_p30_anom) > 60 else "NEUTRAL",
         "Excess rain stalls harvest & crushing trucks; severe dryness cuts cane yields. Context monitor (priced fast by radar desks).", "CONTEXT"),
        ("India Seasonal Stress (Monsoon/Harvest)", f"Anom {in_p30_anom:+.0f} mm · Stress {_safe_float(latest.get('wx_in_stress')):.0f} mm" if np.isfinite(in_p30_anom) else "—",
         "BULL" if _safe_float(latest.get("wx_in_stress")) > 40 else "NEUTRAL",
         "Monsoon deficits (Jun–Sep) raise export-ban risk; harvest rain (Nov–Apr) delays crushing. Active in model.", "IN MODEL"),
        ("Thailand Growing Dryness (May–Oct)", f"Anom {th_p30_anom:+.0f} mm · Dry {_safe_float(latest.get('wx_th_grow_dry')):.0f} mm" if np.isfinite(th_p30_anom) else "—",
         "BULL" if _safe_float(latest.get("wx_th_grow_dry")) > 40 else "NEUTRAL",
         "Dryness during May–Oct growing season tightens Asian exports (#2 global exporter). Active in model.", "IN MODEL"),
        ("CEPEA Hydrous Ethanol (Brazil)", f"R${cepea_brl:.2f}/L (${cepea_usd:.3f}/L · ~{cepea_eq_cent:.1f}¢ eq)" if np.isfinite(cepea_brl) and np.isfinite(cepea_eq_cent) else "—",
         "BULL" if np.isfinite(cepea_eq_cent) and cepea_eq_cent > sb_close + 0.5 else ("BEAR" if np.isfinite(cepea_eq_cent) and cepea_eq_cent < sb_close - 0.5 else "NEUTRAL"),
         "True local São Paulo ethanol price (CEPEA/ESALQ). When parity floor sits near/above SB, mills favor ethanol → limits sugar downside. (20d IC -0.0730).", "CONTEXT"),
        ("CFTC Managed Money (Lagged)", f"{cot_pct*100:+.1f}% OI ({cot_pctile*100:.0f}th 52w)" if np.isfinite(cot_pct) and np.isfinite(cot_pctile) else "—",
         "BEAR" if np.isfinite(cot_pctile) and cot_pctile >= 0.90 else ("BULL" if np.isfinite(cot_pctile) and cot_pctile <= 0.10 else "NEUTRAL"),
         "Tracks hedge-fund crowding (lagged post-Friday 3:30 PM ET). Extreme longs risk liquidation; extreme shorts risk squeezes.", "CONTEXT"),
    ]
    # Top 3 high-signal drivers + crisp 1-line summary (keep full table tucked in details)
    top_factors = [
        ("CEPEA Ethanol Parity (Brazil)", f"R${cepea_brl:.2f}/L · ~{cepea_eq_cent:.1f}¢ eq" if np.isfinite(cepea_brl) and np.isfinite(cepea_eq_cent) else "—",
         "BULL" if np.isfinite(cepea_eq_cent) and cepea_eq_cent > sb_close + 0.5 else ("BEAR" if np.isfinite(cepea_eq_cent) and cepea_eq_cent < sb_close - 0.5 else "NEUTRAL"),
         "Real São Paulo ethanol price vs. SB. Sets the mill sugar-vs-ethanol floor."),
        ("USD/BRL (Brazil Export FX)", f"{usdbrl_val:.4f} (5d {usdbrl_5d*100:+.1f}%)",
         "BEAR" if usdbrl_5d > 0.01 else ("BULL" if usdbrl_5d < -0.01 else "NEUTRAL"),
         "Weaker Real encourages Brazilian sugar exports → bearish SB."),
        ("CFTC Managed Money (COT)", f"{cot_pct*100:+.1f}% OI ({cot_pctile*100:.0f}th 52w)" if np.isfinite(cot_pct) and np.isfinite(cot_pctile) else "—",
         "BEAR" if np.isfinite(cot_pctile) and cot_pctile >= 0.90 else ("BULL" if np.isfinite(cot_pctile) and cot_pctile <= 0.10 else "NEUTRAL"),
         "Fund crowding filter (Friday-lagged). Extremes flag squeeze/liquidation risk."),
    ]
    top_input_rows = "".join(
        f"<tr><td><strong>{_esc(f[0])}</strong></td><td class='mono' style='white-space:nowrap;'>{_esc(f[1])}</td>"
        f"<td>{_lean_badge(f[2])}</td><td class='muted' style='font-size:12px;'>{_esc(f[3])}</td></tr>"
        for f in top_factors
    )
    parity_note = (
        f"SB ({sb_close:.2f}¢) is trading right near the Brazilian hydrous ethanol floor (~{cepea_eq_cent:.1f}¢ eq)."
        if np.isfinite(cepea_eq_cent) and abs(sb_close - cepea_eq_cent) <= 1.0
        else (f"SB ({sb_close:.2f}¢) sits {'above' if sb_close > cepea_eq_cent else 'below'} Brazil's ethanol floor (~{cepea_eq_cent:.1f}¢ eq)." if np.isfinite(cepea_eq_cent) else "Tracking Brazil/India/Thailand fundamentals.")
    )
    wx_note = f"India 30d rain anom {in_p30_anom:+.0f} mm · Thailand {th_p30_anom:+.0f} mm · Brazil CS {br_p30_anom:+.0f} mm." if np.isfinite(in_p30_anom) and np.isfinite(th_p30_anom) and np.isfinite(br_p30_anom) else ""
    driver_summary_text = f"{parity_note} RBOB 5d is {rb_5d*100:+.1f}%, Brent 5d is {bz_5d*100:+.1f}%, and USD/BRL 5d is {usdbrl_5d*100:+.1f}%. {wx_note}".strip()

    input_rows_html = "".join(
        f"<tr><td><strong>{_esc(f[0])}</strong></td><td class='mono' style='white-space:nowrap;'>{_esc(f[1])}</td>"
        f"<td>{_lean_badge(f[2])}</td><td class='muted' style='font-size:12px;'>{_esc(f[3])}</td>"
        f"<td class='mono muted' style='font-size:11px;white-space:nowrap;'>{_esc(f[4])}</td></tr>"
        for f in factors
    )

    # Ledger rows (ALL 4 models for side-by-side comparison!)
    ledger_rows_html = ""
    if not ledger.empty:
        lsub = ledger.sort_values(["target_date", "model"], ascending=[False, True]).head(60)
        for _, r in lsub.iterrows():
            pos_lbl = str(r.get("signal_label", "FLAT"))
            pcls = "sig-long" if pos_lbl == "LONG" else ("sig-short" if pos_lbl == "SHORT" else "sig-flat")
            m_lbl = str(r.get("model", ""))
            mbadge = "<span class='badge badge-blue'>LIVE</span>" if m_lbl == LIVE_CHAMPION else "<span class='badge badge-muted'>SHADOW</span>"
            ledger_rows_html += (
                f"<tr><td>{_esc(r.get('target_date'))}</td>"
                f"<td><strong>{_esc(m_lbl)}</strong>{mbadge}</td>"
                f"<td><span class='sig-pill {pcls}'>{_esc(pos_lbl)}</span></td>"
                f"<td class='num'>{_safe_float(r.get('entry_close')):.2f} → {_safe_float(r.get('exit_close')):.2f}</td>"
                f"<td class='num'>{_safe_float(r.get('pred_p50_bps')):+.0f} bps</td>"
                f"<td class='num'>{_safe_float(r.get('realized_ret_bps')):+.0f} bps</td>"
                f"<td class='num'>{_fmt_money(_safe_float(r.get('net_pnl')))}</td>"
                f"<td>{'✅' if str(r.get('before_cutoff')).lower() in ('true', '1') else '⚠️'}</td></tr>"
                f"<tr class='rationale-row'><td colspan='8'><em>Why:</em> {_esc(r.get('rationale', ''))}</td></tr>"
            )
    elif not sigs.empty:
        latest_sd = sigs["signal_date"].max()
        ssub = sigs.loc[sigs["signal_date"] == latest_sd].sort_values("model")
        for _, sr in ssub.iterrows():
            pl = str(sr.get("signal_label", "FLAT"))
            pc = "sig-long" if pl == "LONG" else ("sig-short" if pl == "SHORT" else "sig-flat")
            ml = str(sr.get("model", ""))
            mbadge = "<span class='badge badge-blue'>LIVE</span>" if ml == LIVE_CHAMPION else "<span class='badge badge-muted'>SHADOW</span>"
            ok = str(sr.get("before_cutoff", True)).lower() in ("true", "1")
            ledger_rows_html += (
                f"<tr><td>{_esc(sr.get('target_date'))} <span class='muted'>(Pending)</span></td>"
                f"<td><strong>{_esc(ml)}</strong>{mbadge}</td>"
                f"<td><span class='sig-pill {pc}'>{_esc(pl)}</span></td>"
                f"<td class='num'>{_safe_float(sr.get('sb_ref_close')):.2f} → —</td>"
                f"<td class='num'>{_safe_float(sr.get('pred_p50_bps')):+.0f} / {_safe_float(sr.get('pred_p50_20d_bps')):+.0f} bps</td>"
                f"<td class='num'>—</td><td class='num'>—</td>"
                f"<td>{'✅' if ok else '⚠️'}</td></tr>"
                f"<tr class='rationale-row'><td colspan='8'><em>Why:</em> {_esc(sr.get('rationale', ''))}</td></tr>"
            )
    else:
        ledger_rows_html = "<tr><td colspan='8' class='muted' style='text-align:center;padding:18px;'>Clean live ledger — $100,000.00 equity, 0 settled days.</td></tr>"

    # Build data for the two sleek institutional tiles:
    #   1) LIVE MODEL RACE: Model A vs ENS_ABC (Premium) vs Buy & Hold SB
    #   2) PAPER-TRADE PROFIT & LOSS with Active / Pending | Latest Settled | All History tabs
    latest_sig_dt = str(sigs["signal_date"].max()) if not sigs.empty else str(latest["date"].date())
    race_models = [
        ("Model_A", "Model A (Live, +IN/TH)", "#38bdf8"),
        ("ENS_ABC", "ENS_ABC (Premium: BR+IN+TH+COT)", "#f59e0b"),
        ("Buy_and_Hold", "Buy & Hold SB (Benchmark)", "#94a3b8"),
    ]
    race_rows_html = ""
    any_settled = False
    for mkey, mlabel, mcolor in race_models:
        if mkey == "Buy_and_Hold":
            race_rows_html += (
                f"<tr>"
                f"<td><span style='color:{mcolor};font-weight:600;'>{_esc(mlabel)}</span></td>"
                f"<td class='mono'>0</td>"
                f"<td class='mono'>$0.00</td>"
                f"<td class='muted'>—</td>"
                f"<td class='mono'>LONG</td>"
                f"<td class='mono muted'>—</td>"
                f"</tr>"
            )
            continue

        s_sub = ledger.loc[ledger["model"] == mkey] if not ledger.empty else pd.DataFrame()
        n_set = int(len(s_sub))
        if n_set > 0:
            any_settled = True
        live_net = float(s_sub["net_pnl"].sum()) if n_set > 0 else 0.0
        wr_str = f"{(s_sub['net_pnl'] > 0).mean() * 100:.1f}%" if n_set > 0 else "—"

        sig_r = sigs.loc[(sigs["model"] == mkey) & (sigs["signal_date"] == latest_sig_dt)] if not sigs.empty else pd.DataFrame()
        if not sig_r.empty:
            sr = sig_r.iloc[-1]
            slbl = str(sr.get("signal_label", "FLAT"))
            sz = _safe_float(sr.get("blend_z"))
            sig_disp = f"{slbl} (z={sz:+.2f})"
            est_usd = _safe_float(sr.get("expected_move_usd")) if slbl != "FLAT" else 0.0
            est_str = _fmt_money(est_usd)
        else:
            sig_disp = "FLAT"
            est_str = "$0.00"

        race_rows_html += (
            f"<tr>"
            f"<td><span style='color:{mcolor};font-weight:600;'>{_esc(mlabel)}</span></td>"
            f"<td class='mono'>{n_set}</td>"
            f"<td class='mono'>{_fmt_money(live_net) if live_net != 0 else '$0.00'}</td>"
            f"<td class='mono muted'>{wr_str}</td>"
            f"<td class='mono'>{_esc(sig_disp)}</td>"
            f"<td class='mono'>{est_str}</td>"
            f"</tr>"
        )
    race_leader = "See live net P&L" if any_settled else "Pending live settlement"

    # Build JSON rows for tabbed PAPER-TRADE PROFIT & LOSS tile
    pnl_records = []
    if not sigs.empty:
        settled_keys = set(zip(ledger["target_date"].astype(str), ledger["model"].astype(str))) if not ledger.empty else set()
        for _, sr in sigs.sort_values(["target_date", "model"], ascending=[False, True]).iterrows():
            td = str(sr.get("target_date", ""))
            mk = str(sr.get("model", ""))
            if (td, mk) in settled_keys:
                continue
            slbl = str(sr.get("signal_label", "FLAT"))
            est_usd = _safe_float(sr.get("expected_move_usd")) if slbl != "FLAT" else 0.0
            pnl_records.append({
                "date": td,
                "model": mk,
                "label": "Model A (Live, +IN/TH)" if mk == "Model_A" else "ENS_ABC (Premium)",
                "color": "#38bdf8" if mk == "Model_A" else "#f59e0b",
                "status": "Pending",
                "signal": f"{slbl} (z={_safe_float(sr.get('blend_z')):+.2f})",
                "est_pnl": _fmt_money(est_usd) if est_usd != 0 else "$0.00",
                "actual_pnl": "Pending",
                "rationale": str(sr.get("rationale", "")),
                "bucket": "pending",
            })
    if not ledger.empty:
        latest_td = str(ledger["target_date"].max())
        for _, r in ledger.sort_values(["target_date", "model"], ascending=[False, True]).head(80).iterrows():
            td = str(r.get("target_date", ""))
            mk = str(r.get("model", ""))
            slbl = str(r.get("signal_label", "FLAT"))
            pnl_records.append({
                "date": td,
                "model": mk,
                "label": "Model A (Live, +IN/TH)" if mk == "Model_A" else "ENS_ABC (Premium)",
                "color": "#38bdf8" if mk == "Model_A" else "#f59e0b",
                "status": "Settled",
                "signal": slbl,
                "est_pnl": f"{_safe_float(r.get('pred_p50_bps')):+.0f} bps",
                "actual_pnl": _fmt_money(_safe_float(r.get("net_pnl"))),
                "rationale": str(r.get("rationale", "")),
                "bucket": "latest_settled" if td == latest_td else "settled",
            })

    r_status = str(risk.get("status", "GREEN")).upper()
    r_cls = "risk-green" if r_status == "GREEN" else ("risk-amber" if r_status == "AMBER" else "risk-red")
    r_drivers = "".join(f"<li>{_esc(d)}</li>" for d in risk.get("drivers", []))
    headlines_html = "".join(
        f"<li><a href='{_esc(h.get('link', '#'))}' target='_blank' rel='noopener'>{_esc(h.get('title'))}</a> "
        f"<span class='muted'>({_esc(h.get('source', ''))})</span></li>"
        for _, h in news.head(8).iterrows()
    ) if not news.empty else "<li class='muted'>No RSS headlines cached yet.</li>"

    updated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    plotly_js = py_offline.get_plotlyjs()

    page_html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>ICE Sugar No. 11 (SB) — MIX Ridge Desk</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  <script>{plotly_js}</script>
  <style>
    :root {{
      --bg: #0b0f14; --surface: #121821; --surface-2: #17202b; --border: #222d3c;
      --text: #e6edf3; --muted: #8b9bb0; --green: #22c55e; --amber: #f59e0b;
      --red: #ef4444; --blue: #38bdf8; --purple: #a78bfa;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; background: var(--bg); color: var(--text); line-height: 1.45; font-size: 14px; }}
    .mono, .num {{ font-family: 'JetBrains Mono', ui-monospace, monospace; font-variant-numeric: tabular-nums; }}
    .status-strip {{ background: #0e141c; border-bottom: 1px solid var(--border); padding: 8px 20px; display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between; font-size: 12px; color: var(--muted); }}
    .status-strip strong {{ color: var(--text); }}
    .wrap {{ max-width: 1320px; margin: 0 auto; padding: 18px 20px 44px; }}
    .risk-banner {{ border: 1px solid var(--border); border-radius: 10px; padding: 14px 18px; margin-bottom: 16px; background: var(--surface); display: flex; flex-wrap: wrap; gap: 14px; justify-content: space-between; }}
    .risk-green {{ border-left: 4px solid var(--green); }} .risk-amber {{ border-left: 4px solid var(--amber); }} .risk-red {{ border-left: 4px solid var(--red); }}
    .risk-pill {{ display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 11px; font-weight: 700; letter-spacing: 0.05em; }}
    .risk-green .risk-pill {{ background: rgba(34,197,94,0.16); color: var(--green); }}
    .risk-amber .risk-pill {{ background: rgba(245,158,11,0.16); color: var(--amber); }}
    .risk-red .risk-pill {{ background: rgba(239,68,68,0.16); color: var(--red); }}
    .risk-banner ul {{ margin: 6px 0 0 18px; padding: 0; color: var(--muted); font-size: 12.5px; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 12px; margin-bottom: 18px; }}
    @media (max-width: 1160px) {{ .kpi-grid {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }} }}
    @media (max-width: 640px) {{ .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
    .kpi {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 13px 14px; cursor: pointer; text-align: left; width: 100%; color: inherit; display: flex; flex-direction: column; justify-content: space-between; transition: border-color .15s, background .15s; }}
    .kpi:hover {{ border-color: var(--blue); background: var(--surface-2); }}
    .kpi-label {{ font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
    .kpi-val {{ font-size: 20px; font-weight: 600; margin-top: 6px; }}
    .kpi-sub {{ font-size: 11px; color: var(--muted); margin-top: 5px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
    .card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px; margin-bottom: 16px; }}
    .card h2 {{ margin: 0 0 10px; font-size: 14.5px; font-weight: 600; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }}
    .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
    @media (max-width: 960px) {{ .two-col {{ grid-template-columns: 1fr; }} }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
    th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
    th {{ color: var(--muted); font-weight: 500; font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.03em; }}
    td.num, th.num {{ text-align: right; }}
    .muted {{ color: var(--muted); }}
    .rationale-row td {{ background: rgba(255,255,255,0.015); color: var(--muted); font-size: 11.8px; padding: 5px 10px 9px; }}
    .badge {{ padding: 2px 6px; border-radius: 4px; font-size: 10px; font-weight: 700; margin-left: 6px; }}
    .badge-blue {{ background: rgba(56,189,248,0.18); color: var(--blue); }}
    .badge-muted {{ background: rgba(139,155,176,0.18); color: var(--muted); }}
    .sig-pill {{ padding: 2px 8px; border-radius: 5px; font-size: 11px; font-weight: 700; }}
    .sig-long {{ background: rgba(34,197,94,0.18); color: var(--green); }}
    .sig-short {{ background: rgba(239,68,68,0.18); color: var(--red); }}
    .sig-flat {{ background: rgba(139,155,176,0.18); color: var(--muted); }}
    details summary {{ cursor: pointer; color: var(--blue); font-size: 12.5px; font-weight: 500; margin-top: 8px; }}
    .tab-bar {{ display: flex; gap: 8px; flex-wrap: wrap; margin: 10px 0 8px; }}
    .tab-btn {{ background: var(--surface-2); border: 1px solid var(--border); color: var(--muted); padding: 6px 12px; border-radius: 7px; cursor: pointer; font-family: inherit; font-size: 12.5px; font-weight: 500; transition: all .15s; }}
    .tab-btn:hover {{ border-color: var(--blue); color: var(--text); }}
    .tab-btn.active {{ border-color: #3b82f6; color: var(--text); background: rgba(59,130,246,0.14); }}
    .expand-btn {{ background: transparent; border: 0; color: var(--blue); cursor: pointer; font-family: inherit; font-size: 12px; font-weight: 500; padding: 0; }}
    .expand-btn:hover {{ text-decoration: underline; }}
    .clickable-row {{ cursor: pointer; }}
    .clickable-row:hover td {{ background: rgba(255,255,255,0.025); }}
    .table-scroll {{ overflow-x: auto; }}
    .modal-bg {{ display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.72); z-index: 1000; align-items: center; justify-content: center; padding: 20px; }}
    .modal-bg.open {{ display: flex; }}
    .modal {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; max-width: 520px; width: 100%; padding: 20px; }}
    .modal h3 {{ margin: 0 0 8px; font-size: 16px; }}
    .modal p {{ color: var(--muted); font-size: 13px; margin: 0 0 12px; }}
    .modal-close {{ float: right; background: transparent; border: 1px solid var(--border); color: var(--text); border-radius: 6px; padding: 3px 9px; cursor: pointer; }}
    .news-list {{ margin: 8px 0 0; padding-left: 18px; font-size: 12.5px; }}
    .news-list a {{ color: var(--blue); text-decoration: none; }}
    footer {{ text-align: center; color: var(--muted); font-size: 11.5px; margin-top: 24px; }}
  </style>
</head>
<body>
  <div class="status-strip">
    <div><strong>ICE Sugar No. 11 (SB=F)</strong> &nbsp;|&nbsp; MIX Ridge (5d+20d, +IN/TH Seasonal, 20d Hold) vs. Buy &amp; Hold &nbsp;|&nbsp; 112,000 lbs ($1,120 / 1¢)</div>
    <div class="mono">As of <strong>{_esc(str(latest['date'].date()))}</strong> &nbsp;|&nbsp; Cutoff 13:00 ET: <strong>{'PASS ✅' if cutoff_ok else 'LATE ⚠️'}</strong> &nbsp;|&nbsp; Built {updated_utc}</div>
  </div>

  <div class="wrap">
    <div class="risk-banner {r_cls}">
      <div style="flex:1;min-width:260px;">
        <div><span class="risk-pill">{_esc(r_status)} RISK REGIME</span> &nbsp;<strong>{_esc(risk.get('headline', 'Monitoring market regime.'))}</strong></div>
        <ul>{r_drivers}</ul>
        <details>
          <summary>Recent Sugar / Brazil / India / Ethanol Headlines</summary>
          <ul class="news-list">{headlines_html}</ul>
        </details>
      </div>
      <div class="muted mono" style="font-size:11px;">Source: {_esc(risk.get('source', 'rule_based_fallback'))}</div>
    </div>

    <div class="kpi-grid">
      <button class="kpi" onclick="openModal('sb_price')">
        <div class="kpi-label">SB=F Close</div>
        <div class="kpi-val mono">{sb_close:.2f} ¢/lb</div>
        <div class="kpi-sub mono">{sb_1d_bps:+.0f} bps (1d)</div>
      </button>
      <button class="kpi" onclick="openModal('paper_acct')">
        <div class="kpi-label">$100K Paper Acct</div>
        <div class="kpi-val mono">${champ_eq:,.2f}</div>
        <div class="kpi-sub mono">{champ_days} settled days · {_fmt_money(champ_pnl)}</div>
      </button>
      <button class="kpi" onclick="openModal('signal_mix')">
        <div class="kpi-label">MIX Ridge Signal</div>
        <div class="kpi-val"><span class="sig-pill {sig_cls}" style="font-size:14px;">{_esc(sig_lbl)}</span></div>
        <div class="kpi-sub mono">z={sig_z:+.2f} · 20d Hold</div>
      </button>
      <button class="kpi" onclick="openModal('ethanol_parity')">
        <div class="kpi-label">SB / RBOB Parity</div>
        <div class="kpi-val mono">{sb_rb_val:.4f}</div>
        <div class="kpi-sub mono">RBOB 5d {rb_5d*100:+.1f}%</div>
      </button>
      <button class="kpi" onclick="openModal('usdbrl')">
        <div class="kpi-label">USD/BRL</div>
        <div class="kpi-val mono">{usdbrl_val:.4f}</div>
        <div class="kpi-sub mono">SB×BRL {sb_brl_val:.2f}</div>
      </button>
      <button class="kpi" onclick="openModal('cot_pos')">
        <div class="kpi-label">COT Managed Money</div>
        <div class="kpi-val mono">{f'{cot_pct*100:+.1f}%' if np.isfinite(cot_pct) else '—'}</div>
        <div class="kpi-sub mono">{f'{cot_pctile*100:.0f}th 52w pctile' if np.isfinite(cot_pctile) else 'Friday-lagged'}</div>
      </button>
    </div>

    <div class="card">
      <h2>
        <span>SB=F 90-Day Price &amp; Forward 5d / 20d Forecast</span>
        <span class="muted mono" style="font-size:11.5px;">5d: {p50_5d:.2f}¢ ({sig_5d_bps:+.0f} bps) · 20d: {p50_20d:.2f}¢ ({sig_20d_bps:+.0f} bps)</span>
      </h2>
      <div id="chart-sb" style="width:100%;height:310px;"></div>
    </div>

    <div class="card">
      <h2>
        <span>Global Cane-Belt Rainfall (Observed 45d + Forecast 14d, mm/day)</span>
        <span class="muted mono" style="font-size:11px;">Season-Aware · Month-Specific Risk</span>
      </h2>
      <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;">
        <div>
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;font-size:12px;">
            <strong>Brazil Center-South</strong><span class="muted mono" style="font-size:10.5px;">{_esc(br_phase)}</span>
          </div>
          <div id="chart-wx-br" style="width:100%;height:230px;"></div>
        </div>
        <div>
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;font-size:12px;">
            <strong>India (MH + UP)</strong><span class="muted mono" style="font-size:10.5px;">{_esc(in_phase)}</span>
          </div>
          <div id="chart-wx-in" style="width:100%;height:230px;"></div>
        </div>
        <div>
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;font-size:12px;">
            <strong>Thailand (Nakhon Sawan)</strong><span class="muted mono" style="font-size:10.5px;">{_esc(th_phase)}</span>
          </div>
          <div id="chart-wx-th" style="width:100%;height:230px;"></div>
        </div>
      </div>
      <details style="margin-top:10px;">
        <summary>Seasonal Weather Model Test (Month-Specific BR / IN / TH Stress vs. Base MIX Ridge)</summary>
        <div class="table-scroll" style="margin-top:8px;">
          <table>
            <thead><tr><th>Variant</th><th class="num">5d IC</th><th class="num">20d IC</th><th class="num">RT</th><th class="num">Net P&amp;L</th><th class="num">Sharpe</th><th class="num">Max DD</th></tr></thead>
            <tbody>{wx_abl_rows}</tbody>
          </table>
          <p class="muted" style="font-size:11.5px;margin:8px 0 0;">Notice India monsoon/harvest stress jumped 20d IC from <code>-0.0513</code> to <code>+0.0001</code> and cut Max DD from <code>-$18,742</code> to <code>-$15,300</code> (better than Buy &amp; Hold <code>-$16,397</code>). Thailand growing-season dryness (May–Oct) alone has the strongest standalone 20d IC (<code>+0.0943</code>).</p>
        </div>
      </details>
    </div>

    <div class="card">
      <h2><span>Ethanol Parity (SB/RBOB) &amp; SB×USD/BRL</span><span class="muted mono" style="font-size:11px;">90d History</span></h2>
      <div id="chart-parity" style="width:100%;height:270px;"></div>
    </div>

    <div class="card">
      <h2>
        <span>$100K Walk-Forward: MIX Ridge (+IN/TH Seasonal, 20d Hold) vs. Buy &amp; Hold SB</span>
        <span class="mono" style="font-size:11.5px;color:{verdict_color};font-weight:700;">{verdict_text}: {_fmt_money(excess_pnl)}</span>
      </h2>
      <div style="display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin-bottom:12px;">
        <div style="background:var(--surface-2);border:1px solid var(--border);border-radius:8px;padding:10px 12px;">
          <div class="kpi-label">Excess P&amp;L vs B&amp;H</div>
          <div class="mono" style="font-size:17px;font-weight:600;color:{verdict_color};">{_fmt_money(excess_pnl)}</div>
          <div class="kpi-sub mono">{excess_ret:+.2f}% cumulative</div>
        </div>
        <div style="background:var(--surface-2);border:1px solid var(--border);border-radius:8px;padding:10px 12px;">
          <div class="kpi-label">Sharpe vs B&amp;H</div>
          <div class="mono" style="font-size:17px;font-weight:600;">{_safe_float(mix_tr.get('sharpe')):+.2f} <span class="muted" style="font-size:13px;">vs {_safe_float(bh_tr.get('sharpe')):+.2f}</span></div>
          <div class="kpi-sub mono">Δ {sharpe_delta:+.2f}</div>
        </div>
        <div style="background:var(--surface-2);border:1px solid var(--border);border-radius:8px;padding:10px 12px;">
          <div class="kpi-label">Years Beating B&amp;H</div>
          <div class="mono" style="font-size:17px;font-weight:600;">{win_years} / {total_years}</div>
          <div class="kpi-sub mono">{(win_years/total_years*100.0) if total_years else 0:.0f}% calendar years</div>
        </div>
        <div style="background:var(--surface-2);border:1px solid var(--border);border-radius:8px;padding:10px 12px;">
          <div class="kpi-label">Max DD vs B&amp;H</div>
          <div class="mono" style="font-size:17px;font-weight:600;">{_fmt_money(_safe_float(mix_tr.get('max_drawdown')))}</div>
          <div class="kpi-sub mono">B&amp;H {_fmt_money(_safe_float(bh_tr.get('max_drawdown')))} (Δ {_fmt_money(dd_delta)})</div>
        </div>
      </div>
      <div id="chart-eq" style="width:100%;height:260px;"></div>
      <div class="table-scroll" style="margin-top:10px;">
        <table>
          <thead><tr><th>Strategy</th><th class="num">Net P&amp;L</th><th class="num">Return</th><th class="num">Sharpe</th><th class="num">Max DD</th><th class="num">Round-Turns</th><th class="num">Gross</th><th class="num">Friction</th><th class="num">Win Rate</th></tr></thead>
          <tbody>{h2h_rows}</tbody>
        </table>
      </div>
      <details style="margin-top:10px;">
        <summary>Full Historical Backtest Details (Spread Chart, Yearly &amp; Monthly)</summary>
        <div id="chart-spread" style="width:100%;height:185px;margin-top:10px;"></div>
        <div class="table-scroll" style="margin-top:12px;">
          <table>
            <thead><tr><th>Year</th><th class="num">Model_A</th><th class="num">Buy &amp; Hold SB</th><th class="num">Spread (vs B&amp;H)</th><th>Result</th></tr></thead>
            <tbody>{yearly_rows_html}</tbody>
          </table>
        </div>
        <div class="table-scroll" style="margin-top:12px;">
          <table>
            <thead><tr><th>Month</th><th class="num">Model_A</th><th class="num">Buy &amp; Hold SB</th><th class="num">Spread (vs B&amp;H)</th></tr></thead>
            <tbody>{monthly_rows_html}</tbody>
          </table>
        </div>
      </details>
    </div>

    <div class="card">
      <h2>
        <span>What the Model Actually Weights (20d Horizon, bps per +1σ Move)</span>
        <span class="muted mono" style="font-size:11px;">Green = bullish SB · Red = bearish SB</span>
      </h2>
      <div id="chart-weights" style="width:100%;height:280px;"></div>
    </div>

    <div class="card">
      <h2>
        <span>Key Drivers Today (Summary)</span>
        <span class="muted mono" style="font-size:11px;">Top 3 · Cutoff ≤ 13:00 ET</span>
      </h2>
      <p style="margin:0 0 10px;color:#cbd5e1;font-size:13px;">{_esc(driver_summary_text)}</p>
      <div class="table-scroll">
        <table>
          <thead><tr><th>Factor</th><th>Live Reading</th><th>Lean</th><th>Why It Matters</th></tr></thead>
          <tbody>{top_input_rows}</tbody>
        </table>
      </div>
      <details>
        <summary>All Input Factors, Contract Specs &amp; Crop Calendar</summary>
        <div class="table-scroll" style="margin-top:8px;">
          <table>
            <thead><tr><th>Input Factor</th><th>Live Reading</th><th>Lean</th><th>How It Moves Raw Sugar (SB=F)</th><th>Status</th></tr></thead>
            <tbody>{input_rows_html}</tbody>
          </table>
        </div>
        <div class="two-col" style="margin-top:10px;font-size:12.5px;">
          <div style="background:var(--surface-2);padding:12px;border-radius:8px;border:1px solid var(--border);">
            <strong>Contract &amp; Session Basics</strong>
            <ul style="margin:6px 0 0 18px;color:var(--muted);">
              <li><strong>Size:</strong> 112,000 lbs (50 long tons) · <code>$1,120</code> per <code>1.00¢/lb</code> · tick <code>$11.20</code>.</li>
              <li><strong>Hours:</strong> Electronic <strong>3:30 AM – 1:00 PM ET</strong> (most active 8:00 AM–12:30 PM ET).</li>
              <li><strong>Expiry:</strong> Mar (<code>H</code>), May (<code>K</code>), Jul (<code>N</code>), Oct (<code>V</code>).</li>
            </ul>
          </div>
          <div style="background:var(--surface-2);padding:12px;border-radius:8px;border:1px solid var(--border);">
            <strong>The 3 Big Origins</strong>
            <ul style="margin:6px 0 0 18px;color:var(--muted);">
              <li><strong>Brazil Center-South (Apr–Nov):</strong> ~80% of seaborne exports. Watch UNICA crush &amp; ethanol parity.</li>
              <li><strong>India (Oct–Apr):</strong> Monsoon rain &amp; export quota/ban policy drive gap risk.</li>
              <li><strong>Thailand (Nov–Apr):</strong> #2 global exporter; dryness tightens Asian premiums.</li>
            </ul>
          </div>
        </div>
      </details>
    </div>

    <div class="card">
      <h2 style="text-transform:uppercase;letter-spacing:0.04em;font-size:13.5px;">
        <span>Live Model Race: Model A vs. ENS_ABC (Premium) vs. Buy &amp; Hold SB</span>
      </h2>
      <p class="muted" style="margin:-4px 0 10px;font-size:12.5px;">Leader: <strong style="color:var(--text);">{_esc(race_leader)}</strong> &middot; Latest day: {_esc(latest_sig_dt)}</p>
      <div class="table-scroll">
        <table>
          <thead><tr><th>Model</th><th>Settled Days</th><th>Live Net P&amp;L</th><th>Win Rate</th><th>Latest Signal</th><th>Est. 20d P&amp;L</th></tr></thead>
          <tbody>{race_rows_html}</tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <h2 style="text-transform:uppercase;letter-spacing:0.04em;font-size:13.5px;">
        <span>Paper-Trade Profit &amp; Loss</span>
      </h2>
      <div class="tab-bar">
        <button class="tab-btn active" onclick="filterPnl('pending', this)">Active / Pending</button>
        <button class="tab-btn" onclick="filterPnl('latest_settled', this)">Latest Settled</button>
        <button class="tab-btn" onclick="filterPnl('all', this)">All History (1 Row/Model)</button>
      </div>
      <p class="muted" style="margin:4px 0 10px;font-size:12.5px;">Upcoming locked-in trades (click any row to inspect rationale) &middot; 1 SB contract (112,000 lbs) &middot; $37.40 round-turn fee</p>
      <div class="table-scroll">
        <table>
          <thead><tr><th>Date</th><th>Model</th><th>Status</th><th>Signal</th><th>Est. P&amp;L</th><th>Actual P&amp;L</th><th>Details</th></tr></thead>
          <tbody id="pnl-tbody"></tbody>
        </table>
      </div>
    </div>

    <footer>
      Research &amp; paper-trading desk only — not investment advice. Futures carry leverage and overnight gap risk.<br/>
      Sources: Yahoo Finance (<code>yfinance</code>), Open-Meteo Archive &amp; Forecast, CFTC Disaggregated COT, Google News RSS.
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
      document.getElementById('modal-rows').innerHTML = d.rows.map(r => `<tr><td class="muted">${{r.date}}</td><td class="num mono">${{r.val}}</td></tr>`).join('');
      const s = document.getElementById('modal-src');
      s.textContent = d.source; s.href = d.source_url;
      document.getElementById('kpi-modal').classList.add('open');
    }}
    function closeModal() {{ document.getElementById('kpi-modal').classList.remove('open'); }}

    const PNL_RECORDS = {json.dumps(pnl_records)};
    function toggleRat(idx) {{
      const el = document.getElementById('rat-' + idx);
      if (!el) return;
      el.style.display = (el.style.display === 'table-row') ? 'none' : 'table-row';
    }}
    function filterPnl(tab, btn) {{
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      if (btn) btn.classList.add('active');
      const rows = PNL_RECORDS.filter(r => {{
        if (tab === 'pending') return r.bucket === 'pending';
        if (tab === 'latest_settled') return r.bucket === 'latest_settled';
        return true;
      }});
      const tb = document.getElementById('pnl-tbody');
      if (!rows.length) {{
        const msg = tab === 'latest_settled'
          ? 'No settled trades yet — clean start at $100,000.00 (0 settled days).'
          : 'No matching trades in this view.';
        tb.innerHTML = `<tr><td colspan="7" class="muted" style="text-align:center;padding:18px;">${{msg}}</td></tr>`;
        return;
      }}
      tb.innerHTML = rows.map((r, i) => `
        <tr class="clickable-row" onclick="toggleRat(${{i}})">
          <td class="mono">${{r.date}}</td>
          <td><span style="color:${{r.color}};font-weight:600;">${{r.label}}</span></td>
          <td>${{r.status}}</td>
          <td class="mono">${{r.signal}}</td>
          <td class="mono">${{r.est_pnl}}</td>
          <td class="mono">${{r.actual_pnl}}</td>
          <td><button class="expand-btn" onclick="event.stopPropagation();toggleRat(${{i}})">View rationale &#9662;</button></td>
        </tr>
        <tr id="rat-${{i}}" class="rationale-row" style="display:none;">
          <td colspan="7"><em>Why:</em> ${{r.rationale}}</td>
        </tr>
      `).join('');
    }}
    filterPnl('pending', document.querySelector('.tab-btn.active'));

    const baseLayout = {{
      paper_bgcolor: '#121821', plot_bgcolor: '#121821',
      font: {{ family: 'Inter, sans-serif', color: '#cbd5e1', size: 11 }},
      margin: {{ l: 54, r: 24, t: 28, b: 36 }},
      xaxis: {{ gridcolor: '#1f2937', linecolor: '#222d3c' }},
      yaxis: {{ gridcolor: '#1f2937', linecolor: '#222d3c' }},
      legend: {{ orientation: 'h', y: 1.13, x: 0 }},
      hovermode: 'x unified',
    }};
    const cfg = {{ responsive: true, displayModeBar: false }};

    // 1. SB=F 90d close + 5d/20d P50 & P10-P90 fan
    const sbDates = {json.dumps(sb_dates)};
    const sbCloses = {json.dumps(sb_closes)};
    const lastD = sbDates[sbDates.length - 1], lastP = sbCloses[sbCloses.length - 1];
    Plotly.newPlot('chart-sb', [
      {{ x: sbDates, y: sbCloses, type: 'scatter', mode: 'lines', name: 'SB=F Close (¢/lb)', line: {{ color: '#38bdf8', width: 2 }} }},
      {{ x: [lastD, {json.dumps(fcst_5d_date)}, {json.dumps(fcst_20d_date)}], y: [lastP, {p50_5d}, {p50_20d}], type: 'scatter', mode: 'lines+markers', name: 'P50 Forecast', line: {{ color: '#22c55e', width: 2, dash: 'dash' }} }},
      {{ x: [{json.dumps(fcst_5d_date)}, {json.dumps(fcst_5d_date)}], y: [{p10_5d}, {p90_5d}], type: 'scatter', mode: 'lines+markers', name: '5d 80% Band', line: {{ color: '#f59e0b', width: 3.5 }} }},
      {{ x: [{json.dumps(fcst_20d_date)}, {json.dumps(fcst_20d_date)}], y: [{p10_20d}, {p90_20d}], type: 'scatter', mode: 'lines+markers', name: '20d 80% Band', line: {{ color: '#a78bfa', width: 3.5 }} }},
    ], {{ ...baseLayout, height: 310, yaxis: {{ ...baseLayout.yaxis, title: '¢/lb', tickformat: '.2f' }} }}, cfg);

    // 2. Global Cane-Belt Rainfall (Brazil CS, India, Thailand)
    function plotRain(elId, d) {{
      Plotly.newPlot(elId, [
        {{ x: d.obs_d, y: d.obs_v, type: 'bar', name: 'Observed', marker: {{ color: '#38bdf8' }} }},
        {{ x: d.fc_d, y: d.fc_v, type: 'bar', name: 'Forecast', marker: {{ color: '#a78bfa' }} }},
      ], {{
        ...baseLayout, height: 230, barmode: 'overlay',
        margin: {{ l: 40, r: 10, t: 24, b: 32 }},
        yaxis: {{ ...baseLayout.yaxis, title: 'mm', rangemode: 'tozero' }},
        legend: {{ orientation: 'h', y: 1.16, x: 0, font: {{ size: 10 }} }}
      }}, cfg);
    }}
    plotRain('chart-wx-br', {json.dumps(wx_br)});
    plotRain('chart-wx-in', {json.dumps(wx_in)});
    plotRain('chart-wx-th', {json.dumps(wx_th)});

    // 3. Ethanol parity & SB*BRL
    Plotly.newPlot('chart-parity', [
      {{ x: {json.dumps(parity_dates)}, y: {json.dumps(sb_rb_series)}, type: 'scatter', mode: 'lines', name: 'SB/RBOB Ratio', line: {{ color: '#22c55e', width: 2 }} }},
      {{ x: {json.dumps(parity_dates)}, y: {json.dumps(sb_brl_series)}, type: 'scatter', mode: 'lines', name: 'SB × USD/BRL', yaxis: 'y2', line: {{ color: '#f59e0b', width: 1.8 }} }},
    ], {{
      ...baseLayout, height: 290, margin: {{ l: 54, r: 54, t: 28, b: 36 }},
      yaxis: {{ ...baseLayout.yaxis, title: 'SB/RB' }},
      yaxis2: {{ overlaying: 'y', side: 'right', title: 'BRL', showgrid: false, tickfont: {{ color: '#f59e0b' }} }}
    }}, cfg);

    // 4. Equity Curves: Clean 3 Lines (Model_A Live, ENS_ABC Premium, Buy & Hold SB)
    Plotly.newPlot('chart-eq', [
      {{ x: {json.dumps(eq_dates)}, y: {json.dumps(eq_mix)}, type: 'scatter', mode: 'lines', name: 'Model_A (Live, +IN/TH)', line: {{ color: '#38bdf8', width: 2.2 }} }},
      {{ x: {json.dumps(eq_dates)}, y: {json.dumps(eq_ens)}, type: 'scatter', mode: 'lines', name: 'ENS_ABC (Premium: BR+IN+TH+COT)', line: {{ color: '#a78bfa', width: 2.2 }} }},
      {{ x: {json.dumps(eq_dates)}, y: {json.dumps(eq_bh)}, type: 'scatter', mode: 'lines', name: 'Buy & Hold SB', line: {{ color: '#8b9bb0', width: 1.6, dash: 'dash' }} }},
    ], {{ ...baseLayout, height: 260, yaxis: {{ ...baseLayout.yaxis, title: 'Equity ($)', tickprefix: '$', tickformat: ',.0f' }} }}, cfg);

    // 4b. Cumulative Outperformance Spread (MIX Ridge - Buy & Hold SB)
    Plotly.newPlot('chart-spread', [
      {{ x: {json.dumps(eq_dates)}, y: {json.dumps(eq_spread)}, type: 'scatter', mode: 'lines', name: 'Spread (MIX Ridge − B&H)', fill: 'tozeroy', fillcolor: 'rgba(56,189,248,0.14)', line: {{ color: '#38bdf8', width: 1.8 }} }},
    ], {{
      ...baseLayout, height: 185, margin: {{ l: 54, r: 24, t: 18, b: 30 }},
      yaxis: {{ ...baseLayout.yaxis, title: 'Spread ($)', tickprefix: '$', tickformat: ',.0f', zeroline: true, zerolinecolor: '#64748b' }}
    }}, cfg);

    // 5. Full-width readable Ridge weights
    Plotly.newPlot('chart-weights', [{{
      type: 'bar', orientation: 'h',
      y: {json.dumps(coef_labels)},
      x: {json.dumps(coef_vals)},
      marker: {{ color: {json.dumps(coef_colors)} }},
      hovertemplate: '%{{y}}: %{{x:+.1f}} bps per +1σ<extra></extra>'
    }}], {{
      ...baseLayout, height: 280,
      margin: {{ l: 230, r: 30, t: 16, b: 40 }},
      xaxis: {{ ...baseLayout.xaxis, title: 'Expected 20d Return Impact (bps per +1σ)', zeroline: true, zerolinecolor: '#64748b' }}
    }}, cfg);
  </script>
</body>
</html>
"""
    DASHBOARD_HTML.write_text(page_html, encoding="utf-8")
    print(f"[dashboard] Built clean MIX Ridge vs B&H desk -> {DASHBOARD_HTML} ({len(page_html):,} bytes)")


def main() -> None:
    build_dashboard()


if __name__ == "__main__":
    main()
