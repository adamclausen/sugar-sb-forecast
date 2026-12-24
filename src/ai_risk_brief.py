"""Daily GREEN / AMBER / RED qualitative risk brief using Gemini Flash (w/ deterministic fallback).

Auto-discovers the best available Flash model via /v1beta/models (preferring gemini-3.5-flash)
when GEMINI_API_KEY is present. Falls back cleanly to a rule-based brief when absent.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
import pandas as pd
import requests

from config import (
    FEATURES_PARQUET,
    NEWS_PARQUET,
    REPORTS_DIR,
    RISK_BRIEF_JSON,
    SIGNALS_LOG_CSV,
)

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"


def _discover_flash_model(api_key: str) -> str | None:
    try:
        r = requests.get(f"{GEMINI_BASE}/models", params={"key": api_key}, timeout=15)
        r.raise_for_status()
        models = r.json().get("models", [])
    except Exception:
        return None

    names = [
        m.get("name", "").replace("models/", "")
        for m in models
        if "generateContent" in m.get("supportedGenerationMethods", [])
    ]
    for preferred in ("gemini-3.5-flash", "gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash"):
        if preferred in names:
            return preferred
    for n in names:
        if "flash" in n.lower():
            return n
    return names[0] if names else None


def _rule_based_brief(latest: pd.Series, headlines: list[str], tail_prob: float) -> dict:
    sb_rvol = float(latest.get("sb_rvol_20d", 0.015) or 0.015)
    sb_ret_1d = float(latest.get("sb_ret_1d", 0.0) or 0.0)
    usdbrl_5d = float(latest.get("usdbrl_ret_5d", 0.0) or 0.0)
    rb_5d = float(latest.get("rb_ret_5d", 0.0) or 0.0)
    br_rain = latest.get("wx_brazil_cs_precip_30d_anom", 0.0)
    br_rain = float(br_rain) if pd.notna(br_rain) else 0.0

    # Check headlines for policy/supply shocks
    hl_text = " ".join(headlines).lower()
    risk_keywords = ["ban", "quota", "halt", "drought", "frost", "flood", "strike", "surge", "plunge", "default"]
    hits = [kw for kw in risk_keywords if kw in hl_text]

    score = 0
    drivers = []
    if tail_prob >= 0.75:
        score += 2
        drivers.append(f"Elevated model tail-move risk ({tail_prob * 100:.0f}%).")
    elif tail_prob >= 0.55:
        score += 1
        drivers.append(f"Moderate tail-move probability ({tail_prob * 100:.0f}%).")

    if abs(sb_ret_1d) > 2.0 * sb_rvol:
        score += 2
        drivers.append(f"Outsized 1-day SB move ({sb_ret_1d * 10_000:+.0f} bps vs 20d σ={sb_rvol * 10_000:.0f} bps).")
    if abs(br_rain) > 80:
        score += 1
        label = "excessive rain (harvest delay risk)" if br_rain > 0 else "dryness deficit (yield risk)"
        drivers.append(f"Brazil CS 30d rainfall anomaly {br_rain:+.0f} mm — {label}.")
    if abs(usdbrl_5d) > 0.03:
        score += 1
        drivers.append(f"Sharp 5d USD/BRL swing ({usdbrl_5d * 100:+.1f}%), shifting Brazilian mill export incentives.")
    if abs(rb_5d) > 0.06:
        score += 1
        drivers.append(f"Strong 5d RBOB move ({rb_5d * 100:+.1f}%), repricing hydrous ethanol parity.")
    if len(hits) >= 2:
        score += 1
        drivers.append(f"Headline catalysts flagged: {', '.join(hits[:4])}.")

    if score >= 3:
        status = "RED"
        summary = "Elevated gap & policy/weather headline risk. Exercise tight discipline on overnight SB exposure."
    elif score >= 1:
        status = "AMBER"
        summary = "Moderate cross-asset or weather risk active. Monitor ethanol parity and Brazil CS moisture updates."
    else:
        status = "GREEN"
        summary = "Calm regime with contained volatility and no major headline shock detected across key origins."

    if not drivers:
        drivers.append("Realized volatility, FX, energy parity, and rainfall anomalies remain within normal bands.")

    return {
        "status": status,
        "headline": summary,
        "drivers": drivers[:4],
        "source": "rule_based_fallback",
        "model_used": None,
        "top_headlines": headlines[:5],
    }


def _call_gemini(api_key: str, model: str, context_prompt: str) -> dict | None:
    url = f"{GEMINI_BASE}/models/{model}:generateContent"
    payload = {
        "contents": [{"parts": [{"text": context_prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
        },
    }
    try:
        r = requests.post(url, params={"key": api_key}, json=payload, timeout=30)
        r.raise_for_status()
        text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(text)
        status = str(parsed.get("status", "AMBER")).upper()
        if status not in ("GREEN", "AMBER", "RED"):
            status = "AMBER"
        return {
            "status": status,
            "headline": str(parsed.get("headline", "")).strip(),
            "drivers": [str(x) for x in parsed.get("drivers", [])][:4],
            "source": "gemini_api",
            "model_used": model,
        }
    except Exception as exc:
        print(f"[risk_brief] Gemini API failed ({exc}); using rule-based fallback.")
        return None


def generate_risk_brief() -> dict:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(FEATURES_PARQUET)
    latest = df.sort_values("date").iloc[-1]

    headlines: list[str] = []
    if NEWS_PARQUET.exists():
        ndf = pd.read_parquet(NEWS_PARQUET)
        if not ndf.empty and "title" in ndf.columns:
            headlines = ndf["title"].head(12).astype(str).tolist()

    tail_prob = 0.0
    if SIGNALS_LOG_CSV.exists():
        sdf = pd.read_csv(SIGNALS_LOG_CSV)
        if not sdf.empty:
            tail_prob = float(sdf["tail_prob"].iloc[-1])

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    brief = None
    if api_key:
        model = _discover_flash_model(api_key)
        if model:
            prompt = (
                "You are an institutional commodities risk desk analyst covering ICE Sugar No. 11 (SB=F). "
                "Respond strictly as JSON with keys: status ('GREEN'|'AMBER'|'RED'), headline (1 concise sentence), "
                "drivers (array of 3 concise bullet strings).\n\n"
                f"Latest date: {pd.Timestamp(latest['date']).date()}\n"
                f"SB close: {latest['sb_close']:.2f} c/lb (1d: {latest['sb_ret_1d']*100:+.2f}%, 5d: {latest['sb_ret_5d']*100:+.2f}%)\n"
                f"RBOB 5d: {latest['rb_ret_5d']*100:+.2f}%, Brent 5d: {latest['bz_ret_5d']*100:+.2f}%, USD/BRL 5d: {latest['usdbrl_ret_5d']*100:+.2f}%\n"
                f"Model tail-move probability: {tail_prob*100:.1f}%\n"
                f"Brazil CS 30d rainfall anomaly: {latest.get('wx_brazil_cs_precip_30d_anom', 'n/a')} mm\n"
                f"Recent headlines:\n- " + "\n- ".join(headlines[:8])
            )
            brief = _call_gemini(api_key, model, prompt)
            if brief is not None:
                brief["top_headlines"] = headlines[:5]

    if brief is None:
        brief = _rule_based_brief(latest, headlines, tail_prob)

    brief["as_of_date"] = str(pd.Timestamp(latest["date"]).date())
    brief["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    with open(RISK_BRIEF_JSON, "w") as fh:
        json.dump(brief, fh, indent=2)
    print(f"[risk_brief] Status={brief['status']} ({brief['source']}) — {brief['headline']}")
    return brief


def main() -> None:
    generate_risk_brief()


if __name__ == "__main__":
    main()
