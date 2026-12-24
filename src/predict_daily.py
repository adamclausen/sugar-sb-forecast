"""Daily live signal generator for ICE Sugar No. 11 (SB=F).

Logs next-day (t+1) paper signals for Live Champion (Model_A) and Shadow Challenger (ENS_ABC),
records the strict `before_cutoff` boolean, and builds plain-English trade rationales
showing ONLY features each model actually uses.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import joblib
import numpy as np
import pandas as pd

from config import (
    DOLLAR_PER_CENT,
    FEATURES_PARQUET,
    LIVE_CHALLENGER,
    LIVE_CHAMPION,
    MODELS_DIR,
    REPORTS_DIR,
    SIGNALS_LOG_CSV,
)

ET = ZoneInfo("America/New_York")


def _next_business_day(d: pd.Timestamp) -> pd.Timestamp:
    nxt = d + pd.Timedelta(days=1)
    while nxt.day_of_week >= 5:  # skip Sat/Sun
        nxt += pd.Timedelta(days=1)
    return nxt


def _compute_before_cutoff(signal_date: pd.Timestamp, target_date: pd.Timestamp) -> tuple[bool, str]:
    now_et = datetime.now(ET)
    # Anti-leakage cutoff: prediction for target_date MUST be logged before target_date 1:00 PM ET
    # (or strictly before target_date open/settlement; running after day t close for t+1 passes).
    cutoff_dt = datetime(
        target_date.year, target_date.month, target_date.day, 13, 0, 0, tzinfo=ET
    )
    return bool(now_et < cutoff_dt), now_et.isoformat()


def _fmt_bps(val: float) -> str:
    if pd.isna(val):
        return "n/a"
    return f"{val * 10_000.0:+.0f} bps"


def _build_rationale(model_name: str, row: pd.Series, pos: int, p50_bps: float, tail_prob: float) -> str:
    """Strictly reference ONLY features that the given model actually consumes."""
    dir_lbl = "LONG 1 SB" if pos == 1 else ("SHORT 1 SB" if pos == -1 else "FLAT (Cash)")
    core_parts = [
        f"SB 5d { _fmt_bps(row.get('sb_ret_5d', np.nan)) }",
        f"RBOB 5d { _fmt_bps(row.get('rb_ret_5d', np.nan)) }",
        f"USD/BRL 5d { _fmt_bps(row.get('usdbrl_ret_5d', np.nan)) }",
        f"SB/RB z60={row.get('sb_rb_ratio_zscore_60d', 0.0):+.2f}" if pd.notna(row.get("sb_rb_ratio_zscore_60d")) else "SB/RB z60=n/a",
        f"Brent 5d { _fmt_bps(row.get('bz_ret_5d', np.nan)) }",
    ]
    parts = list(core_parts)

    if model_name in ("Model_B", "ENS_ABC"):
        br_p = row.get("wx_brazil_cs_precip_30d_anom", np.nan)
        in_p = row.get("wx_india_precip_30d_anom", np.nan)
        if pd.notna(br_p):
            parts.append(f"Brazil CS 30d rain anom {br_p:+.0f}mm")
        if pd.notna(in_p):
            parts.append(f"India 30d rain anom {in_p:+.0f}mm")

    if model_name in ("Model_C", "ENS_ABC"):
        pct = row.get("cot_mm_pct_oi_pctile_52w", np.nan)
        mm_pct = row.get("cot_mm_net_pct_oi", np.nan)
        if pd.notna(pct) and pd.notna(mm_pct):
            parts.append(f"COT MM {mm_pct * 100:+.1f}% OI ({pct * 100:.0f}th 52w pctile)")

    driver_str = "; ".join(parts)
    if pos == 0 and tail_prob > 0.85:
        return f"{dir_lbl} — Tail-risk filter triggered ({tail_prob * 100:.0f}% > 85%). Inputs: {driver_str}."
    if pos == 0:
        return f"{dir_lbl} — Expected move ({p50_bps:+.1f} bps) inside neutral threshold. Inputs: {driver_str}."
    return f"{dir_lbl} — P50 forecast {p50_bps:+.1f} bps (tail {tail_prob * 100:.0f}%). Inputs: {driver_str}."


def _predict_single(bundle: dict, row_df: pd.DataFrame) -> dict[str, float]:
    X = row_df[bundle["features"]]
    p10 = float(bundle["quantiles"]["0.1"].predict(X)[0])
    p50 = float(bundle["quantiles"]["0.5"].predict(X)[0])
    p90 = float(bundle["quantiles"]["0.9"].predict(X)[0])
    p10 = min(p10, p50)
    p90 = max(p90, p50)
    if bundle["tail_model"] is not None:
        tail = float(bundle["tail_model"].predict_proba(X)[0, 1])
    else:
        tail = 0.05
    return {"p10": p10, "p50": p50, "p90": p90, "tail_prob": tail}


def generate_daily_signals(threshold_bps: float = 10.0, tail_cutoff: float = 0.85) -> pd.DataFrame:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(FEATURES_PARQUET)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df.sort_values("date").reset_index(drop=True)

    latest = df.iloc[[-1]].copy()
    latest_row = latest.iloc[0]
    signal_date = pd.Timestamp(latest_row["date"]).normalize()
    target_date = _next_business_day(signal_date)
    sb_close = float(latest_row["sb_close"])
    before_cutoff, logged_et = _compute_before_cutoff(signal_date, target_date)

    base_models = ["Model_A", "Model_B", "Model_C"]
    preds: dict[str, dict[str, float]] = {}
    for mname in base_models:
        bundle = joblib.load(MODELS_DIR / f"{mname}.joblib")
        preds[mname] = _predict_single(bundle, latest)

    preds["ENS_ABC"] = {
        "p10": float(np.mean([preds[m]["p10"] for m in base_models])),
        "p50": float(np.mean([preds[m]["p50"] for m in base_models])),
        "p90": float(np.mean([preds[m]["p90"] for m in base_models])),
        "tail_prob": float(np.mean([preds[m]["tail_prob"] for m in base_models])),
    }

    thr = threshold_bps / 10_000.0
    new_rows = []
    for mname in [LIVE_CHAMPION, LIVE_CHALLENGER]:
        pr = preds[mname]
        pos = 1 if pr["p50"] > thr else (-1 if pr["p50"] < -thr else 0)
        if pr["tail_prob"] > tail_cutoff:
            pos = 0
        p50_bps = pr["p50"] * 10_000.0
        p10_bps = pr["p10"] * 10_000.0
        p90_bps = pr["p90"] * 10_000.0
        exp_cent = sb_close * pr["p50"]
        exp_usd = exp_cent * DOLLAR_PER_CENT * (pos if pos != 0 else 1)

        new_rows.append({
            "signal_date": signal_date.strftime("%Y-%m-%d"),
            "target_date": target_date.strftime("%Y-%m-%d"),
            "model": mname,
            "role": "Champion" if mname == LIVE_CHAMPION else "Challenger",
            "sb_ref_close": round(sb_close, 4),
            "position": int(pos),
            "signal_label": "LONG" if pos == 1 else ("SHORT" if pos == -1 else "FLAT"),
            "pred_p10_bps": round(p10_bps, 2),
            "pred_p50_bps": round(p50_bps, 2),
            "pred_p90_bps": round(p90_bps, 2),
            "pred_width_bps": round(p90_bps - p10_bps, 2),
            "pred_target_cent": round(sb_close + exp_cent, 4),
            "expected_move_usd": round(exp_usd, 2),
            "tail_prob": round(pr["tail_prob"], 4),
            "before_cutoff": bool(before_cutoff),
            "logged_at_et": logged_et,
            "logged_at_utc": datetime.now(timezone.utc).isoformat(),
            "rationale": _build_rationale(mname, latest_row, pos, p50_bps, pr["tail_prob"]),
        })

    new_df = pd.DataFrame(new_rows)
    if SIGNALS_LOG_CSV.exists():
        existing = pd.read_csv(SIGNALS_LOG_CSV)
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df

    combined = combined.sort_values(["signal_date", "model", "logged_at_utc"]).drop_duplicates(
        subset=["signal_date", "model"], keep="last"
    ).reset_index(drop=True)
    combined.to_csv(SIGNALS_LOG_CSV, index=False)

    print(f"[predict] Logged {len(new_rows)} signals for {signal_date.date()} -> target {target_date.date()} (before_cutoff={before_cutoff})")
    for r in new_rows:
        print(f"  {r['model']:8s} ({r['role']:10s}): {r['signal_label']:5s} | P50={r['pred_p50_bps']:+5.1f} bps [{r['pred_p10_bps']:+.1f}, {r['pred_p90_bps']:+.1f}] | tail={r['tail_prob']*100:.1f}%")
    return new_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate next-day SB=F paper signals.")
    parser.add_argument("--threshold-bps", type=float, default=10.0)
    parser.add_argument("--tail-cutoff", type=float, default=0.85)
    args = parser.parse_args()
    generate_daily_signals(threshold_bps=args.threshold_bps, tail_cutoff=args.tail_cutoff)


if __name__ == "__main__":
    main()
