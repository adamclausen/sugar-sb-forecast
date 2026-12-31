"""Daily multi-horizon (5d + 20d) Ridge signal generator for ICE Sugar No. 11 (SB=F).

Logs next-day live signals for Champion (Model_A) and Challenger (ENS_ABC) using the
blended 5d + 20d standardized expected return with a 0.25 z-score conviction deadzone.
Strictly validates `before_cutoff` against target_date 1:00 PM ET settlement.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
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
    while nxt.day_of_week >= 5:
        nxt += pd.Timedelta(days=1)
    return nxt


def _compute_before_cutoff(target_date: pd.Timestamp) -> tuple[bool, str]:
    now_et = datetime.now(ET)
    cutoff_dt = datetime(target_date.year, target_date.month, target_date.day, 13, 0, 0, tzinfo=ET)
    return bool(now_et < cutoff_dt), now_et.isoformat()


def _fmt_bps(val: float) -> str:
    if pd.isna(val):
        return "n/a"
    return f"{val * 10_000.0:+.0f} bps"


def _ens_vol_cap_qty(blend_z: float, sb_close: float, rvol_20d: float, target_ann_vol: float = 0.10, equity: float = 100_000.0, vol_trim_ann: float = 0.40) -> int:
    """Conviction + Vol-Cap sizing (1-4 contracts) with >40% ann-vol spike trim to 1 ct for ENS_ABC."""
    rvol = max(float(rvol_20d), 0.005)
    if rvol * np.sqrt(252.0) > vol_trim_ann:
        return 1
    one_ct_ann_vol = float(sb_close) * DOLLAR_PER_CENT * rvol * np.sqrt(252.0)
    base_q = int(np.clip(np.floor((equity * target_ann_vol) / max(one_ct_ann_vol, 500.0)), 1, 4))
    az = abs(float(blend_z))
    mult = 0.5 if az <= 0.6 else (1.0 if az <= 1.1 else 1.25)
    return int(np.clip(round(base_q * mult), 1, 4))


def _build_rationale(model_name: str, row: pd.Series, pos: int, p5_bps: float, p20_bps: float, blend_z: float) -> str:
    qty = abs(int(pos))
    dir_lbl = f"LONG {qty} SB" if pos > 0 else (f"SHORT {qty} SB" if pos < 0 else "FLAT (Cash)")
    parts = [
        f"SB 5d {_fmt_bps(row.get('sb_ret_5d', np.nan))}",
        f"SB 20d {_fmt_bps(row.get('sb_ret_20d', np.nan))}",
        f"RBOB 5d {_fmt_bps(row.get('rb_ret_5d', np.nan))}",
        f"Brent 5d {_fmt_bps(row.get('bz_ret_5d', np.nan))}",
        f"USD/BRL 5d {_fmt_bps(row.get('usdbrl_ret_5d', np.nan))}",
        f"SB/RB z60={row.get('sb_rb_ratio_zscore_60d', 0.0):+.2f}" if pd.notna(row.get("sb_rb_ratio_zscore_60d")) else "SB/RB z60=n/a",
        f"IN stress={row.get('wx_in_stress', 0.0):.0f}mm",
        f"TH grow dry={row.get('wx_th_grow_dry', 0.0):.0f}mm",
    ]
    if model_name in ("Model_B", "ENS_ABC"):
        br_s = row.get("wx_br_stress", np.nan)
        if pd.notna(br_s):
            parts.append(f"Brazil CS stress={br_s:.0f}mm")
    if model_name in ("Model_C", "ENS_ABC"):
        mm_pct = row.get("cot_mm_net_pct_oi", np.nan)
        pct = row.get("cot_mm_pct_oi_pctile_52w", np.nan)
        if pd.notna(mm_pct) and pd.notna(pct):
            parts.append(f"COT MM {mm_pct*100:+.1f}% OI ({pct*100:.0f}th 52w)")

    driver_str = "; ".join(parts)
    if pos == 0:
        return (
            f"{dir_lbl} — Blend z={blend_z:+.2f} inside ±0.25 deadzone "
            f"(5d={p5_bps:+.0f} bps, 20d={p20_bps:+.0f} bps). Inputs: {driver_str}."
        )
    return (
        f"{dir_lbl} (20d hold) — Blend z={blend_z:+.2f} "
        f"(5d={p5_bps:+.0f} bps, 20d={p20_bps:+.0f} bps). Inputs: {driver_str}."
    )


def generate_daily_signals(deadzone: float = 0.25, reset_log: bool = False) -> pd.DataFrame:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(FEATURES_PARQUET)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df.sort_values("date").reset_index(drop=True)

    meta_path = MODELS_DIR / "metadata.json"
    with open(meta_path) as fh:
        meta = json.load(fh)
    blend_stats = meta.get("blend_stats", {})

    latest = df.iloc[[-1]].copy()
    latest_row = latest.iloc[0]
    signal_date = pd.Timestamp(latest_row["date"]).normalize()
    target_date = _next_business_day(signal_date)
    sb_close = float(latest_row["sb_close"])
    before_cutoff, logged_et = _compute_before_cutoff(target_date)

    new_rows = []
    role_map = {
        "Model_A": "Live Champion",
        "ENS_ABC": "Premium (Shadow)",
    }
    for mname in ["Model_A", "ENS_ABC"]:
        b5 = joblib.load(MODELS_DIR / f"{mname}_5d.joblib")
        b20 = joblib.load(MODELS_DIR / f"{mname}_20d.joblib")
        p5 = float(b5["pipeline"].predict(latest[b5["features"]])[0])
        p20 = float(b20["pipeline"].predict(latest[b20["features"]])[0])
        sd5 = float(b5["resid_std"])
        sd20 = float(b20["resid_std"])

        st = blend_stats.get(mname, {"p5_mean": 0.0, "p5_std": 1.0, "p20_mean": 0.0, "p20_std": 1.0})
        z5 = float(np.clip((p5 - st["p5_mean"]) / (st["p5_std"] or 1.0), -3.0, 3.0))
        z20 = float(np.clip((p20 - st["p20_mean"]) / (st["p20_std"] or 1.0), -3.0, 3.0))
        blend_z = 0.4 * z5 + 0.6 * z20

        rvol_20d = float(latest_row.get("sb_rvol_20d", 0.017) or 0.017)
        if abs(blend_z) <= deadzone:
            pos = 0
            sig_lbl = "FLAT"
        else:
            sign = 1 if blend_z > 0 else -1
            if mname == "ENS_ABC":
                qty = _ens_vol_cap_qty(blend_z, sb_close, rvol_20d)
                sig_lbl = f"{'LONG' if sign == 1 else 'SHORT'} {qty}"
            else:
                qty = 1
                sig_lbl = "LONG" if sign == 1 else "SHORT"
            pos = sign * qty

        p5_bps = p5 * 10_000.0
        p20_bps = p20 * 10_000.0
        p10_20d_bps = (p20 - 1.2816 * sd20) * 10_000.0
        p90_20d_bps = (p20 + 1.2816 * sd20) * 10_000.0
        p10_5d_bps = (p5 - 1.2816 * sd5) * 10_000.0
        p90_5d_bps = (p5 + 1.2816 * sd5) * 10_000.0

        new_rows.append({
            "signal_date": signal_date.strftime("%Y-%m-%d"),
            "target_date": target_date.strftime("%Y-%m-%d"),
            "model": mname,
            "role": role_map.get(mname, "Shadow"),
            "sb_ref_close": round(sb_close, 4),
            "position": int(pos),
            "signal_label": sig_lbl,
            "blend_z": round(blend_z, 3),
            "pred_p10_bps": round(p10_5d_bps, 2),
            "pred_p50_bps": round(p5_bps, 2),
            "pred_p90_bps": round(p90_5d_bps, 2),
            "pred_p10_20d_bps": round(p10_20d_bps, 2),
            "pred_p50_20d_bps": round(p20_bps, 2),
            "pred_p90_20d_bps": round(p90_20d_bps, 2),
            "pred_width_bps": round(p90_20d_bps - p10_20d_bps, 2),
            "pred_target_cent": round(sb_close * (1.0 + p20), 4),
            "expected_move_usd": round(sb_close * p20 * DOLLAR_PER_CENT * (pos if pos != 0 else 1), 2),
            "tail_prob": round(float(min(1.0, abs(blend_z) / 3.0)), 4),
            "before_cutoff": bool(before_cutoff),
            "logged_at_et": logged_et,
            "logged_at_utc": datetime.now(timezone.utc).isoformat(),
            "rationale": _build_rationale(mname, latest_row, pos, p5_bps, p20_bps, blend_z),
        })

    new_df = pd.DataFrame(new_rows)
    if SIGNALS_LOG_CSV.exists() and not reset_log:
        existing = pd.read_csv(SIGNALS_LOG_CSV)
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df

    combined = combined.sort_values(["signal_date", "model", "logged_at_utc"]).drop_duplicates(
        subset=["signal_date", "model"], keep="last"
    ).reset_index(drop=True)
    combined.to_csv(SIGNALS_LOG_CSV, index=False)

    print(f"[predict] Logged {len(new_rows)} multi-horizon signals for {signal_date.date()} -> {target_date.date()} (before_cutoff={before_cutoff})")
    for r in new_rows:
        print(
            f"  {r['model']:8s} ({r['role']:10s}): {r['signal_label']:5s} | z={r['blend_z']:+.2f} | "
            f"5d={r['pred_p50_bps']:+.0f} bps [{r['pred_p10_bps']:+.0f}, {r['pred_p90_bps']:+.0f}] | "
            f"20d={r['pred_p50_20d_bps']:+.0f} bps [{r['pred_p10_20d_bps']:+.0f}, {r['pred_p90_20d_bps']:+.0f}]"
        )
    return new_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate multi-horizon (5d + 20d) SB=F Ridge signals.")
    parser.add_argument("--deadzone", type=float, default=0.25)
    parser.add_argument("--reset-log", action="store_true")
    args = parser.parse_args()
    generate_daily_signals(deadzone=args.deadzone, reset_log=args.reset_log)


if __name__ == "__main__":
    main()
