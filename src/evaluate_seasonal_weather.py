"""Test season-aware Brazil CS, India, and Thailand weather stress in MIX Ridge (5d+20d, 10d Hold).

Strictly uses the exact same embargoed expanding-window walk-forward CV and $37.40 round-turn friction.
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import DOLLAR_PER_CENT, FEATURES_PARQUET, INITIAL_EQUITY, REPORTS_DIR, TOTAL_FRICTION_RT_USD

BASE_7 = [
    "sb_ret_5d", "sb_ret_20d", "rb_ret_5d", "rb_ret_20d",
    "bz_ret_5d", "usdbrl_ret_5d", "sb_rb_ratio_zscore_60d",
]

VARIANTS = {
    "Base (Price+Energy+FX)": BASE_7,
    "+ Brazil Seasonal": BASE_7 + ["wx_br_stress"],
    "+ India Seasonal": BASE_7 + ["wx_in_stress"],
    "+ Thailand Seasonal": BASE_7 + ["wx_th_stress"],
    "+ All 3 (BR+IN+TH)": BASE_7 + ["wx_br_stress", "wx_in_stress", "wx_th_stress"],
    "+ All 6 Split Phases": BASE_7 + [
        "wx_br_harvest_wet", "wx_br_grow_dry",
        "wx_in_monsoon_dry", "wx_in_harvest_wet",
        "wx_th_grow_dry", "wx_th_harvest_wet",
    ],
}


def _make_ridge(alpha: float = 500.0) -> Pipeline:
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("reg", Ridge(alpha=alpha)),
    ])


def _apply_hold(sig: np.ndarray, hold_days: int = 10, dz: float = 0.25) -> np.ndarray:
    pos = np.zeros(len(sig), dtype=int)
    curr = 0
    for i, s in enumerate(sig):
        if i % hold_days == 0:
            curr = 1 if s > dz else (-1 if s < -dz else 0)
        pos[i] = curr
    return pos


def _eval(d_cent: np.ndarray, pos: np.ndarray) -> dict:
    prev = np.concatenate([[0], pos[:-1]])
    turns = np.abs(pos - prev) / 2.0
    fric = float(np.sum(turns * TOTAL_FRICTION_RT_USD))
    pnl = pos * d_cent * DOLLAR_PER_CENT - turns * TOTAL_FRICTION_RT_USD
    gross = float(np.sum(pnl) + fric)
    net = float(np.sum(pnl))
    dret = pnl / INITIAL_EQUITY
    vol = float(np.std(dret, ddof=1)) if len(dret) > 1 else 0.0
    sharpe = float((np.mean(dret) / vol) * np.sqrt(252)) if vol > 1e-12 else 0.0
    eq = INITIAL_EQUITY + np.cumsum(pnl)
    peak = np.maximum.accumulate(np.concatenate([[INITIAL_EQUITY], eq]))[1:]
    max_dd = float(np.min(eq - peak))
    return {
        "net_pnl": round(net, 2),
        "gross_pnl": round(gross, 2),
        "friction": round(fric, 2),
        "round_turns": round(float(turns.sum()), 1),
        "sharpe": round(sharpe, 3),
        "max_dd": round(max_dd, 2),
    }


def main() -> None:
    df = pd.read_parquet(FEATURES_PARQUET)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df.sort_values("date").reset_index(drop=True)
    eval_df = df.dropna(subset=["sb_ret_60d", "sb_rvol_20d", "delta_cent_fwd_1d"]).reset_index(drop=True)
    min_train, refit = 504, 63

    # Print seasonal weather ICs first
    print("=== Seasonal Weather Stress Correlations (IC) with Forward SB Returns ===")
    for col in ["wx_br_stress", "wx_in_stress", "wx_th_stress", "wx_br_harvest_wet", "wx_br_grow_dry", "wx_in_monsoon_dry", "wx_in_harvest_wet", "wx_th_grow_dry", "wx_th_harvest_wet"]:
        c5 = eval_df[col].corr(eval_df["r_fwd_5d"])
        c20 = eval_df[col].corr(eval_df["r_fwd_20d"])
        print(f"  {col:22s} | 5d IC={c5:+.4f} | 20d IC={c20:+.4f}")

    results = []
    d_cent_oos = None
    print("\n=== Embargoed Walk-Forward: MIX Ridge (5d+20d, 10d Hold) + Seasonal Weather ===")
    print(f"{'Variant':24s} | {'5d IC':>7s} | {'20d IC':>7s} | {'RT':>4s} | {'Gross':>9s} | {'Net P&L':>9s} | {'Sharpe':>6s} | {'MaxDD':>9s}")
    print("-" * 98)

    for name, cols in VARIANTS.items():
        rows = []
        for s in range(min_train, len(eval_df), refit):
            e = min(s + refit, len(eval_df))
            test = eval_df.iloc[s:e]
            t5 = eval_df.iloc[: max(0, s - 5)].dropna(subset=["r_fwd_5d"])
            t20 = eval_df.iloc[: max(0, s - 20)].dropna(subset=["r_fwd_20d"])
            m5 = _make_ridge().fit(t5[cols], t5["r_fwd_5d"].to_numpy(dtype=float))
            m20 = _make_ridge().fit(t20[cols], t20["r_fwd_20d"].to_numpy(dtype=float))
            p5 = m5.predict(test[cols])
            p20 = m20.predict(test[cols])
            for j in range(len(test)):
                r = test.iloc[j]
                rows.append({
                    "date": r["date"],
                    "d1": float(r["delta_cent_fwd_1d"]),
                    "r5": float(r["r_fwd_5d"]) if pd.notna(r["r_fwd_5d"]) else np.nan,
                    "r20": float(r["r_fwd_20d"]) if pd.notna(r["r_fwd_20d"]) else np.nan,
                    "p5": float(p5[j]),
                    "p20": float(p20[j]),
                })
        wf = pd.DataFrame(rows)
        if d_cent_oos is None:
            d_cent_oos = wf["d1"].to_numpy()
        z5 = ((wf["p5"] - wf["p5"].expanding(20).mean().shift(1).fillna(0.0)) / wf["p5"].expanding(20).std().shift(1).replace(0, np.nan).fillna(1.0)).clip(-3, 3)
        z20 = ((wf["p20"] - wf["p20"].expanding(20).mean().shift(1).fillna(0.0)) / wf["p20"].expanding(20).std().shift(1).replace(0, np.nan).fillna(1.0)).clip(-3, 3)
        blend = (0.4 * z5 + 0.6 * z20).to_numpy()
        pos = _apply_hold(blend, hold_days=10, dz=0.25)
        met = _eval(wf["d1"].to_numpy(), pos)
        ic5 = float(wf["p5"].corr(wf["r5"]))
        ic20 = float(wf["p20"].corr(wf["r20"]))
        met.update({"variant": name, "n_features": len(cols), "ic_5d": round(ic5, 4), "ic_20d": round(ic20, 4)})
        results.append(met)
        print(
            f"{name:24s} | {ic5:+7.4f} | {ic20:+7.4f} | {met['round_turns']:4.0f} | "
            f"${met['gross_pnl']:+8,.0f} | ${met['net_pnl']:+8,.0f} | {met['sharpe']:+6.2f} | ${met['max_dd']:+8,.0f}"
        )

    bh = _eval(d_cent_oos, np.ones(len(d_cent_oos), dtype=int))
    bh.update({"variant": "Buy & Hold SB", "n_features": 0, "ic_5d": None, "ic_20d": None})
    results.append(bh)
    print(f"{'Buy & Hold SB':24s} |    —    |    —    | {bh['round_turns']:4.0f} | ${bh['gross_pnl']:+8,.0f} | ${bh['net_pnl']:+8,.0f} | {bh['sharpe']:+6.2f} | ${bh['max_dd']:+8,.0f}")

    out = REPORTS_DIR / "seasonal_weather_ablation.json"
    with open(out, "w") as fh:
        json.dump({"results": results}, fh, indent=2)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
