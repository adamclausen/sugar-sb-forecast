"""Experiment: Test root-zone soil moisture & ET0 heat/evaporation stress vs frozen Model_A (Live_9).

Enforces the hard Promotion Gate:
  - Strict embargoed expanding-window walk-forward CV (2019-03-27 -> 2026-12-22)
  - Dynamic half-turn friction ($18.70 open/close, $0 hold, $37.40 flip)
  - Reports BOTH full OOS AND excluding the single best calendar month (regime concentration check)
  - Only recommends promotion if candidate beats Champion on BOTH Net P&L and Sharpe (or Calmar efficiency hurdle)
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import DOLLAR_PER_CENT, FEATURES_PARQUET, INITIAL_EQUITY, REPORTS_DIR, TOTAL_FRICTION_RT_USD

EXP_DIR = REPORTS_DIR / "experiments"

LIVE_9 = [
    "sb_ret_5d", "sb_ret_20d", "rb_ret_5d", "rb_ret_20d",
    "bz_ret_5d", "usdbrl_ret_5d", "sb_rb_ratio_zscore_60d",
    "wx_in_stress", "wx_th_grow_dry",
]


def _make_ridge(alpha: float = 500.0) -> Pipeline:
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("reg", Ridge(alpha=alpha)),
    ])


def _zscore(s: pd.Series, w: int = 90) -> pd.Series:
    mu = s.rolling(w, min_periods=20).mean()
    sd = s.rolling(w, min_periods=20).std().replace(0, np.nan)
    return (s - mu) / sd


def _eval_hold(dates: np.ndarray, d1: np.ndarray, b: np.ndarray, hold_days: int = 20, dz: float = 0.25) -> dict:
    pos = np.zeros(len(b), dtype=int)
    c = 0
    for i, x in enumerate(b):
        if i % hold_days == 0:
            c = 1 if x > dz else (-1 if x < -dz else 0)
        pos[i] = c
    prev = np.concatenate([[0], pos[:-1]])
    turns = np.abs(pos - prev) / 2.0
    pnl = pos * d1 * DOLLAR_PER_CENT - turns * TOTAL_FRICTION_RT_USD
    eq = INITIAL_EQUITY + np.cumsum(pnl)
    peak = np.maximum.accumulate(np.concatenate([[INITIAL_EQUITY], eq]))[1:]
    max_dd = float(np.min(eq - peak))
    net = float(pnl.sum())
    sd = float(np.std(pnl / INITIAL_EQUITY, ddof=1))
    sharpe = float((np.mean(pnl / INITIAL_EQUITY) / sd) * np.sqrt(252)) if sd > 1e-12 else 0.0
    years = max(len(pnl) / 252.0, 0.1)
    ann_ret = (net / INITIAL_EQUITY) / years
    calmar = float(ann_ret / (abs(max_dd) / INITIAL_EQUITY)) if max_dd < 0 else 0.0

    # Regime concentration check: exclude single best calendar month
    mdf = pd.DataFrame({"ym": pd.to_datetime(dates).strftime("%Y-%m"), "pnl": pnl})
    monthly = mdf.groupby("ym")["pnl"].sum()
    best_month = str(monthly.idxmax())
    best_month_pnl = float(monthly.max())
    ex_best_pnl = float(net - best_month_pnl)

    return {
        "net_pnl": round(net, 2),
        "sharpe": round(sharpe, 3),
        "max_dd": round(max_dd, 2),
        "calmar": round(calmar, 3),
        "rt": round(float(turns.sum()), 1),
        "best_month": best_month,
        "best_month_pnl": round(best_month_pnl, 2),
        "net_excl_best_month": round(ex_best_pnl, 2),
    }


def main() -> None:
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(FEATURES_PARQUET)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df.sort_values("date").reset_index(drop=True)
    mo = df["date"].dt.month

    # Build soil moisture deficit & ET0 heat/evaporation stress (strictly signed: + = bullish supply stress)
    # Only active during each region's growing season!
    df["wx_br_soil_deficit"] = np.where(mo.isin([12, 1, 2, 3]), np.maximum(0.0, -_zscore(df["wx_brazil_cs_soil_7d"]).fillna(0.0)), 0.0)
    df["wx_in_soil_deficit"] = np.where(mo.isin([6, 7, 8, 9]), np.maximum(0.0, -_zscore(df["wx_india_soil_7d"]).fillna(0.0)) if "wx_india_soil_7d" in df.columns else 0.0, 0.0)
    df["wx_th_soil_deficit"] = np.where(mo.isin([5, 6, 7, 8, 9, 10]), np.maximum(0.0, -_zscore(df["wx_thailand_soil_7d"]).fillna(0.0)) if "wx_thailand_soil_7d" in df.columns else 0.0, 0.0)
    df["wx_br_et0_stress"] = np.where(mo.isin([12, 1, 2, 3]), np.maximum(0.0, _zscore(df["wx_brazil_cs_et0_7d"]).fillna(0.0)), 0.0)

    # Check which soil/ET0 columns exist in features_daily.parquet
    avail = [c for c in ["wx_brazil_cs_soil_7d", "wx_brazil_cs_et0_7d", "wx_india_soil_7d", "wx_thailand_soil_7d"] if c in df.columns]
    print(f"[soil_et0] Available raw columns: {avail}")

    eval_df = df.dropna(subset=["sb_ret_60d", "sb_rvol_20d", "delta_cent_fwd_1d"]).reset_index(drop=True)

    print("=== Standalone ICs (Soil Moisture Deficit & ET0 Heat Stress) ===")
    for c in ["wx_br_soil_deficit", "wx_br_et0_stress"]:
        print(f"  {c:22s} | 5d IC={eval_df[c].corr(eval_df['r_fwd_5d']):+.4f} | 20d IC={eval_df[c].corr(eval_df['r_fwd_20d']):+.4f}")

    # Direct soil moisture/ET0 from raw archive for India & Thailand too!
    wh = pd.read_parquet(FEATURES_PARQUET.parent.parent / "raw" / "weather" / "weather_daily.parquet")
    wh["date"] = pd.to_datetime(wh["date"]).dt.normalize()
    for reg, grow_mos, prefix in [("india", [6, 7, 8, 9], "in"), ("thailand", [5, 6, 7, 8, 9, 10], "th")]:
        rg = wh.loc[wh["region"] == reg].groupby("date", as_index=False)[["soil_moisture_0_to_7cm_mean", "et0_fao_evapotranspiration"]].mean().sort_values("date")
        rg["avail_date"] = (rg["date"] + pd.Timedelta(days=1)).astype("datetime64[ns]")
        rg[f"{prefix}_soil_7d"] = rg["soil_moisture_0_to_7cm_mean"].rolling(7, min_periods=3).mean()
        rg[f"{prefix}_et0_7d"] = rg["et0_fao_evapotranspiration"].rolling(7, min_periods=3).sum()
        eval_df["date_ns"] = eval_df["date"].astype("datetime64[ns]")
        eval_df = pd.merge_asof(
            eval_df.sort_values("date_ns"),
            rg[["avail_date", f"{prefix}_soil_7d", f"{prefix}_et0_7d"]].sort_values("avail_date"),
            left_on="date_ns", right_on="avail_date", direction="backward", tolerance=pd.Timedelta(days=10)
        ).drop(columns=["avail_date", "date_ns"])
        mo_e = eval_df["date"].dt.month
        eval_df[f"wx_{prefix}_soil_def"] = np.where(mo_e.isin(grow_mos), np.maximum(0.0, -_zscore(eval_df[f"{prefix}_soil_7d"]).fillna(0.0)), 0.0)
        eval_df[f"wx_{prefix}_et0_hi"] = np.where(mo_e.isin(grow_mos), np.maximum(0.0, _zscore(eval_df[f"{prefix}_et0_7d"]).fillna(0.0)), 0.0)
        print(f"  wx_{prefix}_soil_def       | 5d IC={eval_df[f'wx_{prefix}_soil_def'].corr(eval_df['r_fwd_5d']):+.4f} | 20d IC={eval_df[f'wx_{prefix}_soil_def'].corr(eval_df['r_fwd_20d']):+.4f}")
        print(f"  wx_{prefix}_et0_hi         | 5d IC={eval_df[f'wx_{prefix}_et0_hi'].corr(eval_df['r_fwd_5d']):+.4f} | 20d IC={eval_df[f'wx_{prefix}_et0_hi'].corr(eval_df['r_fwd_20d']):+.4f}")

    variants = {
        "Live_9 (Frozen Champion)": LIVE_9,
        "+ BR Soil Deficit": LIVE_9 + ["wx_br_soil_deficit"],
        "+ BR ET0 Heat Stress": LIVE_9 + ["wx_br_et0_stress"],
        "+ IN Soil Deficit": LIVE_9 + ["wx_in_soil_def"],
        "+ IN ET0 Heat Stress": LIVE_9 + ["wx_in_et0_hi"],
        "+ TH Soil Deficit": LIVE_9 + ["wx_th_soil_def"],
        "+ TH ET0 Heat Stress": LIVE_9 + ["wx_th_et0_hi"],
        "+ All Soil Deficits (BR/IN/TH)": LIVE_9 + ["wx_br_soil_deficit", "wx_in_soil_def", "wx_th_soil_def"],
        "+ All ET0 Heat (BR/IN/TH)": LIVE_9 + ["wx_br_et0_stress", "wx_in_et0_hi", "wx_th_et0_hi"],
    }

    print("\n=== Embargoed Walk-Forward (20d Hold, +-0.25 z) + Best-Month Exclusion ===")
    results = []
    champ_m = None
    for name, cols in variants.items():
        rows = []
        for s in range(504, len(eval_df), 63):
            e = min(s + 63, len(eval_df))
            test = eval_df.iloc[s:e]
            t5 = eval_df.iloc[: max(0, s - 5)].dropna(subset=["r_fwd_5d"])
            t20 = eval_df.iloc[: max(0, s - 20)].dropna(subset=["r_fwd_20d"])
            p5 = _make_ridge().fit(t5[cols], t5["r_fwd_5d"].to_numpy()).predict(test[cols])
            p20 = _make_ridge().fit(t20[cols], t20["r_fwd_20d"].to_numpy()).predict(test[cols])
            for j in range(len(test)):
                r = test.iloc[j]
                rows.append((r["date"], r["delta_cent_fwd_1d"], r["r_fwd_5d"], r["r_fwd_20d"], p5[j], p20[j]))
        wf = pd.DataFrame(rows, columns=["date", "d1", "r5", "r20", "p5", "p20"])
        z5 = ((wf["p5"] - wf["p5"].expanding(20).mean().shift(1).fillna(0)) / wf["p5"].expanding(20).std().shift(1).replace(0, np.nan).fillna(1)).clip(-3, 3)
        z20 = ((wf["p20"] - wf["p20"].expanding(20).mean().shift(1).fillna(0)) / wf["p20"].expanding(20).std().shift(1).replace(0, np.nan).fillna(1)).clip(-3, 3)
        b = (0.4 * z5 + 0.6 * z20).to_numpy()
        met = _eval_hold(wf["date"].to_numpy(), wf["d1"].to_numpy(), b, hold_days=20, dz=0.25)
        ic5, ic20 = float(wf["p5"].corr(wf["r5"])), float(wf["p20"].corr(wf["r20"]))
        if champ_m is None:
            champ_m = met
            gate = "CHAMPION"
        else:
            passed = (met["net_pnl"] > champ_m["net_pnl"]) and (met["sharpe"] > champ_m["sharpe"]) and (met["net_excl_best_month"] > champ_m["net_excl_best_month"])
            gate = "PASS" if passed else "REJECT"
        rec = {
            "variant": name,
            "n_features": len(cols),
            "ic_5d": round(ic5, 4),
            "ic_20d": round(ic20, 4),
            **met,
            "promotion_gate": gate,
        }
        results.append(rec)
        print(
            f"{name:31s} | 20dIC={ic20:+.4f} | Net=${met['net_pnl']:+8,.0f} | ExBest=${met['net_excl_best_month']:+8,.0f} | "
            f"Sh={met['sharpe']:+.2f} | Cal={met['calmar']:+.2f} | DD=${met['max_dd']:+8,.0f} | {gate}"
        )

    payload = {
        "id": "soil_moisture_et0",
        "title": "Root-Zone Soil Moisture & ET0 Heat Stress",
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "hypothesis": "Dry soil moisture and high evapotranspiration (ET0) during each origin's growing season lead rainfall headlines and hurt cane sugar content (ATR).",
        "status": "PROMOTED" if any(r["promotion_gate"] == "PASS" for r in results) else "REJECTED",
        "champion_net_pnl": champ_m["net_pnl"],
        "champion_sharpe": champ_m["sharpe"],
        "results": results,
    }
    out = EXP_DIR / "soil_moisture_et0.json"
    with open(out, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"\nSaved experiment -> {out} (status={payload['status']})")


if __name__ == "__main__":
    main()
