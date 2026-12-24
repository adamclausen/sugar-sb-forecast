"""Honest walk-forward test of TRUE Brazilian Sugar-Ethanol Parity (CEPEA/ESALQ Hydrous Ethanol).

Compares against current live champion:
  Live_9 (MIX Ridge 5d+20d, +IN/TH Seasonal, 20d Hold):
  Net +$10,283 | Sharpe +0.31 | MaxDD -$12,970 | 20d IC +0.0073
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import DATA_DIR, DOLLAR_PER_CENT, FEATURES_PARQUET, INITIAL_EQUITY, REPORTS_DIR, TOTAL_FRICTION_RT_USD

CEPEA_ETHANOL_PARQUET = DATA_DIR / "raw" / "cepea" / "cepea_ethanol_weekly.parquet"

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


def _zscore(s: pd.Series, w: int) -> pd.Series:
    return (s - s.rolling(w, min_periods=max(10, w // 3)).mean()) / s.rolling(w, min_periods=max(10, w // 3)).std().replace(0, np.nan)


def _eval_hold(d1: np.ndarray, b: np.ndarray, hold_days: int = 20, dz: float = 0.25) -> dict:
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
    sd = np.std(pnl / INITIAL_EQUITY, ddof=1)
    sh = float((np.mean(pnl / INITIAL_EQUITY) / sd) * np.sqrt(252)) if sd > 1e-12 else 0.0
    return {
        "net_pnl": round(float(pnl.sum()), 2),
        "sharpe": round(sh, 3),
        "max_dd": round(float(np.min(eq - peak)), 2),
        "rt": round(float(turns.sum()), 1),
    }


def main() -> None:
    df = pd.read_parquet(FEATURES_PARQUET)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize().astype("datetime64[ns]")
    df = df.sort_values("date").reset_index(drop=True)

    cep = pd.read_parquet(CEPEA_ETHANOL_PARQUET)
    cep["available_date"] = pd.to_datetime(cep["available_date"]).dt.normalize().astype("datetime64[ns]")
    cep = cep.sort_values("available_date").reset_index(drop=True)

    df = pd.merge_asof(
        df,
        cep[["available_date", "ethanol_brl_l", "ethanol_usd_l"]],
        left_on="date",
        right_on="available_date",
        direction="backward",
        tolerance=pd.Timedelta(days=21),
    ).drop(columns=["available_date"])

    # True Sugar-Ethanol Parity Features!
    # Standard mill conversion proxy: 1 L hydrous ethanol ~ 1.48 kg ATR ~ ~3.26 ¢/lb equivalent in USD terms
    # Using ratio keeps scaling exact and invariant to conversion constants:
    df["cepea_eth_ret_5d"] = df["ethanol_usd_l"].pct_change(5)
    df["cepea_eth_ret_20d"] = df["ethanol_usd_l"].pct_change(20)
    df["cepea_eth_brl_ret_20d"] = df["ethanol_brl_l"].pct_change(20)
    # SB (¢/lb) ÷ CEPEA Hydrous Ethanol (USD/L): HIGH = sugar rich vs ethanol (mills make sugar -> bearish)
    #                                           LOW  = ethanol rich vs sugar (mills make ethanol -> bullish)
    df["true_parity_ratio"] = df["sb_close"] / df["ethanol_usd_l"].replace(0, np.nan)
    df["true_parity_z60"] = _zscore(df["true_parity_ratio"], 60)
    df["true_parity_z120"] = _zscore(df["true_parity_ratio"], 120)
    # Equivalent sugar parity in ¢/lb (approx: hydrous USD/L * 32.0 rough industry rule of thumb for display)
    df["ethanol_parity_cent_eq"] = df["ethanol_usd_l"] * 32.0

    eval_df = df.dropna(subset=["sb_ret_60d", "sb_rvol_20d", "delta_cent_fwd_1d"]).reset_index(drop=True)

    print("=== Standalone Correlations (IC) with Forward SB Returns ===")
    for c in ["cepea_eth_ret_5d", "cepea_eth_ret_20d", "cepea_eth_brl_ret_20d", "true_parity_z60", "true_parity_z120"]:
        print(f"  {c:24s} | 5d IC={eval_df[c].corr(eval_df['r_fwd_5d']):+.4f} | 20d IC={eval_df[c].corr(eval_df['r_fwd_20d']):+.4f}")

    variants = {
        "Live_9 (+IN/TH Wx)": LIVE_9,
        "+ CEPEA Eth USD 20d": LIVE_9 + ["cepea_eth_ret_20d"],
        "+ CEPEA Eth BRL 20d": LIVE_9 + ["cepea_eth_brl_ret_20d"],
        "+ True Parity z60": LIVE_9 + ["true_parity_z60"],
        "+ True Parity z120": LIVE_9 + ["true_parity_z120"],
        "Replace RB z60->True z60": [c for c in LIVE_9 if c != "sb_rb_ratio_zscore_60d"] + ["true_parity_z60"],
        "+ True z60 + Eth USD 20d": LIVE_9 + ["true_parity_z60", "cepea_eth_ret_20d"],
    }

    print("\n=== Embargoed Walk-Forward (MIX Ridge 5d+20d, 10d / 15d / 20d Hold) ===")
    results = []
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
                rows.append((r["delta_cent_fwd_1d"], r["r_fwd_5d"], r["r_fwd_20d"], p5[j], p20[j]))
        wf = pd.DataFrame(rows, columns=["d1", "r5", "r20", "p5", "p20"])
        z5 = ((wf["p5"] - wf["p5"].expanding(20).mean().shift(1).fillna(0)) / wf["p5"].expanding(20).std().shift(1).replace(0, np.nan).fillna(1)).clip(-3, 3)
        z20 = ((wf["p20"] - wf["p20"].expanding(20).mean().shift(1).fillna(0)) / wf["p20"].expanding(20).std().shift(1).replace(0, np.nan).fillna(1)).clip(-3, 3)
        b = (0.4 * z5 + 0.6 * z20).to_numpy()
        ic5, ic20 = float(wf["p5"].corr(wf["r5"])), float(wf["p20"].corr(wf["r20"]))
        m10 = _eval_hold(wf["d1"].to_numpy(), b, 10, 0.25)
        m15 = _eval_hold(wf["d1"].to_numpy(), b, 15, 0.25)
        m20 = _eval_hold(wf["d1"].to_numpy(), b, 20, 0.25)
        print(
            f"{name:26s} | 5d={ic5:+.4f} 20d={ic20:+.4f} | "
            f"10d=${m10['net_pnl']:+7,.0f}({m10['sharpe']:+.2f}) | "
            f"15d=${m15['net_pnl']:+7,.0f}({m15['sharpe']:+.2f}) | "
            f"20d=${m20['net_pnl']:+7,.0f}({m20['sharpe']:+.2f}, DD=${m20['max_dd']:+7,.0f})"
        )
        results.append({"variant": name, "ic_5d": round(ic5, 4), "ic_20d": round(ic20, 4), "h10": m10, "h15": m15, "h20": m20})

    out = REPORTS_DIR / "cepea_parity_test.json"
    with open(out, "w") as fh:
        json.dump({"results": results}, fh, indent=2)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
