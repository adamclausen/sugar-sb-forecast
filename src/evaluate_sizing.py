"""Isolated experiment: Risk-capped contract sizing for ENS_ABC (Premium 13-feature model).

Compares Fixed 1/2/3 contracts vs. Conviction-Tiered (1-3) vs. Volatility-Targeted (1-4 / 1-5)
vs. Conviction + Vol-Cap, with realistic dynamic friction ($18.70/contract half-turn) and strict
risk metrics: Net P&L, Excl. Best Month, Sharpe, Calmar, Max DD ($/%), Worst Day, and 95% VaR.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import numpy as np
import pandas as pd

from config import BACKTEST_PARQUET, DOLLAR_PER_CENT, FEATURES_PARQUET, INITIAL_EQUITY, REPORTS_DIR, TOTAL_FRICTION_RT_USD

EXP_DIR = REPORTS_DIR / "experiments"


def _apply_sizing_hold(z: np.ndarray, rvol_20d: np.ndarray, sb_close: np.ndarray, mode: str, hold_days: int = 20, dz: float = 0.25) -> np.ndarray:
    pos = np.zeros(len(z), dtype=int)
    curr = 0
    for i in range(len(z)):
        if i % hold_days == 0:
            zi = float(z[i])
            if abs(zi) <= dz:
                curr = 0
            else:
                sign = 1 if zi > 0 else -1
                if mode == "fixed_1":
                    qty = 1
                elif mode == "fixed_2":
                    qty = 2
                elif mode == "fixed_3":
                    qty = 3
                elif mode == "conviction_1_3":
                    qty = 1 if abs(zi) <= 0.75 else (2 if abs(zi) <= 1.25 else 3)
                elif mode == "vol_10pct_cap4":
                    # Target 10% annualized account volatility ($10,000/yr = $630/day)
                    one_ct_ann_vol = float(sb_close[i]) * DOLLAR_PER_CENT * float(rvol_20d[i]) * np.sqrt(252)
                    raw_q = (INITIAL_EQUITY * 0.10) / max(one_ct_ann_vol, 500.0)
                    qty = int(np.clip(np.floor(raw_q), 1, 4))
                elif mode == "vol_12pct_cap5":
                    one_ct_ann_vol = float(sb_close[i]) * DOLLAR_PER_CENT * float(rvol_20d[i]) * np.sqrt(252)
                    raw_q = (INITIAL_EQUITY * 0.12) / max(one_ct_ann_vol, 500.0)
                    qty = int(np.clip(np.floor(raw_q), 1, 5))
                elif mode == "conv_vol_cap4":
                    one_ct_ann_vol = float(sb_close[i]) * DOLLAR_PER_CENT * float(rvol_20d[i]) * np.sqrt(252)
                    base_q = int(np.clip(np.floor((INITIAL_EQUITY * 0.10) / max(one_ct_ann_vol, 500.0)), 1, 4))
                    mult = 0.5 if abs(zi) <= 0.6 else (1.0 if abs(zi) <= 1.1 else 1.25)
                    qty = int(np.clip(round(base_q * mult), 1, 4))
                else:
                    qty = 1
                curr = sign * qty
        pos[i] = curr
    return pos


def _score(dates: np.ndarray, d1: np.ndarray, sb_close: np.ndarray, pos: np.ndarray, label: str) -> dict:
    prev = np.concatenate([[0], pos[:-1]])
    turns = np.abs(pos - prev) / 2.0  # per contract half-turn ($18.70)
    gross = pos * d1 * DOLLAR_PER_CENT
    fric = turns * TOTAL_FRICTION_RT_USD
    pnl = gross - fric

    eq = INITIAL_EQUITY + np.cumsum(pnl)
    peak = np.maximum.accumulate(np.concatenate([[INITIAL_EQUITY], eq]))[1:]
    dd = eq - peak
    max_dd = float(np.min(dd))
    max_dd_pct = float(np.min(dd / peak) * 100.0)
    net = float(pnl.sum())
    dret = pnl / INITIAL_EQUITY
    sd = float(np.std(dret, ddof=1))
    sharpe = float((np.mean(dret) / sd) * np.sqrt(252)) if sd > 1e-12 else 0.0
    years = max(len(pnl) / 252.0, 0.1)
    calmar = float(((net / INITIAL_EQUITY) / years) / (abs(max_dd) / INITIAL_EQUITY)) if max_dd < 0 else 0.0
    worst_day = float(np.min(pnl))
    var_95 = float(np.percentile(pnl, 5))

    mdf = pd.DataFrame({"ym": pd.to_datetime(dates).strftime("%Y-%m"), "pnl": pnl})
    monthly = mdf.groupby("ym")["pnl"].sum()
    ex_best = float(net - monthly.max())

    avg_ct = float(np.mean(np.abs(pos)))
    max_ct = int(np.max(np.abs(pos)))
    notional_lev = float(np.mean(np.abs(pos) * sb_close * DOLLAR_PER_CENT / INITIAL_EQUITY))

    return {
        "variant": label,
        "avg_contracts": round(avg_ct, 2),
        "max_contracts": max_ct,
        "avg_leverage": round(notional_lev, 2),
        "net_pnl": round(net, 2),
        "return_pct": round(net / INITIAL_EQUITY * 100.0, 2),
        "net_excl_best_month": round(ex_best, 2),
        "sharpe": round(sharpe, 3),
        "calmar": round(calmar, 3),
        "max_dd": round(max_dd, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "worst_day": round(worst_day, 2),
        "var_95": round(var_95, 2),
        "friction": round(float(fric.sum()), 2),
    }


def main() -> None:
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    wf = pd.read_parquet(BACKTEST_PARQUET).sort_values("date").reset_index(drop=True)
    feat = pd.read_parquet(FEATURES_PARQUET)[["date", "sb_rvol_20d"]].copy()
    wf["date"] = pd.to_datetime(wf["date"]).dt.normalize()
    feat["date"] = pd.to_datetime(feat["date"]).dt.normalize()
    wf = wf.merge(feat, on="date", how="left")
    wf["sb_rvol_20d"] = wf["sb_rvol_20d"].ffill().fillna(0.017)

    z = wf["ENS_ABC_blend_z"].to_numpy(dtype=float)
    d1 = wf["delta_cent_fwd_1d"].to_numpy(dtype=float)
    sb_c = wf["sb_close"].to_numpy(dtype=float)
    rv = wf["sb_rvol_20d"].to_numpy(dtype=float)
    dates = wf["date"].to_numpy()

    modes = [
        ("fixed_1", "Fixed 1 Contract (Baseline)"),
        ("fixed_2", "Fixed 2 Contracts"),
        ("fixed_3", "Fixed 3 Contracts"),
        ("conviction_1_3", "Conviction Tiered (1–3 ct)"),
        ("vol_10pct_cap4", "Vol-Target 10% (Cap 4 ct)"),
        ("vol_12pct_cap5", "Vol-Target 12% (Cap 5 ct)"),
        ("conv_vol_cap4", "Conviction + Vol-Cap (1–4 ct)"),
    ]

    print(f"=== ENS_ABC (v2.5, 13 feats) Contract Sizing Sweep ({wf['date'].min().date()} -> {wf['date'].max().date()}) ===")
    print(f"{'Sizing Rule':30s} | {'Avg/Max':>7s} | {'Net P&L':>9s} | {'ExBest':>9s} | {'Sh':>5s} | {'Cal':>5s} | {'MaxDD':>9s} | {'WorstD':>8s} | {'VaR95':>7s}")
    print("-" * 122)

    results = []
    base = None
    for mkey, mlabel in modes:
        pos = _apply_sizing_hold(z, rv, sb_c, mode=mkey, hold_days=20, dz=0.25)
        rec = _score(dates, d1, sb_c, pos, mlabel)
        if base is None:
            base = rec
            rec["promotion_gate"] = "BASELINE"
        else:
            # Sizing passes efficiency gate only if Sharpe OR Calmar improves while keeping MaxDD <= 25% of $100K
            better_eff = (rec["sharpe"] > base["sharpe"] + 0.01) or (rec["calmar"] > base["calmar"] + 0.01)
            safe_dd = abs(rec["max_dd"]) <= 25_000.0
            rec["promotion_gate"] = "PASS" if (better_eff and safe_dd) else "INFO"
        results.append(rec)
        print(
            f"{mlabel:30s} | {rec['avg_contracts']:3.1f}/{rec['max_contracts']:d}ct | "
            f"${rec['net_pnl']:+8,.0f} | ${rec['net_excl_best_month']:+8,.0f} | "
            f"{rec['sharpe']:+5.2f} | {rec['calmar']:+5.2f} | ${rec['max_dd']:+8,.0f} | "
            f"${rec['worst_day']:+7,.0f} | ${rec['var_95']:+6,.0f}"
        )

    payload = {
        "id": "ens_abc_sizing",
        "title": "ENS_ABC Risk-Capped Contract Sizing",
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "status": "LOGGED",
        "summary": "Compares Fixed 1/2/3 contracts against Conviction-Tiered (1-3) and Volatility-Targeted (10%/12% ann vol, cap 4-5) sizing on ENS_ABC v2.5.",
        "results": results,
    }
    out = EXP_DIR / "ens_abc_sizing.json"
    with open(out, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
