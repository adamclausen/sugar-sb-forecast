"""Leak-free multi-horizon walk-forward evaluation: 1d (reference) vs 5d vs 20d vs Multi-Horizon Mix.

Key anti-leakage protections:
- Expanding-window walk-forward CV with a strict EMBARGO gap equal to `horizon` trading days
  between train end and test start so forward labels NEVER overlap across train/test splits.
- Realistic $37.40 round-turn friction per contract flip/rebalance.
- Compares Lean Regularized Ridge (10 core economic drivers) vs Shallow GBDT (max_depth=2).
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import DOLLAR_PER_CENT, FEATURES_PARQUET, INITIAL_EQUITY, REPORTS_DIR, TOTAL_FRICTION_RT_USD

CORE_10_FEATURES = [
    "sb_ret_5d",
    "sb_ret_20d",
    "rb_ret_5d",
    "rb_ret_20d",
    "bz_ret_5d",
    "usdbrl_ret_5d",
    "sb_rb_ratio_zscore_60d",
    "wx_brazil_cs_precip_30d_anom",
    "cot_mm_net_pct_oi",
    "cot_mm_pct_oi_pctile_52w",
]


def _make_ridge(alpha: float = 500.0) -> Pipeline:
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("reg", Ridge(alpha=alpha)),
    ])


def _make_gbdt() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=80,
        learning_rate=0.03,
        max_depth=2,
        max_leaf_nodes=4,
        min_samples_leaf=80,
        l2_regularization=10.0,
        random_state=42,
    )


def _walk_forward_predict(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    horizon: int,
    model_fn,
    min_train_days: int = 504,
    refit_every: int = 63,
) -> pd.DataFrame:
    n_total = len(df)
    rows = []
    for start_idx in range(min_train_days, n_total, refit_every):
        end_idx = min(start_idx + refit_every, n_total)
        # Strict embargo: exclude last `horizon` days of train whose forward return overlaps test_start
        train_end = max(0, start_idx - horizon)
        train_df = df.iloc[:train_end].dropna(subset=[target_col])
        test_df = df.iloc[start_idx:end_idx]
        if len(train_df) < 200 or test_df.empty:
            continue

        model = model_fn()
        model.fit(train_df[feature_cols], train_df[target_col].to_numpy(dtype=float))
        preds = model.predict(test_df[feature_cols])

        for j in range(len(test_df)):
            r = test_df.iloc[j]
            rows.append({
                "date": r["date"],
                "sb_close": float(r["sb_close"]),
                "delta_cent_fwd_1d": float(r["delta_cent_fwd_1d"]) if pd.notna(r["delta_cent_fwd_1d"]) else 0.0,
                "r_fwd_target": float(r[target_col]) if pd.notna(r[target_col]) else np.nan,
                "pred": float(preds[j]),
            })
    return pd.DataFrame(rows)


def _eval_strategy(dates: np.ndarray, d_cent_1d: np.ndarray, pos: np.ndarray, label: str) -> dict:
    prev = np.concatenate([[0], pos[:-1]])
    turns = np.abs(pos - prev) / 2.0
    gross = pos * d_cent_1d * DOLLAR_PER_CENT
    friction = turns * TOTAL_FRICTION_RT_USD
    pnl = gross - friction

    eq = INITIAL_EQUITY + np.cumsum(pnl)
    net_pnl = float(eq[-1] - INITIAL_EQUITY)
    dret = pnl / INITIAL_EQUITY
    vol = float(np.std(dret, ddof=1)) if len(dret) > 1 else 0.0
    sharpe = float((np.mean(dret) / vol) * np.sqrt(252)) if vol > 1e-12 else 0.0
    peak = np.maximum.accumulate(np.concatenate([[INITIAL_EQUITY], eq]))[1:]
    max_dd = float(np.min(eq - peak))
    long_days = int(np.sum(pos == 1))
    short_days = int(np.sum(pos == -1))
    flat_days = int(np.sum(pos == 0))
    active = pos != 0
    win_rate = float(np.mean(pnl[active] > 0) * 100.0) if active.any() else 0.0

    return {
        "strategy": label,
        "net_pnl": round(net_pnl, 2),
        "gross_pnl": round(float(gross.sum()), 2),
        "friction": round(float(friction.sum()), 2),
        "round_turns": round(float(turns.sum()), 1),
        "return_pct": round(net_pnl / INITIAL_EQUITY * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "max_dd": round(max_dd, 2),
        "win_rate_pct": round(win_rate, 1),
        "long_days": long_days,
        "short_days": short_days,
        "flat_days": flat_days,
    }


def _apply_rebalance_hold(preds: np.ndarray, hold_days: int, deadzone: float = 0.0) -> np.ndarray:
    """Only re-evaluate position every `hold_days` trading days to slash friction."""
    pos = np.zeros(len(preds), dtype=int)
    curr = 0
    for i, p in enumerate(preds):
        if i % hold_days == 0:
            if p > deadzone:
                curr = 1
            elif p < -deadzone:
                curr = -1
            else:
                curr = 0
        pos[i] = curr
    return pos


def main() -> None:
    df = pd.read_parquet(FEATURES_PARQUET)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df.sort_values("date").reset_index(drop=True)
    # Build 20-day forward return target
    df["r_fwd_20d"] = df["sb_close"].shift(-20) / df["sb_close"] - 1.0
    # Drop early warmup rows where 20d/60d features aren't populated yet
    df = df.dropna(subset=["sb_ret_60d", "sb_rvol_20d", "delta_cent_fwd_1d"]).reset_index(drop=True)

    results = []
    # Keep track of aligned predictions for multi-horizon blend
    blend_inputs: dict[str, pd.DataFrame] = {}

    specs = [
        ("1d_Ridge_Ref", "r_fwd_1d", 1, _make_ridge, 1, 0.001),
        ("5d_Ridge_Weekly", "r_fwd_5d", 5, _make_ridge, 5, 0.002),
        ("5d_GBDT_Weekly", "r_fwd_5d", 5, _make_gbdt, 5, 0.002),
        ("20d_Ridge_Monthly", "r_fwd_20d", 20, _make_ridge, 20, 0.005),
        ("20d_GBDT_Monthly", "r_fwd_20d", 20, _make_gbdt, 20, 0.005),
    ]

    print(f"[eval] Running leak-free embargoed walk-forward across {len(df)} rows...")
    for name, target_col, h, mfn, hold_d, dz in specs:
        wf = _walk_forward_predict(df, CORE_10_FEATURES, target_col, h, mfn, min_train_days=504, refit_every=63)
        blend_inputs[name] = wf
        valid_ic = wf.dropna(subset=["r_fwd_target"])
        ic = float(valid_ic["pred"].corr(valid_ic["r_fwd_target"])) if len(valid_ic) > 10 else 0.0
        dir_acc = float(np.mean(np.sign(valid_ic["pred"]) == np.sign(valid_ic["r_fwd_target"])) * 100.0) if len(valid_ic) > 10 else 0.0

        pos = _apply_rebalance_hold(wf["pred"].to_numpy(), hold_days=hold_d, deadzone=dz)
        m = _eval_strategy(wf["date"].to_numpy(), wf["delta_cent_fwd_1d"].to_numpy(), pos, name)
        m["ic"] = round(ic, 4)
        m["horizon_dir_acc_pct"] = round(dir_acc, 1)
        m["n_oos_days"] = int(len(wf))
        results.append(m)

    # Multi-Horizon Mix: average z-scored 5d + 20d Ridge signals, rebalance every 5d
    w5 = blend_inputs["5d_Ridge_Weekly"][["date", "delta_cent_fwd_1d", "pred"]].rename(columns={"pred": "p5"})
    w20 = blend_inputs["20d_Ridge_Monthly"][["date", "pred"]].rename(columns={"pred": "p20"})
    wg5 = blend_inputs["5d_GBDT_Weekly"][["date", "pred"]].rename(columns={"pred": "g5"})
    wg20 = blend_inputs["20d_GBDT_Monthly"][["date", "pred"]].rename(columns={"pred": "g20"})
    bm = w5.merge(w20, on="date").merge(wg5, on="date").merge(wg20, on="date")

    # Strictly causal expanding z-score normalization (min 60 days)
    for c in ("p5", "p20", "g5", "g20"):
        mu = bm[c].expanding(min_periods=20).mean().shift(1).fillna(0.0)
        sd = bm[c].expanding(min_periods=20).std().shift(1).replace(0, np.nan).fillna(1.0)
        bm[f"{c}_z"] = ((bm[c] - mu) / sd).clip(-3, 3)

    bm["mix_ridge_5_20"] = 0.4 * bm["p5_z"] + 0.6 * bm["p20_z"]
    bm["mix_all_5_20"] = 0.25 * bm["p5_z"] + 0.25 * bm["p20_z"] + 0.25 * bm["g5_z"] + 0.25 * bm["g20_z"]

    for col, lbl, hold_d, dz in [
        ("mix_ridge_5_20", "MIX_Ridge_5d+20d_5dHold", 5, 0.25),
        ("mix_ridge_5_20", "MIX_Ridge_5d+20d_10dHold", 10, 0.25),
        ("mix_all_5_20", "MIX_All_5d+20d_10dHold", 10, 0.25),
    ]:
        pos = _apply_rebalance_hold(bm[col].to_numpy(), hold_days=hold_d, deadzone=dz)
        m = _eval_strategy(bm["date"].to_numpy(), bm["delta_cent_fwd_1d"].to_numpy(), pos, lbl)
        m["ic"] = None
        m["horizon_dir_acc_pct"] = None
        m["n_oos_days"] = int(len(bm))
        results.append(m)

    # Buy & Hold SB on exact same window
    bh_pos = np.ones(len(bm), dtype=int)
    bh_m = _eval_strategy(bm["date"].to_numpy(), bm["delta_cent_fwd_1d"].to_numpy(), bh_pos, "Buy_and_Hold_SB")
    bh_m["ic"] = None
    bh_m["horizon_dir_acc_pct"] = None
    bh_m["n_oos_days"] = int(len(bm))
    results.append(bh_m)

    out_path = REPORTS_DIR / "horizon_comparison.json"
    with open(out_path, "w") as fh:
        json.dump({"oos_start": str(bm["date"].min().date()), "oos_end": str(bm["date"].max().date()), "results": results}, fh, indent=2)

    print(f"\n=== Multi-Horizon Embargoed Walk-Forward ({bm['date'].min().date()} -> {bm['date'].max().date()}, {len(bm)} days) ===")
    print(f"{'Strategy':26s} | {'IC':>7s} | {'Dir%':>5s} | {'Gross':>9s} | {'Fric':>8s} | {'RT':>5s} | {'Net P&L':>9s} | {'Sharpe':>6s} | {'MaxDD':>9s} | {'L/S/F'}")
    print("-" * 124)
    for r in results:
        ic_s = f"{r['ic']:+.4f}" if r["ic"] is not None else "   —   "
        d_s = f"{r['horizon_dir_acc_pct']:4.1f}%" if r["horizon_dir_acc_pct"] is not None else "  —  "
        print(
            f"{r['strategy']:26s} | {ic_s:>7s} | {d_s:>5s} | "
            f"${r['gross_pnl']:+8,.0f} | -${r['friction']:6,.0f} | {r['round_turns']:5.0f} | "
            f"${r['net_pnl']:+8,.0f} | {r['sharpe']:+6.2f} | ${r['max_dd']:+8,.0f} | "
            f"{r['long_days']}/{r['short_days']}/{r['flat_days']}"
        )
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
