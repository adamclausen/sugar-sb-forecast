"""Multi-horizon (5d + 20d) leak-free walk-forward Ridge modeling for ICE Sugar No. 11 (SB=F).

Why this replaced the retired 1-day GBDT strategy:
- 1-day GBDTs bled ~$17,800 in round-turn friction across 476 flips (net -$16,940, Sharpe -0.47).
- Ethanol parity, USD/BRL export incentives, cane-belt weather, and weekly COT operate on
  weekly-to-monthly horizons (5d & 20d).
- Simple, strongly regularized Ridge (alpha=500) dramatically outperformed GBDTs out-of-sample
  and exposes exact, interpretable feature weights for learning the sugar trade.

Anti-leakage guarantees:
- Expanding-window walk-forward CV with strict `horizon`-day EMBARGO between train end & test start.
- Expanding causal z-score normalization for combining 5d and 20d predictions.
- Realistic $37.40 round-turn friction per contract flip/rebalance.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import (
    ABLATION_JSON,
    BACKTEST_PARQUET,
    BACKTEST_SUMMARY_JSON,
    DOLLAR_PER_CENT,
    FEATURES_PARQUET,
    INITIAL_EQUITY,
    MODELS_DIR,
    REPORTS_DIR,
    THRESHOLD_SWEEP_CSV,
    TOTAL_FRICTION_RT_USD,
)

# Lean, economically grounded feature sets (avoids overfitting 68 noisy daily features)
LEAN_A_FEATURES = [
    "sb_ret_5d",
    "sb_ret_20d",
    "rb_ret_5d",
    "rb_ret_20d",
    "bz_ret_5d",
    "usdbrl_ret_5d",
    "sb_rb_ratio_zscore_60d",
    "wx_in_stress",      # India seasonal: monsoon dry (Jun-Sep) + harvest wet (Nov-Apr)
    "wx_th_grow_dry",    # Thailand growing season dryness (May-Oct)
]
LEAN_WEATHER_FEATURES = [
    "wx_br_stress",
]
LEAN_COT_FEATURES = [
    "cot_mm_net_pct_oi",
    "cot_mm_pct_oi_pctile_52w",
]

LEAN_FEATURE_SETS = {
    "Model_A": LEAN_A_FEATURES,  # FROZEN live champion (9 features)
    "Model_B": LEAN_A_FEATURES + LEAN_WEATHER_FEATURES,
    "Model_C": LEAN_A_FEATURES + LEAN_COT_FEATURES,
    "ENS_ABC": LEAN_A_FEATURES + LEAN_WEATHER_FEATURES + LEAN_COT_FEATURES + ["wx_br_et0_stress"],  # Premium v2.5 (13 features)
}

HORIZONS = (5, 20)
RIDGE_ALPHA = 500.0
DEFAULT_HOLD_DAYS = 20
DEFAULT_DEADZONE = 0.25


def _make_ridge(alpha: float = RIDGE_ALPHA) -> Pipeline:
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("reg", Ridge(alpha=alpha)),
    ])


def _fit_bundle(train_df: pd.DataFrame, feature_cols: list[str], target_col: str) -> dict:
    sub = train_df.dropna(subset=[target_col]).copy()
    X = sub[feature_cols]
    y = sub[target_col].to_numpy(dtype=float)
    pipe = _make_ridge()
    pipe.fit(X, y)
    preds = pipe.predict(X)
    resid_std = float(np.std(y - preds, ddof=1)) if len(y) > 2 else 0.02

    coefs = dict(zip(feature_cols, [round(float(c), 6) for c in pipe.named_steps["reg"].coef_]))
    return {
        "pipeline": pipe,
        "features": feature_cols,
        "target_col": target_col,
        "resid_std": resid_std,
        "coefs_bps": {k: round(v * 10_000.0, 2) for k, v in coefs.items()},
        "n_train": int(len(sub)),
        "engine": "sklearn_ridge",
    }


def _apply_rebalance_hold(signal: np.ndarray, hold_days: int, deadzone: float) -> np.ndarray:
    pos = np.zeros(len(signal), dtype=int)
    curr = 0
    for i, s in enumerate(signal):
        if i % hold_days == 0:
            if s > deadzone:
                curr = 1
            elif s < -deadzone:
                curr = -1
            else:
                curr = 0
        pos[i] = curr
    return pos


def _apply_conv_vol_cap_hold(signal: np.ndarray, rvol_20d: np.ndarray, sb_close: np.ndarray, hold_days: int, deadzone: float, target_ann_vol: float = 0.10, vol_trim_ann: float = 0.40) -> np.ndarray:
    """Conviction + Vol-Cap sizing (1-4 contracts) with >40% ann-vol spike trim to 1 ct for ENS_ABC."""
    pos = np.zeros(len(signal), dtype=int)
    curr = 0
    for i, s in enumerate(signal):
        if i % hold_days == 0:
            zi = float(s)
            if abs(zi) <= deadzone:
                curr = 0
            else:
                sign = 1 if zi > 0 else -1
                one_ct_ann_vol = float(sb_close[i]) * DOLLAR_PER_CENT * max(float(rvol_20d[i]), 0.005) * np.sqrt(252.0)
                base_q = int(np.clip(np.floor((INITIAL_EQUITY * target_ann_vol) / max(one_ct_ann_vol, 500.0)), 1, 4))
                mult = 0.5 if abs(zi) <= 0.6 else (1.0 if abs(zi) <= 1.1 else 1.25)
                curr = sign * int(np.clip(round(base_q * mult), 1, 4))
        # Causal vol-spike safety cap: trim multi-contract positions down to 1 ct when realized vol > 40% ann
        if curr != 0 and float(rvol_20d[i]) * np.sqrt(252.0) > vol_trim_ann and abs(curr) > 1:
            curr = int(np.sign(curr))
        pos[i] = curr
    return pos


def _compute_metrics(daily_pnl: np.ndarray, pos: np.ndarray, name: str) -> dict:
    n = len(daily_pnl)
    if n == 0:
        return {"name": name, "n_days": 0}
    prev = np.concatenate([[0], pos[:-1]])
    turns = np.abs(pos - prev) / 2.0
    friction = float(np.sum(turns * TOTAL_FRICTION_RT_USD))
    gross = float(np.sum(daily_pnl) + friction)

    eq = INITIAL_EQUITY + np.cumsum(daily_pnl)
    net_pnl = float(eq[-1] - INITIAL_EQUITY)
    dret = daily_pnl / INITIAL_EQUITY
    vol = float(np.std(dret, ddof=1)) if n > 1 else 0.0
    sharpe = float((np.mean(dret) / vol) * np.sqrt(252)) if vol > 1e-12 else 0.0
    peak = np.maximum.accumulate(np.concatenate([[INITIAL_EQUITY], eq]))[1:]
    dd = equity_dd = eq - peak
    max_dd = float(np.min(dd))
    max_dd_pct = float(np.min(dd / peak) * 100.0) if np.all(peak > 0) else 0.0

    active = pos != 0
    n_trades = int(np.sum(active))
    wins = int(np.sum(daily_pnl[active] > 0))
    win_rate = float(wins / n_trades * 100.0) if n_trades > 0 else 0.0

    var95 = float(np.percentile(daily_pnl, 5))
    cvar_vals = daily_pnl[daily_pnl <= var95]
    cvar95 = float(np.mean(cvar_vals)) if len(cvar_vals) > 0 else var95

    return {
        "name": name,
        "n_days": n,
        "n_trades": n_trades,
        "round_turns": round(float(turns.sum()), 1),
        "gross_pnl": round(gross, 2),
        "friction_usd": round(friction, 2),
        "net_pnl": round(net_pnl, 2),
        "return_pct": round(net_pnl / INITIAL_EQUITY * 100.0, 2),
        "win_rate_pct": round(win_rate, 2),
        "sharpe": round(sharpe, 3),
        "max_drawdown": round(max_dd, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "var_95": round(var95, 2),
        "cvar_95": round(cvar95, 2),
        "worst_day": round(float(np.min(daily_pnl)), 2),
        "long_days": int(np.sum(pos == 1)),
        "short_days": int(np.sum(pos == -1)),
        "flat_days": int(np.sum(pos == 0)),
    }


def _simulate_pnl(pos: np.ndarray, d_cent_1d: np.ndarray) -> np.ndarray:
    prev = np.concatenate([[0], pos[:-1]])
    turns = np.abs(pos - prev) / 2.0
    return pos * d_cent_1d * DOLLAR_PER_CENT - turns * TOTAL_FRICTION_RT_USD


def run_training(min_train_days: int = 504, refit_every: int = 63) -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(FEATURES_PARQUET)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df.sort_values("date").reset_index(drop=True)
    if "r_fwd_20d" not in df.columns:
        df["r_fwd_20d"] = df["sb_close"].shift(-20) / df["sb_close"] - 1.0

    # Rows usable for OOS evaluation (need warmup features & realized next-day delta for P&L accounting)
    eval_df = df.dropna(subset=["sb_ret_60d", "sb_rvol_20d", "delta_cent_fwd_1d"]).reset_index(drop=True)
    n_total = len(eval_df)
    print(f"[train] Multi-horizon Ridge walk-forward CV (5d + 20d, alpha={RIDGE_ALPHA}) across {n_total - min_train_days} OOS days")

    model_names = ["Model_A", "Model_B", "Model_C", "ENS_ABC"]
    wf_rows = []
    for start_idx in range(min_train_days, n_total, refit_every):
        end_idx = min(start_idx + refit_every, n_total)
        test_df = eval_df.iloc[start_idx:end_idx]

        # Fit each model x horizon with strict embargo
        fold_preds: dict[tuple[str, int], np.ndarray] = {}
        fold_std: dict[tuple[str, int], float] = {}
        for h in HORIZONS:
            train_end = max(0, start_idx - h)
            train_df = eval_df.iloc[:train_end]
            target_col = f"r_fwd_{h}d"
            for mname in model_names:
                bundle = _fit_bundle(train_df, LEAN_FEATURE_SETS[mname], target_col)
                fold_preds[(mname, h)] = bundle["pipeline"].predict(test_df[LEAN_FEATURE_SETS[mname]])
                fold_std[(mname, h)] = bundle["resid_std"]

        for j in range(len(test_df)):
            r = test_df.iloc[j]
            rec = {
                "date": r["date"],
                "sb_close": float(r["sb_close"]),
                "sb_rvol_20d": float(r["sb_rvol_20d"]) if pd.notna(r["sb_rvol_20d"]) else 0.017,
                "delta_cent_fwd_1d": float(r["delta_cent_fwd_1d"]),
                "r_fwd_5d": float(r["r_fwd_5d"]) if pd.notna(r["r_fwd_5d"]) else np.nan,
                "r_fwd_20d": float(r["r_fwd_20d"]) if pd.notna(r["r_fwd_20d"]) else np.nan,
                "sb_ret_20d": float(r["sb_ret_20d"]) if pd.notna(r["sb_ret_20d"]) else 0.0,
            }
            for mname in model_names:
                for h in HORIZONS:
                    p = float(fold_preds[(mname, h)][j])
                    sd = float(fold_std[(mname, h)])
                    rec[f"{mname}_p50_{h}d"] = p
                    rec[f"{mname}_p10_{h}d"] = p - 1.2816 * sd
                    rec[f"{mname}_p90_{h}d"] = p + 1.2816 * sd
            wf_rows.append(rec)

    wf = pd.DataFrame(wf_rows).sort_values("date").reset_index(drop=True)
    d_cent = wf["delta_cent_fwd_1d"].to_numpy(dtype=float)

    ablation: dict[str, dict] = {}
    for mname in model_names:
        # Strictly causal expanding z-score blend: 0.4 * 5d_z + 0.6 * 20d_z
        p5 = wf[f"{mname}_p50_5d"]
        p20 = wf[f"{mname}_p50_20d"]
        z5 = ((p5 - p5.expanding(20).mean().shift(1).fillna(0.0)) / p5.expanding(20).std().shift(1).replace(0, np.nan).fillna(1.0)).clip(-3, 3)
        z20 = ((p20 - p20.expanding(20).mean().shift(1).fillna(0.0)) / p20.expanding(20).std().shift(1).replace(0, np.nan).fillna(1.0)).clip(-3, 3)
        blend = (0.4 * z5 + 0.6 * z20).to_numpy(dtype=float)

        if mname == "ENS_ABC":
            pos = _apply_conv_vol_cap_hold(
                blend,
                wf["sb_rvol_20d"].to_numpy(dtype=float),
                wf["sb_close"].to_numpy(dtype=float),
                hold_days=DEFAULT_HOLD_DAYS,
                deadzone=DEFAULT_DEADZONE,
            )
        else:
            pos = _apply_rebalance_hold(blend, hold_days=DEFAULT_HOLD_DAYS, deadzone=DEFAULT_DEADZONE)
        pnl = _simulate_pnl(pos, d_cent)
        wf[f"{mname}_blend_z"] = blend
        wf[f"{mname}_pos"] = pos
        wf[f"{mname}_pnl"] = pnl

        v5 = wf.dropna(subset=["r_fwd_5d"])
        v20 = wf.dropna(subset=["r_fwd_20d"])
        ic_5d = float(v5[f"{mname}_p50_5d"].corr(v5["r_fwd_5d"]))
        ic_20d = float(v20[f"{mname}_p50_20d"].corr(v20["r_fwd_20d"]))
        mae_5d = float(np.mean(np.abs(v5["r_fwd_5d"] - v5[f"{mname}_p50_5d"])) * 10_000.0)
        mae_20d = float(np.mean(np.abs(v20["r_fwd_20d"] - v20[f"{mname}_p50_20d"])) * 10_000.0)
        dir_20d = float(np.mean(np.sign(v20[f"{mname}_p50_20d"]) == np.sign(v20["r_fwd_20d"])) * 100.0)
        cov_20d = float(np.mean((v20["r_fwd_20d"] >= v20[f"{mname}_p10_20d"]) & (v20["r_fwd_20d"] <= v20[f"{mname}_p90_20d"])) * 100.0)

        ablation[mname] = {
            "n_features": len(LEAN_FEATURE_SETS[mname]),
            "mae_bps": round(mae_5d, 1),
            "mae_20d_bps": round(mae_20d, 1),
            "ic_5d": round(ic_5d, 4),
            "ic_20d": round(ic_20d, 4),
            "dir_acc_pct": round(dir_20d, 1),
            "coverage_80_pct": round(cov_20d, 1),
            "trading": _compute_metrics(pnl, pos, mname),
        }

    # Baselines on exact same OOS window
    flat_pos = np.zeros(len(wf), dtype=int)
    bh_pos = np.ones(len(wf), dtype=int)
    trend_pos = _apply_rebalance_hold(np.where(wf["sb_ret_20d"].to_numpy() > 0, 1.0, -1.0), hold_days=10, deadzone=0.0)

    wf["baseline_flat_pnl"] = _simulate_pnl(flat_pos, d_cent)
    wf["baseline_bh_pnl"] = _simulate_pnl(bh_pos, d_cent)
    wf["baseline_trend_pnl"] = _simulate_pnl(trend_pos, d_cent)
    wf.to_parquet(BACKTEST_PARQUET, index=False)

    baselines = {
        "Always_Flat": _compute_metrics(wf["baseline_flat_pnl"].to_numpy(), flat_pos, "Always Flat (Cash)"),
        "Buy_and_Hold": _compute_metrics(wf["baseline_bh_pnl"].to_numpy(), bh_pos, "Buy & Hold SB"),
        "Trend_20d": _compute_metrics(wf["baseline_trend_pnl"].to_numpy(), trend_pos, "20d Trend (10d Hold)"),
    }

    # Hold-period / deadzone stability sweep
    sweep_rows = []
    for hold_d in (5, 10, 15, 20):
        for dz in (0.15, 0.25, 0.40):
            rec = {"hold_days": hold_d, "deadzone": dz}
            for mname in ("Model_A", "ENS_ABC"):
                p_s = _apply_rebalance_hold(wf[f"{mname}_blend_z"].to_numpy(), hold_days=hold_d, deadzone=dz)
                m_s = _compute_metrics(_simulate_pnl(p_s, d_cent), p_s, mname)
                rec[f"{mname}_net_pnl"] = m_s["net_pnl"]
                rec[f"{mname}_sharpe"] = m_s["sharpe"]
                rec[f"{mname}_round_turns"] = m_s["round_turns"]
            sweep_rows.append(rec)
    pd.DataFrame(sweep_rows).to_csv(THRESHOLD_SWEEP_CSV, index=False)

    wf["month"] = wf["date"].dt.strftime("%Y-%m")
    monthly = (
        wf.groupby("month", as_index=False)[["Model_A_pnl", "ENS_ABC_pnl", "baseline_bh_pnl", "baseline_trend_pnl"]]
        .sum()
        .round(2)
        .to_dict(orient="records")
    )

    # Fit final production models on all labeled history and save weights
    print("[train] Fitting final production 5d + 20d Ridge models...")
    all_coefs = {}
    for mname in model_names:
        all_coefs[mname] = {}
        for h in HORIZONS:
            bundle = _fit_bundle(df.dropna(subset=["sb_ret_60d"]), LEAN_FEATURE_SETS[mname], f"r_fwd_{h}d")
            out_file = MODELS_DIR / f"{mname}_{h}d.joblib"
            joblib.dump(bundle, out_file)
            all_coefs[mname][f"{h}d"] = bundle["coefs_bps"]
            print(f"  - saved {out_file.name} ({bundle['n_train']} rows, {len(bundle['features'])} features)")

    # Save blend z-score calibration stats from OOS history for live inference
    blend_stats = {}
    for mname in model_names:
        blend_stats[mname] = {
            "p5_mean": float(wf[f"{mname}_p50_5d"].mean()),
            "p5_std": float(wf[f"{mname}_p50_5d"].std() or 1.0),
            "p20_mean": float(wf[f"{mname}_p50_20d"].mean()),
            "p20_std": float(wf[f"{mname}_p50_20d"].std() or 1.0),
        }

    meta = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "architecture": "Multi-Horizon Regularized Ridge (5d + 20d Blend, +IN/TH Seasonal, 20d Hold)",
        "engine": "sklearn_ridge",
        "ridge_alpha": RIDGE_ALPHA,
        "horizons": list(HORIZONS),
        "hold_days": DEFAULT_HOLD_DAYS,
        "deadzone": DEFAULT_DEADZONE,
        "train_start": str(df["date"].min().date()),
        "train_end": str(df["date"].max().date()),
        "oos_start": str(wf["date"].min().date()),
        "oos_end": str(wf["date"].max().date()),
        "n_oos_days": int(len(wf)),
        "feature_sets": LEAN_FEATURE_SETS,
        "blend_stats": blend_stats,
        "learned_coefs_bps": all_coefs,
    }
    with open(MODELS_DIR / "metadata.json", "w") as fh:
        json.dump(meta, fh, indent=2)

    ablation_payload = {
        "generated_at_utc": meta["trained_at_utc"],
        "architecture": meta["architecture"],
        "oos_window": f"{meta['oos_start']} -> {meta['oos_end']}",
        "n_oos_days": meta["n_oos_days"],
        "hold_days": DEFAULT_HOLD_DAYS,
        "deadzone": DEFAULT_DEADZONE,
        "models": ablation,
        "baselines": baselines,
        "learned_coefs_bps": all_coefs,
    }
    with open(ABLATION_JSON, "w") as fh:
        json.dump(ablation_payload, fh, indent=2)

    summary_payload = {
        "generated_at_utc": meta["trained_at_utc"],
        "meta": meta,
        "models": ablation,
        "baselines": baselines,
        "monthly_pnl": monthly,
    }
    with open(BACKTEST_SUMMARY_JSON, "w") as fh:
        json.dump(summary_payload, fh, indent=2)

    print(f"[train] Done! ({meta['oos_start']} -> {meta['oos_end']}, {meta['n_oos_days']} OOS days)")
    for mname in model_names:
        m = ablation[mname]
        tr = m["trading"]
        print(
            f"  {mname:8s} | 5d IC={m['ic_5d']:+.4f} | 20d IC={m['ic_20d']:+.4f} | "
            f"RT={tr['round_turns']:4.0f} | Gross=${tr['gross_pnl']:+8,.0f} | Fric=-${tr['friction_usd']:5,.0f} | "
            f"Net=${tr['net_pnl']:+8,.0f} | Sharpe={tr['sharpe']:+5.2f}"
        )
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train multi-horizon (5d + 20d) Ridge models for SB=F.")
    parser.add_argument("--min-train-days", type=int, default=504)
    parser.add_argument("--refit-every", type=int, default=63)
    args = parser.parse_args()
    run_training(min_train_days=args.min_train_days, refit_every=args.refit_every)


if __name__ == "__main__":
    main()
