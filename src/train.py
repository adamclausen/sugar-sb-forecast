"""Walk-forward probabilistic modeling & A/B/C/D ablation for ICE Sugar No. 11 (SB=F).

Models:
  - Model_A (Baseline): Price, momentum, volatility, energy/ethanol parity, FX
  - Model_B (+ Weather): Model_A + cane-belt weather anomalies (BR/IN/TH)
  - Model_C (+ COT): Model_A + Friday-lagged CFTC Managed Money positioning
  - ENS_ABC (Challenger): Simple ensemble averaging P10/P50/P90 & tail risk across A/B/C

Outputs:
  - models/Model_A.joblib, Model_B.joblib, Model_C.joblib, metadata.json
  - reports/walkforward_predictions.parquet
  - reports/ablation_results.json
  - reports/backtest_summary.json
  - reports/threshold_sweep.csv
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

try:
    import lightgbm as lgb
    HAS_LGBM = True
except Exception:
    lgb = None
    HAS_LGBM = False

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
from features import FEATURE_SETS

warnings.filterwarnings("ignore", category=UserWarning)

QUANTILES = (0.10, 0.50, 0.90)
BASE_LGB_PARAMS = dict(
    n_estimators=120,
    learning_rate=0.03,
    num_leaves=15,
    max_depth=4,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.75,
    reg_alpha=1.0,
    reg_lambda=5.0,
    random_state=42,
    verbose=-1,
    n_jobs=2,
)


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    diff = y_true - y_pred
    return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))


def _fit_bundle(df_train: pd.DataFrame, feature_cols: list[str], target_col: str = "r_fwd_1d") -> dict:
    sub = df_train.dropna(subset=[target_col]).copy()
    X = sub[feature_cols]
    y = sub[target_col].to_numpy(dtype=float)

    q_models = {}
    for q in QUANTILES:
        if HAS_LGBM:
            model = lgb.LGBMRegressor(objective="quantile", alpha=q, **BASE_LGB_PARAMS)
        else:
            model = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=q,
                max_iter=120,
                learning_rate=0.03,
                max_leaf_nodes=15,
                max_depth=4,
                min_samples_leaf=40,
                l2_regularization=5.0,
                random_state=42,
            )
        model.fit(X, y)
        q_models[str(q)] = model

    # Tail-move binary classifier: P(|r_{t+1}| > 2 * sigma_20d)
    tail_sub = sub.dropna(subset=["is_tail_move_1d"]).copy()
    tail_y = tail_sub["is_tail_move_1d"].astype(int).to_numpy()
    if len(np.unique(tail_y)) >= 2:
        if HAS_LGBM:
            tail_model = lgb.LGBMClassifier(
                n_estimators=100,
                learning_rate=0.03,
                num_leaves=12,
                max_depth=4,
                min_child_samples=40,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.75,
                class_weight="balanced",
                random_state=42,
                verbose=-1,
                n_jobs=2,
            )
        else:
            tail_model = HistGradientBoostingClassifier(
                max_iter=100,
                learning_rate=0.03,
                max_leaf_nodes=12,
                max_depth=4,
                min_samples_leaf=40,
                class_weight="balanced",
                random_state=42,
            )
        tail_model.fit(tail_sub[feature_cols], tail_y)
    else:
        tail_model = None

    return {
        "features": feature_cols,
        "quantiles": q_models,
        "tail_model": tail_model,
        "n_train": int(len(sub)),
        "engine": "lightgbm" if HAS_LGBM else "sklearn_hgb",
    }


def _predict_bundle(bundle: dict, df_X: pd.DataFrame) -> dict[str, np.ndarray]:
    X = df_X[bundle["features"]]
    p10 = bundle["quantiles"]["0.1"].predict(X)
    p50 = bundle["quantiles"]["0.5"].predict(X)
    p90 = bundle["quantiles"]["0.9"].predict(X)
    # Enforce monotonicity p10 <= p50 <= p90
    p10_m = np.minimum(p10, p50)
    p90_m = np.maximum(p90, p50)
    if bundle["tail_model"] is not None:
        tail_p = bundle["tail_model"].predict_proba(X)[:, 1]
    else:
        tail_p = np.full(len(X), 0.05)
    return {"p10": p10_m, "p50": p50, "p90": p90_m, "tail_prob": tail_p}


def _compute_trading_metrics(daily_pnl: np.ndarray, positions: np.ndarray, name: str) -> dict:
    n = len(daily_pnl)
    if n == 0:
        return {"name": name, "n_days": 0}
    equity = INITIAL_EQUITY + np.cumsum(daily_pnl)
    net_pnl = float(equity[-1] - INITIAL_EQUITY)
    ret_pct = (net_pnl / INITIAL_EQUITY) * 100.0
    daily_ret = daily_pnl / INITIAL_EQUITY
    vol = float(np.std(daily_ret, ddof=1)) if n > 1 else 0.0
    sharpe = float((np.mean(daily_ret) / vol) * np.sqrt(252)) if vol > 1e-12 else 0.0

    peak = np.maximum.accumulate(np.concatenate([[INITIAL_EQUITY], equity]))[1:]
    dd = equity - peak
    max_dd = float(np.min(dd))
    max_dd_pct = float(np.min(dd / peak) * 100.0) if np.all(peak > 0) else 0.0

    active = positions != 0
    n_trades = int(np.sum(active))
    wins = int(np.sum(daily_pnl[active] > 0))
    win_rate = float(wins / n_trades * 100.0) if n_trades > 0 else 0.0

    var95 = float(np.percentile(daily_pnl, 5))
    cvar95_vals = daily_pnl[daily_pnl <= var95]
    cvar95 = float(np.mean(cvar95_vals)) if len(cvar95_vals) > 0 else var95
    worst_day = float(np.min(daily_pnl))

    return {
        "name": name,
        "n_days": n,
        "n_trades": n_trades,
        "net_pnl": round(net_pnl, 2),
        "return_pct": round(ret_pct, 2),
        "win_rate_pct": round(win_rate, 2),
        "sharpe": round(sharpe, 3),
        "max_drawdown": round(max_dd, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "var_95": round(var95, 2),
        "cvar_95": round(cvar95, 2),
        "worst_day": round(worst_day, 2),
    }


def _simulate_strategy(
    p50: np.ndarray,
    delta_cent_fwd: np.ndarray,
    sb_close: np.ndarray,
    threshold_bps: float,
    tail_prob: np.ndarray | None = None,
    tail_cutoff: float = 0.85,
) -> tuple[np.ndarray, np.ndarray]:
    thr = threshold_bps / 10_000.0
    pos = np.where(p50 > thr, 1, np.where(p50 < -thr, -1, 0))
    if tail_prob is not None:
        # Stand aside only on extreme tail risk
        pos = np.where(tail_prob > tail_cutoff, 0, pos)

    # Gross P&L for 1 contract: (sb_{t+1} - sb_t) ¢/lb * $1,120 per ¢/lb
    gross = pos * delta_cent_fwd * DOLLAR_PER_CENT
    # Charge round-turn friction whenever position changes/opens (per-trade daily hold approximation)
    friction = np.abs(pos) * TOTAL_FRICTION_RT_USD
    # Only charge entry+exit when trade flips or enters/exits (slightly more realistic for multi-day holds)
    prev_pos = np.concatenate([[0], pos[:-1]])
    turns = np.abs(pos - prev_pos) / 2.0
    # At minimum charge half-turn on open and half-turn on close
    friction = turns * TOTAL_FRICTION_RT_USD
    pnl = gross - friction
    return pnl, pos


def run_training(min_train_days: int = 504, refit_every: int = 63, threshold_bps: float = 10.0) -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(FEATURES_PARQUET)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df.sort_values("date").reset_index(drop=True)

    # Training rows need non-null forward 1d return and basic momentum features
    labeled = df.dropna(subset=["r_fwd_1d", "sb_ret_60d", "sb_rvol_20d"]).reset_index(drop=True)
    n_total = len(labeled)
    if n_total < min_train_days + 100:
        min_train_days = max(252, n_total // 2)
        print(f"[train] Adjusted min_train_days to {min_train_days} (total labeled: {n_total})")

    # Expanding-window walk-forward CV
    wf_rows = []
    base_models = ["Model_A", "Model_B", "Model_C"]
    print(f"[train] Engine: {'lightgbm' if HAS_LGBM else 'sklearn_hgb (libomp unavailable)'}")
    print(f"[train] Starting expanding-window walk-forward CV: {n_total - min_train_days} OOS days (refit every {refit_every}d)")

    split_points = list(range(min_train_days, n_total, refit_every))
    for i, start_idx in enumerate(split_points):
        end_idx = min(start_idx + refit_every, n_total)
        train_slice = labeled.iloc[:start_idx]
        test_slice = labeled.iloc[start_idx:end_idx]

        fold_preds: dict[str, dict[str, np.ndarray]] = {}
        for mname in base_models:
            bundle = _fit_bundle(train_slice, FEATURE_SETS[mname])
            fold_preds[mname] = _predict_bundle(bundle, test_slice)

        # Ensemble average across A/B/C
        ens_p10 = np.mean([fold_preds[m]["p10"] for m in base_models], axis=0)
        ens_p50 = np.mean([fold_preds[m]["p50"] for m in base_models], axis=0)
        ens_p90 = np.mean([fold_preds[m]["p90"] for m in base_models], axis=0)
        ens_tail = np.mean([fold_preds[m]["tail_prob"] for m in base_models], axis=0)
        fold_preds["ENS_ABC"] = {"p10": ens_p10, "p50": ens_p50, "p90": ens_p90, "tail_prob": ens_tail}

        for j in range(len(test_slice)):
            row = test_slice.iloc[j]
            rec = {
                "date": row["date"],
                "sb_close": float(row["sb_close"]),
                "r_fwd_1d": float(row["r_fwd_1d"]),
                "delta_cent_fwd_1d": float(row["delta_cent_fwd_1d"]),
                "is_tail_move_1d": float(row["is_tail_move_1d"]) if pd.notna(row["is_tail_move_1d"]) else np.nan,
                "sb_ret_20d": float(row["sb_ret_20d"]) if pd.notna(row["sb_ret_20d"]) else 0.0,
            }
            for mname in base_models + ["ENS_ABC"]:
                rec[f"{mname}_p10"] = float(fold_preds[mname]["p10"][j])
                rec[f"{mname}_p50"] = float(fold_preds[mname]["p50"][j])
                rec[f"{mname}_p90"] = float(fold_preds[mname]["p90"][j])
                rec[f"{mname}_tail"] = float(fold_preds[mname]["tail_prob"][j])
            wf_rows.append(rec)

        if (i + 1) % 5 == 0 or i == len(split_points) - 1:
            print(f"  - fold {i + 1}/{len(split_points)} ({test_slice['date'].iloc[0].date()} -> {test_slice['date'].iloc[-1].date()})")

    wf = pd.DataFrame(wf_rows)
    wf.to_parquet(BACKTEST_PARQUET, index=False)

    # Compute accuracy & calibration metrics (A/B/C/D ablation)
    y_true = wf["r_fwd_1d"].to_numpy(dtype=float)
    d_cent = wf["delta_cent_fwd_1d"].to_numpy(dtype=float)
    sb_c = wf["sb_close"].to_numpy(dtype=float)

    ablation: dict[str, dict] = {}
    for mname in base_models + ["ENS_ABC"]:
        p10 = wf[f"{mname}_p10"].to_numpy(dtype=float)
        p50 = wf[f"{mname}_p50"].to_numpy(dtype=float)
        p90 = wf[f"{mname}_p90"].to_numpy(dtype=float)
        tail = wf[f"{mname}_tail"].to_numpy(dtype=float)

        mae_bps = float(np.mean(np.abs(y_true - p50)) * 10_000.0)
        rmse_bps = float(np.sqrt(np.mean((y_true - p50) ** 2)) * 10_000.0)
        dir_acc = float(np.mean(np.sign(p50) == np.sign(y_true)) * 100.0)
        cov_80 = float(np.mean((y_true >= p10) & (y_true <= p90)) * 100.0)
        pb_10 = pinball_loss(y_true, p10, 0.10) * 10_000.0
        pb_50 = pinball_loss(y_true, p50, 0.50) * 10_000.0
        pb_90 = pinball_loss(y_true, p90, 0.90) * 10_000.0
        avg_pb = (pb_10 + pb_50 + pb_90) / 3.0

        pnl, pos = _simulate_strategy(p50, d_cent, sb_c, threshold_bps=threshold_bps, tail_prob=tail)
        wf[f"{mname}_pos"] = pos
        wf[f"{mname}_pnl"] = pnl
        tr_metrics = _compute_trading_metrics(pnl, pos, mname)

        ablation[mname] = {
            "n_features": len(FEATURE_SETS[mname]),
            "mae_bps": round(mae_bps, 2),
            "rmse_bps": round(rmse_bps, 2),
            "avg_pinball_bps": round(avg_pb, 3),
            "p10_pinball_bps": round(pb_10, 3),
            "p50_pinball_bps": round(pb_50, 3),
            "p90_pinball_bps": round(pb_90, 3),
            "dir_acc_pct": round(dir_acc, 2),
            "coverage_80_pct": round(cov_80, 2),
            "avg_width_bps": round(float(np.mean(p90 - p10) * 10_000.0), 2),
            "trading": tr_metrics,
        }

    # Naive Baselines on identical OOS dates
    flat_pnl = np.zeros(len(wf))
    flat_pos = np.zeros(len(wf))
    bh_pos = np.ones(len(wf))
    bh_pnl = d_cent * DOLLAR_PER_CENT
    bh_pnl[0] -= TOTAL_FRICTION_RT_USD / 2.0
    trend_pos = np.where(wf["sb_ret_20d"].to_numpy() > 0, 1, -1)
    trend_prev = np.concatenate([[0], trend_pos[:-1]])
    trend_pnl = trend_pos * d_cent * DOLLAR_PER_CENT - (np.abs(trend_pos - trend_prev) / 2.0) * TOTAL_FRICTION_RT_USD

    wf["baseline_flat_pnl"] = flat_pnl
    wf["baseline_bh_pnl"] = bh_pnl
    wf["baseline_trend_pnl"] = trend_pnl
    wf.to_parquet(BACKTEST_PARQUET, index=False)

    baselines = {
        "Always_Flat": _compute_trading_metrics(flat_pnl, flat_pos, "Always Flat (Cash)"),
        "Buy_and_Hold": _compute_trading_metrics(bh_pnl, bh_pos, "Buy & Hold SB"),
        "Trend_20d": _compute_trading_metrics(trend_pnl, trend_pos, "20d Trend Follow"),
    }

    # Threshold stability sweep across a wide flat plateau (0 to 40 bps)
    sweep_rows = []
    for thr in [0, 2, 5, 8, 10, 12, 15, 20, 25, 30, 40]:
        row_s = {"threshold_bps": thr}
        for mname in ["Model_A", "ENS_ABC"]:
            pnl_s, pos_s = _simulate_strategy(
                wf[f"{mname}_p50"].to_numpy(),
                d_cent,
                sb_c,
                threshold_bps=float(thr),
                tail_prob=wf[f"{mname}_tail"].to_numpy(),
            )
            ms = _compute_trading_metrics(pnl_s, pos_s, mname)
            row_s[f"{mname}_net_pnl"] = ms["net_pnl"]
            row_s[f"{mname}_sharpe"] = ms["sharpe"]
            row_s[f"{mname}_win_rate"] = ms["win_rate_pct"]
            row_s[f"{mname}_n_trades"] = ms["n_trades"]
        sweep_rows.append(row_s)
    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(THRESHOLD_SWEEP_CSV, index=False)

    # Monthly P&L breakdown for Model_A and ENS_ABC
    wf["month"] = wf["date"].dt.strftime("%Y-%m")
    monthly = (
        wf.groupby("month", as_index=False)[["Model_A_pnl", "ENS_ABC_pnl", "baseline_bh_pnl", "baseline_trend_pnl"]]
        .sum()
        .round(2)
        .to_dict(orient="records")
    )

    # Save final full-history models for live inference
    print("[train] Fitting final production models on all labeled history...")
    meta = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_start": str(labeled["date"].min().date()),
        "train_end": str(labeled["date"].max().date()),
        "n_labeled_rows": int(len(labeled)),
        "oos_start": str(wf["date"].min().date()),
        "oos_end": str(wf["date"].max().date()),
        "n_oos_days": int(len(wf)),
        "threshold_bps": threshold_bps,
        "feature_sets": FEATURE_SETS,
    }
    for mname in base_models:
        bundle = _fit_bundle(labeled, FEATURE_SETS[mname])
        joblib.dump(bundle, MODELS_DIR / f"{mname}.joblib")
        print(f"  - saved {MODELS_DIR / f'{mname}.joblib'} ({bundle['n_train']} rows, {len(bundle['features'])} features)")

    with open(MODELS_DIR / "metadata.json", "w") as fh:
        json.dump(meta, fh, indent=2)

    ablation_payload = {
        "generated_at_utc": meta["trained_at_utc"],
        "oos_window": f"{meta['oos_start']} -> {meta['oos_end']}",
        "n_oos_days": meta["n_oos_days"],
        "threshold_bps": threshold_bps,
        "models": ablation,
        "baselines": baselines,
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

    print(f"[train] Done! Saved ablation to {ABLATION_JSON} and summary to {BACKTEST_SUMMARY_JSON}")
    for mname in base_models + ["ENS_ABC"]:
        m = ablation[mname]
        print(
            f"  {mname:8s} | MAE={m['mae_bps']:6.1f} bps | PB={m['avg_pinball_bps']:5.2f} | "
            f"Dir={m['dir_acc_pct']:5.1f}% | Cov80={m['coverage_80_pct']:5.1f}% | "
            f"Net=${m['trading']['net_pnl']:,.0f} | Sharpe={m['trading']['sharpe']:.2f}"
        )
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train walk-forward quantile GBDTs for SB=F.")
    parser.add_argument("--min-train-days", type=int, default=504)
    parser.add_argument("--refit-every", type=int, default=63)
    parser.add_argument("--threshold-bps", type=float, default=10.0)
    args = parser.parse_args()
    run_training(
        min_train_days=args.min_train_days,
        refit_every=args.refit_every,
        threshold_bps=args.threshold_bps,
    )


if __name__ == "__main__":
    main()
