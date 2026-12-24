"""Live A/B Shadow Race: Champion (Model_A) vs. Challenger (ENS_ABC).

Tracks unseen future paper trades (strictly where before_cutoff == True) and writes
reports/shadow_race.json for the dashboard and weekly retrain gate.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import numpy as np
import pandas as pd

from config import (
    ABLATION_JSON,
    INITIAL_EQUITY,
    LIVE_CHALLENGER,
    LIVE_CHAMPION,
    PAPER_LEDGER_CSV,
    SHADOW_RACE_JSON,
)


def _model_stats(df: pd.DataFrame, model_name: str) -> dict:
    sub = df.loc[(df["model"] == model_name) & (df["before_cutoff"] == True)].copy()
    if sub.empty:
        return {
            "model": model_name,
            "role": "Live Champion" if model_name == LIVE_CHAMPION else "Shadow Challenger",
            "settled_days": 0,
            "active_trades": 0,
            "net_pnl": 0.0,
            "return_pct": 0.0,
            "win_rate_pct": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "avg_mae_bps": None,
            "equity": INITIAL_EQUITY,
        }

    pnl = sub["net_pnl"].to_numpy(dtype=float)
    pos = sub["position"].to_numpy(dtype=float)
    eq = INITIAL_EQUITY + np.cumsum(pnl)
    net_pnl = float(eq[-1] - INITIAL_EQUITY)
    ret_pct = net_pnl / INITIAL_EQUITY * 100.0
    active = pos != 0
    n_trades = int(np.sum(active))
    wins = int(np.sum(pnl[active] > 0))
    win_rate = float(wins / n_trades * 100.0) if n_trades > 0 else 0.0
    dret = pnl / INITIAL_EQUITY
    vol = float(np.std(dret, ddof=1)) if len(dret) > 1 else 0.0
    sharpe = float((np.mean(dret) / vol) * np.sqrt(252)) if vol > 1e-12 else 0.0
    peak = np.maximum.accumulate(np.concatenate([[INITIAL_EQUITY], eq]))[1:]
    max_dd = float(np.min(eq - peak))
    mae_bps = float(np.mean(np.abs(sub["realized_ret_bps"] - sub["pred_p50_bps"]))) if "realized_ret_bps" in sub.columns else None

    return {
        "model": model_name,
        "role": "Live Champion" if model_name == LIVE_CHAMPION else "Shadow Challenger",
        "settled_days": int(len(sub)),
        "active_trades": n_trades,
        "net_pnl": round(net_pnl, 2),
        "return_pct": round(ret_pct, 2),
        "win_rate_pct": round(win_rate, 2),
        "sharpe": round(sharpe, 3),
        "max_drawdown": round(max_dd, 2),
        "avg_mae_bps": round(mae_bps, 2) if mae_bps is not None else None,
        "equity": round(float(eq[-1]), 2),
    }


def evaluate_shadow_race() -> dict:
    if PAPER_LEDGER_CSV.exists():
        ledger = pd.read_csv(PAPER_LEDGER_CSV)
        if "before_cutoff" in ledger.columns:
            ledger["before_cutoff"] = ledger["before_cutoff"].astype(str).str.lower().isin(["true", "1", "yes"])
    else:
        ledger = pd.DataFrame()

    champ = _model_stats(ledger, LIVE_CHAMPION)
    chall = _model_stats(ledger, LIVE_CHALLENGER)

    # Gate rule: require >= 20 live settled days before promotion consideration
    min_days = 20
    ready = chall["settled_days"] >= min_days
    if ready and chall["net_pnl"] > champ["net_pnl"] and (chall["avg_mae_bps"] or 9999) <= (champ["avg_mae_bps"] or 9999):
        verdict = "PROMOTE_CHALLENGER"
        verdict_detail = f"Challenger outperformed over {chall['settled_days']} unseen live days."
    elif not ready:
        verdict = "HOLD_COLLECTING"
        verdict_detail = f"Collecting unseen live days ({chall['settled_days']}/{min_days} settled). Champion remains {LIVE_CHAMPION}."
    else:
        verdict = "KEEP_CHAMPION"
        verdict_detail = f"{LIVE_CHAMPION} holds lead on live unseen track record."

    # Attach offline walk-forward context from ablation JSON
    wf_context = {}
    if ABLATION_JSON.exists():
        with open(ABLATION_JSON) as fh:
            abl = json.load(fh)
        wf_context = {
            LIVE_CHAMPION: abl.get("models", {}).get(LIVE_CHAMPION, {}),
            LIVE_CHALLENGER: abl.get("models", {}).get(LIVE_CHALLENGER, {}),
        }

    payload = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "champion": champ,
        "challenger": chall,
        "verdict": verdict,
        "verdict_detail": verdict_detail,
        "walkforward_reference": wf_context,
    }
    with open(SHADOW_RACE_JSON, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"[shadow] {verdict}: {verdict_detail}")
    return payload


def main() -> None:
    evaluate_shadow_race()


if __name__ == "__main__":
    main()
