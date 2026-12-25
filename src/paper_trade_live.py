"""Paper-trading ledger settlement for the $100,000 ICE Sugar No. 11 account.

Rules:
  - Starting equity: $100,000.00
  - Max position: 1 contract (112,000 lbs; $1,120 per 1.00 ¢/lb)
  - Round-turn friction: $15.00 commission + 2 ticks ($22.40) slippage = $37.40
  - Only trades with `before_cutoff == True` count in the live track record.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import numpy as np
import pandas as pd

from config import (
    DOLLAR_PER_CENT,
    INITIAL_EQUITY,
    LIVE_CHAMPION,
    MARKET_PARQUET,
    PAPER_LEDGER_CSV,
    PAPER_LEDGER_PARQUET,
    REPORTS_DIR,
    SIGNALS_LOG_CSV,
    TOTAL_FRICTION_RT_USD,
)

LEDGER_COLUMNS = [
    "signal_date",
    "target_date",
    "model",
    "role",
    "before_cutoff",
    "position",
    "signal_label",
    "entry_close",
    "exit_close",
    "delta_cent",
    "realized_ret_bps",
    "pred_p10_bps",
    "pred_p50_bps",
    "pred_p90_bps",
    "tail_prob",
    "gross_pnl",
    "friction_usd",
    "net_pnl",
    "equity_after",
    "rationale",
    "settled_at_utc",
]


def _write_clean_ledger() -> pd.DataFrame:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    empty = pd.DataFrame(columns=LEDGER_COLUMNS)
    empty.to_csv(PAPER_LEDGER_CSV, index=False)
    empty.to_parquet(PAPER_LEDGER_PARQUET, index=False)
    print(f"[ledger] Reset clean paper ledger: $100,000.00 equity, 0 settled days -> {PAPER_LEDGER_CSV}")
    return empty


def settle_paper_trades() -> pd.DataFrame:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if not SIGNALS_LOG_CSV.exists():
        print("[ledger] No signals_log.csv found; keeping clean ledger.")
        return _write_clean_ledger() if not PAPER_LEDGER_CSV.exists() else pd.read_csv(PAPER_LEDGER_CSV)

    sigs = pd.read_csv(SIGNALS_LOG_CSV)
    if sigs.empty:
        return _write_clean_ledger() if not PAPER_LEDGER_CSV.exists() else pd.read_csv(PAPER_LEDGER_CSV)

    sigs["signal_date"] = pd.to_datetime(sigs["signal_date"]).dt.strftime("%Y-%m-%d")
    sigs["target_date"] = pd.to_datetime(sigs["target_date"]).dt.strftime("%Y-%m-%d")
    sigs["before_cutoff"] = sigs["before_cutoff"].astype(str).str.lower().isin(["true", "1", "yes"])

    market = pd.read_parquet(MARKET_PARQUET)
    market["date_str"] = pd.to_datetime(market["date"]).dt.strftime("%Y-%m-%d")
    close_map = dict(
        zip(
            market.loc[market["sb_close"].notna(), "date_str"],
            market.loc[market["sb_close"].notna(), "sb_close"].astype(float),
        )
    )

    settled_rows = []
    prev_pos_by_model: dict[str, int] = {}
    for _, row in sigs.sort_values(["target_date", "model"]).iterrows():
        sig_d = row["signal_date"]
        tgt_d = row["target_date"]
        if tgt_d not in close_map:
            continue  # target session has not settled yet

        mname = str(row["model"])
        entry = float(row["sb_ref_close"])
        exit_p = float(close_map[tgt_d])
        pos = int(row["position"])
        prev_pos = prev_pos_by_model.get(mname, 0)
        # Charge half-turn ($18.70) on open/close, $0 while holding, full ($37.40) on flip
        turns = abs(pos - prev_pos) / 2.0
        prev_pos_by_model[mname] = pos

        delta_c = exit_p - entry
        ret_bps = (exit_p / entry - 1.0) * 10_000.0 if entry > 0 else 0.0
        gross = pos * delta_c * DOLLAR_PER_CENT
        friction = turns * TOTAL_FRICTION_RT_USD
        net = gross - friction

        settled_rows.append({
            "signal_date": sig_d,
            "target_date": tgt_d,
            "model": row["model"],
            "role": row.get("role", "Champion" if row["model"] == LIVE_CHAMPION else "Challenger"),
            "before_cutoff": bool(row["before_cutoff"]),
            "position": pos,
            "signal_label": row.get("signal_label", "FLAT"),
            "entry_close": round(entry, 4),
            "exit_close": round(exit_p, 4),
            "delta_cent": round(delta_c, 4),
            "realized_ret_bps": round(ret_bps, 2),
            "pred_p10_bps": round(float(row.get("pred_p10_bps", 0.0)), 2),
            "pred_p50_bps": round(float(row.get("pred_p50_bps", 0.0)), 2),
            "pred_p90_bps": round(float(row.get("pred_p90_bps", 0.0)), 2),
            "tail_prob": round(float(row.get("tail_prob", 0.0)), 4),
            "gross_pnl": round(gross, 2),
            "friction_usd": round(friction, 2),
            "net_pnl": round(net, 2),
            "equity_after": INITIAL_EQUITY,  # filled per-model below
            "rationale": row.get("rationale", ""),
            "settled_at_utc": datetime.now(timezone.utc).isoformat(),
        })

    if not settled_rows:
        return _write_clean_ledger()

    ledger = pd.DataFrame(settled_rows, columns=LEDGER_COLUMNS)
    ledger = ledger.sort_values(["target_date", "model"]).drop_duplicates(
        subset=["signal_date", "model"], keep="last"
    ).reset_index(drop=True)

    # Running equity per model (strictly counting before_cutoff == True)
    for mname, idx in ledger.groupby("model").groups.items():
        eq = INITIAL_EQUITY
        for i in idx:
            if bool(ledger.loc[i, "before_cutoff"]):
                eq += float(ledger.loc[i, "net_pnl"])
            ledger.loc[i, "equity_after"] = round(eq, 2)

    ledger.to_csv(PAPER_LEDGER_CSV, index=False)
    ledger.to_parquet(PAPER_LEDGER_PARQUET, index=False)
    print(f"[ledger] Settled {len(ledger)} ledger rows ({ledger['target_date'].nunique()} days) -> {PAPER_LEDGER_CSV}")
    return ledger


def main() -> None:
    parser = argparse.ArgumentParser(description="Settle ICE Sugar No. 11 paper trades.")
    parser.add_argument("--reset-clean", action="store_true", help="Wipe offline dry-run rows to start cleanly at $100,000.00.")
    args = parser.parse_args()
    if args.reset_clean:
        _write_clean_ledger()
        return
    settle_paper_trades()


if __name__ == "__main__":
    main()
