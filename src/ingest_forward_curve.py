"""Fetch live ICE Sugar No. 11 Forward Curve (H/K/N/V active contracts) via yfinance.

Tracks contango vs. backwardation (front-month minus deferred) as a live physical-tightness monitor.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import pandas as pd
import yfinance as yf

from config import DATA_DIR

CURVE_DIR = DATA_DIR / "raw" / "market"
CURVE_JSON = CURVE_DIR / "sb_forward_curve.json"
CURVE_HISTORY_CSV = CURVE_DIR / "sb_forward_curve_history.csv"

# Active ICE Sugar No. 11 contract cycle (Mar=H, May=K, Jul=N, Oct=V)
def _candidate_contracts(now_year: int) -> list[tuple[str, str]]:
    yy = now_year % 100
    yy1 = (now_year + 1) % 100
    return [
        (f"SBH{yy1:02d}.NYB", f"Mar '{yy1:02d}"),
        (f"SBK{yy1:02d}.NYB", f"May '{yy1:02d}"),
        (f"SBN{yy1:02d}.NYB", f"Jul '{yy1:02d}"),
        (f"SBV{yy1:02d}.NYB", f"Oct '{yy1:02d}"),
        (f"SBH{(now_year + 2) % 100:02d}.NYB", f"Mar '{(now_year + 2) % 100:02d}"),
    ]


def fetch_forward_curve() -> dict:
    CURVE_DIR.mkdir(parents=True, exist_ok=True)
    now_year = datetime.now(timezone.utc).year
    points = []
    for ticker, label in _candidate_contracts(now_year):
        try:
            df = yf.download(ticker, period="1mo", interval="1d", auto_adjust=False, progress=False, threads=False)
            if df is None or df.empty:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [c[0] for c in df.columns]
            close_s = pd.to_numeric(df["Close"], errors="coerce").dropna()
            if close_s.empty:
                continue
            points.append({
                "ticker": ticker,
                "label": label,
                "close": round(float(close_s.iloc[-1]), 2),
                "as_of": pd.Timestamp(close_s.index[-1]).strftime("%Y-%m-%d"),
            })
        except Exception as exc:
            print(f"[curve] warning {ticker}: {exc}")

    structure = "UNKNOWN"
    spread = None
    if len(points) >= 2:
        spread = round(points[0]["close"] - points[1]["close"], 2)
        if spread > 0.05:
            structure = "BACKWARDATION (Tight Front)"
        elif spread < -0.05:
            structure = "CONTANGO (Carry / Ample Supply)"
        else:
            structure = "FLAT"

    payload = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "structure": structure,
        "front_minus_second_cent": spread,
        "contracts": points,
    }
    with open(CURVE_JSON, "w") as fh:
        json.dump(payload, fh, indent=2)
    _append_history_snapshot(payload)
    print(f"[curve] {len(points)} contracts | {structure} | front-2nd={spread} ¢/lb -> {CURVE_JSON}")
    return payload


def _append_history_snapshot(payload: dict) -> None:
    """Append & deduplicate daily forward-curve snapshot so we accumulate backtestable history."""
    contracts = payload.get("contracts") or []
    if not contracts:
        return
    as_of = str(contracts[0].get("as_of") or datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    c1 = contracts[0]["close"] if len(contracts) >= 1 else None
    c2 = contracts[1]["close"] if len(contracts) >= 2 else None
    c3 = contracts[2]["close"] if len(contracts) >= 3 else None
    c4 = contracts[3]["close"] if len(contracts) >= 4 else None
    row = {
        "as_of": as_of,
        "front_ticker": contracts[0]["ticker"],
        "front_close": c1,
        "second_ticker": contracts[1]["ticker"] if len(contracts) >= 2 else "",
        "second_close": c2,
        "third_ticker": contracts[2]["ticker"] if len(contracts) >= 3 else "",
        "third_close": c3,
        "fourth_ticker": contracts[3]["ticker"] if len(contracts) >= 4 else "",
        "fourth_close": c4,
        "front_minus_second_cent": payload.get("front_minus_second_cent"),
        "front_minus_third_cent": round(c1 - c3, 2) if (c1 is not None and c3 is not None) else None,
        "structure": payload.get("structure", "UNKNOWN"),
        "captured_at_utc": payload.get("updated_at_utc"),
    }
    new_df = pd.DataFrame([row])
    if CURVE_HISTORY_CSV.exists():
        old_df = pd.read_csv(CURVE_HISTORY_CSV)
        combined = pd.concat([old_df, new_df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["as_of", "front_ticker"], keep="last")
        combined = combined.sort_values("as_of").reset_index(drop=True)
    else:
        combined = new_df
    combined.to_csv(CURVE_HISTORY_CSV, index=False)
    print(f"[curve] snapshot saved -> {CURVE_HISTORY_CSV} ({len(combined)} total rows)")


if __name__ == "__main__":
    fetch_forward_curve()
