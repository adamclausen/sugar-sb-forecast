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
    print(f"[curve] {len(points)} contracts | {structure} | front-2nd={spread} ¢/lb -> {CURVE_JSON}")
    return payload


if __name__ == "__main__":
    fetch_forward_curve()
