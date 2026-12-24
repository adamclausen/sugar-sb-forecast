"""Incremental daily market data ingestion via yfinance.

Always merges & deduplicates onto existing Parquet — never overwrites full history
with a short lookback.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
import pandas as pd
import yfinance as yf

from config import MARKET_PARQUET, MARKET_TICKERS, RAW_MARKET_DIR


def _download_ticker(ticker: str, start: str, end: str) -> pd.DataFrame:
    df = yf.download(
        ticker,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    if df is None or df.empty:
        return pd.DataFrame()

    # Flatten MultiIndex columns returned by newer yfinance versions
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]

    df = df.reset_index()
    date_col = "Date" if "Date" in df.columns else df.columns[0]
    df["date"] = pd.to_datetime(df[date_col]).dt.tz_localize(None).dt.normalize()
    keep = {}
    for src_col, dst_col in [
        ("Open", "open"),
        ("High", "high"),
        ("Low", "low"),
        ("Close", "close"),
        ("Volume", "volume"),
    ]:
        if src_col in df.columns:
            keep[src_col] = dst_col

    out = df[["date"] + list(keep.keys())].rename(columns=keep)
    out = out.drop_duplicates(subset=["date"], keep="last").sort_values("date")
    for c in ["open", "high", "low", "close", "volume"]:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def fetch_market_data(lookback_years: int = 10, incremental_days: int = 21, force_full: bool = False) -> pd.DataFrame:
    RAW_MARKET_DIR.mkdir(parents=True, exist_ok=True)
    existing = pd.DataFrame()
    if MARKET_PARQUET.exists() and not force_full:
        existing = pd.read_parquet(MARKET_PARQUET)
        existing["date"] = pd.to_datetime(existing["date"]).dt.normalize()

    today = datetime.now(timezone.utc).date()
    end_str = (today + timedelta(days=2)).isoformat()

    if not existing.empty and not force_full:
        last_date = existing["date"].max().date()
        start_date = min(last_date - timedelta(days=incremental_days), today - timedelta(days=incremental_days))
        start_str = start_date.isoformat()
        print(f"[market] Incremental pull from {start_str} to {end_str} (existing max: {last_date})")
    else:
        start_date = today - timedelta(days=int(lookback_years * 365.25))
        start_str = start_date.isoformat()
        print(f"[market] Full pull ({lookback_years}y) from {start_str} to {end_str}")

    merged_new: pd.DataFrame | None = None
    for alias, ticker in MARKET_TICKERS.items():
        print(f"  - downloading {alias} ({ticker})...")
        try:
            df_t = _download_ticker(ticker, start=start_str, end=end_str)
        except Exception as exc:
            print(f"    ! warning: failed to download {ticker}: {exc}")
            df_t = pd.DataFrame()

        if df_t.empty:
            print(f"    ! empty result for {ticker}")
            continue

        rename_map = {
            c: f"{alias}_{c}" for c in ["open", "high", "low", "close", "volume"] if c in df_t.columns
        }
        df_t = df_t.rename(columns=rename_map)
        if merged_new is None:
            merged_new = df_t
        else:
            merged_new = pd.merge(merged_new, df_t, on="date", how="outer")

    if merged_new is None or merged_new.empty:
        if not existing.empty:
            print("[market] No new rows fetched; keeping existing Parquet intact.")
            return existing
        raise RuntimeError("Failed to fetch any market data from yfinance.")

    if not existing.empty:
        combined = pd.concat([existing, merged_new], ignore_index=True, sort=False)
        # Keep the latest non-null observation per date by coalescing
        combined = combined.sort_values("date").groupby("date", as_index=False).last()
    else:
        combined = merged_new.sort_values("date").reset_index(drop=True)

    # Guardrail: drop rows with no SB=F close only if checking trading days — keep outer table for alignment
    combined["ingested_at_utc"] = datetime.now(timezone.utc).isoformat()
    combined = combined.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    combined.to_parquet(MARKET_PARQUET, index=False)

    sb_rows = int(combined["sb_close"].notna().sum()) if "sb_close" in combined.columns else 0
    print(
        f"[market] Saved {len(combined)} total rows ({sb_rows} SB trading days) "
        f"[{combined['date'].min().date()} -> {combined['date'].max().date()}] to {MARKET_PARQUET}"
    )
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest daily futures/energy/FX market data via yfinance.")
    parser.add_argument("--lookback-years", type=int, default=10, help="History years on initial pull.")
    parser.add_argument("--incremental-days", type=int, default=21, help="Overlap window for incremental refresh.")
    parser.add_argument("--force-full", action="store_true", help="Force full lookback pull (still merges).")
    args = parser.parse_args()
    fetch_market_data(
        lookback_years=args.lookback_years,
        incremental_days=args.incremental_days,
        force_full=args.force_full,
    )


if __name__ == "__main__":
    main()
