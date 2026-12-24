"""Ingest CEPEA/ESALQ Brazil hydrous ethanol & crystal sugar indicators via agrobr.

Note: CEPEA/ESALQ data is CC BY-NC 4.0 (attribution preserved).
Weekly hydrous ethanol observations are lagged strictly to `available_date = data + 1 day`
so Friday prints never leak into Friday's 1:00 PM ET SB settlement.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import pandas as pd

from config import DATA_DIR

CEPEA_DIR = DATA_DIR / "raw" / "cepea"
CEPEA_ETHANOL_PARQUET = CEPEA_DIR / "cepea_ethanol_weekly.parquet"


async def _fetch_all() -> pd.DataFrame:
    import agrobr

    df = await agrobr.cepea.indicador("etanol_hidratado", inicio="2016-12-01")
    out = pd.DataFrame({
        "date": pd.to_datetime(df["data"]).dt.tz_localize(None).dt.normalize().astype("datetime64[ns]"),
        "ethanol_brl_l": pd.to_numeric(df["valor"], errors="coerce"),
        "ethanol_usd_l": pd.to_numeric(df["valor_usd"], errors="coerce"),
        "unit": df["unidade"].astype(str),
        "region": df["praca"].astype(str),
        "source": "CEPEA/ESALQ (agrobr)",
    }).dropna(subset=["date", "ethanol_brl_l"])
    out["available_date"] = (out["date"] + pd.Timedelta(days=1)).astype("datetime64[ns]")
    out = out.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    return out


def fetch_cepea() -> pd.DataFrame:
    CEPEA_DIR.mkdir(parents=True, exist_ok=True)
    existing = pd.DataFrame()
    if CEPEA_ETHANOL_PARQUET.exists():
        existing = pd.read_parquet(CEPEA_ETHANOL_PARQUET)
        existing["date"] = pd.to_datetime(existing["date"]).dt.normalize().astype("datetime64[ns]")

    new_df = asyncio.run(_fetch_all())
    if not existing.empty:
        combined = pd.concat([existing, new_df], ignore_index=True)
        combined = combined.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    else:
        combined = new_df

    combined["ingested_at_utc"] = datetime.now(timezone.utc).isoformat()
    combined.to_parquet(CEPEA_ETHANOL_PARQUET, index=False)
    print(
        f"[cepea] Saved {len(combined)} weekly hydrous ethanol obs "
        f"[{combined['date'].min().date()} -> {combined['date'].max().date()}] "
        f"(latest: R${combined['ethanol_brl_l'].iloc[-1]:.4f}/L | ${combined['ethanol_usd_l'].iloc[-1]:.4f}/L) "
        f"-> {CEPEA_ETHANOL_PARQUET}"
    )
    return combined


if __name__ == "__main__":
    fetch_cepea()
