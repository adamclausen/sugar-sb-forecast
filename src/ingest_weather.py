"""Open-Meteo weather ingestion for Brazil Center-South, India, and Thailand cane belts.

Pulls both historical archive observations (incremental merge/dedupe) and live 16-day forecast.
Zero API keys required.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import time
import pandas as pd
import requests

from config import (
    RAW_WEATHER_DIR,
    WEATHER_FCST_PARQUET,
    WEATHER_HIST_PARQUET,
    WEATHER_STATIONS,
)

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

DAILY_VARS = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "precipitation_sum",
    "et0_fao_evapotranspiration",
]


def _request_json(url: str, params: dict, retries: int = 3, timeout: int = 45) -> dict:
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except Exception as exc:
            last_err = exc
            wait = 2.0 * attempt
            print(f"    ! Open-Meteo retry {attempt}/{retries} after error: {exc} (sleeping {wait}s)")
            time.sleep(wait)
    raise RuntimeError(f"Open-Meteo request failed after {retries} attempts: {last_err}")


def _fetch_station_archive(station: dict, start_str: str, end_str: str) -> pd.DataFrame:
    params = {
        "latitude": station["lat"],
        "longitude": station["lon"],
        "start_date": start_str,
        "end_date": end_str,
        "daily": ",".join(DAILY_VARS + ["soil_moisture_0_to_7cm_mean"]),
        "timezone": "UTC",
    }
    try:
        payload = _request_json(ARCHIVE_URL, params=params)
    except Exception:
        # Fallback without soil_moisture_0_to_7cm_mean if unavailable
        params["daily"] = ",".join(DAILY_VARS)
        payload = _request_json(ARCHIVE_URL, params=params)

    daily = payload.get("daily", {})
    if not daily or "time" not in daily:
        return pd.DataFrame()

    df = pd.DataFrame(daily)
    df["date"] = pd.to_datetime(df["time"]).dt.normalize()
    df = df.drop(columns=["time"])
    df["station_id"] = station["id"]
    df["region"] = station["region"]
    df["weight"] = station["weight"]
    if "soil_moisture_0_to_7cm_mean" not in df.columns:
        df["soil_moisture_0_to_7cm_mean"] = pd.NA
    return df


def _fetch_station_forecast(station: dict) -> pd.DataFrame:
    params = {
        "latitude": station["lat"],
        "longitude": station["lon"],
        "daily": ",".join(DAILY_VARS),
        "hourly": "soil_moisture_0_to_7cm",
        "past_days": 14,
        "forecast_days": 16,
        "timezone": "UTC",
    }
    payload = _request_json(FORECAST_URL, params=params)
    daily = payload.get("daily", {})
    if not daily or "time" not in daily:
        return pd.DataFrame()

    df = pd.DataFrame(daily)
    df["date"] = pd.to_datetime(df["time"]).dt.normalize()
    df = df.drop(columns=["time"])

    hourly = payload.get("hourly", {})
    if hourly and "time" in hourly and "soil_moisture_0_to_7cm" in hourly:
        hdf = pd.DataFrame({"time": pd.to_datetime(hourly["time"]), "sm": hourly["soil_moisture_0_to_7cm"]})
        hdf["date"] = hdf["time"].dt.normalize()
        sm_daily = hdf.groupby("date", as_index=False)["sm"].mean().rename(
            columns={"sm": "soil_moisture_0_to_7cm_mean"}
        )
        df = pd.merge(df, sm_daily, on="date", how="left")
    else:
        df["soil_moisture_0_to_7cm_mean"] = pd.NA

    df["station_id"] = station["id"]
    df["region"] = station["region"]
    df["weight"] = station["weight"]
    df["forecast_issued_utc"] = datetime.now(timezone.utc).isoformat()
    return df


def fetch_weather(lookback_years: int = 10, incremental_days: int = 21, force_full: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    RAW_WEATHER_DIR.mkdir(parents=True, exist_ok=True)
    existing = pd.DataFrame()
    if WEATHER_HIST_PARQUET.exists() and not force_full:
        existing = pd.read_parquet(WEATHER_HIST_PARQUET)
        existing["date"] = pd.to_datetime(existing["date"]).dt.normalize()

    today = datetime.now(timezone.utc).date()
    # Open-Meteo archive lags ~2 days behind current UTC date
    end_date = today - timedelta(days=2)
    end_str = end_date.isoformat()

    if not existing.empty and not force_full:
        last_date = existing["date"].max().date()
        start_date = min(last_date - timedelta(days=incremental_days), end_date - timedelta(days=incremental_days))
        start_str = start_date.isoformat()
        print(f"[weather] Incremental archive pull from {start_str} to {end_str}")
    else:
        start_date = today - timedelta(days=int(lookback_years * 365.25))
        start_str = start_date.isoformat()
        print(f"[weather] Full archive pull ({lookback_years}y) from {start_str} to {end_str}")

    archive_frames = []
    forecast_frames = []
    for st in WEATHER_STATIONS:
        print(f"  - {st['name']} ({st['id']})...")
        try:
            adf = _fetch_station_archive(st, start_str, end_str)
            if not adf.empty:
                archive_frames.append(adf)
        except Exception as exc:
            print(f"    ! archive error for {st['id']}: {exc}")

        try:
            fdf = _fetch_station_forecast(st)
            if not fdf.empty:
                forecast_frames.append(fdf)
        except Exception as exc:
            print(f"    ! forecast error for {st['id']}: {exc}")

    # Merge archive
    if archive_frames:
        new_arch = pd.concat(archive_frames, ignore_index=True)
        for col in ["temperature_2m_mean", "temperature_2m_max", "precipitation_sum", "et0_fao_evapotranspiration", "soil_moisture_0_to_7cm_mean"]:
            if col in new_arch.columns:
                new_arch[col] = pd.to_numeric(new_arch[col], errors="coerce")
        if not existing.empty:
            hist = pd.concat([existing, new_arch], ignore_index=True)
            hist = hist.sort_values(["station_id", "date"]).drop_duplicates(subset=["station_id", "date"], keep="last")
        else:
            hist = new_arch.sort_values(["station_id", "date"]).drop_duplicates(subset=["station_id", "date"], keep="last")
        hist = hist.reset_index(drop=True)
        hist.to_parquet(WEATHER_HIST_PARQUET, index=False)
        print(
            f"[weather] Saved archive {len(hist)} station-days "
            f"[{hist['date'].min().date()} -> {hist['date'].max().date()}] to {WEATHER_HIST_PARQUET}"
        )
    else:
        hist = existing
        print("[weather] No new archive rows fetched; keeping existing Parquet intact.")

    # Merge forecast (keep latest snapshot per station/date)
    if forecast_frames:
        fcst = pd.concat(forecast_frames, ignore_index=True)
        for col in ["temperature_2m_mean", "temperature_2m_max", "precipitation_sum", "et0_fao_evapotranspiration", "soil_moisture_0_to_7cm_mean"]:
            if col in fcst.columns:
                fcst[col] = pd.to_numeric(fcst[col], errors="coerce")
        fcst = fcst.sort_values(["station_id", "date"]).drop_duplicates(subset=["station_id", "date"], keep="last").reset_index(drop=True)
        fcst.to_parquet(WEATHER_FCST_PARQUET, index=False)
        print(
            f"[weather] Saved forecast {len(fcst)} station-days "
            f"[{fcst['date'].min().date()} -> {fcst['date'].max().date()}] to {WEATHER_FCST_PARQUET}"
        )
    else:
        fcst = pd.read_parquet(WEATHER_FCST_PARQUET) if WEATHER_FCST_PARQUET.exists() else pd.DataFrame()
        print("[weather] Warning: no forecast rows fetched.")

    return hist, fcst


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Open-Meteo cane-belt weather data.")
    parser.add_argument("--lookback-years", type=int, default=10)
    parser.add_argument("--incremental-days", type=int, default=21)
    parser.add_argument("--force-full", action="store_true")
    args = parser.parse_args()
    fetch_weather(
        lookback_years=args.lookback_years,
        incremental_days=args.incremental_days,
        force_full=args.force_full,
    )


if __name__ == "__main__":
    main()
