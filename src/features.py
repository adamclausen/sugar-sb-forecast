"""Cutoff-aligned, leak-free feature pipeline for ICE Sugar No. 11 (SB=F).

Anti-leakage guarantees:
1. All price/FX/energy features at row `t` use observations strictly <= `t` close (1:00 PM ET).
2. Weather archive observations are lagged to `date <= t - 1 day` (avoids same-day UTC close overlap).
3. CFTC COT reports (Tuesday snapshot, Friday 3:30 PM ET release) are available only at
   `available_date = release_date + 1 day` so Friday's release enters Monday's close (`>= Sat`).
4. Targets (`r_fwd_1d`, `r_fwd_5d`) are strictly forward-shifted and NEVER included in feature lists.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import (
    COT_PARQUET,
    FEATURES_PARQUET,
    MARKET_PARQUET,
    PROCESSED_DIR,
    WEATHER_FCST_PARQUET,
    WEATHER_HIST_PARQUET,
)


MODEL_A_FEATURES = [
    # SB momentum & mean-reversion (returns/ratios only, never raw levels)
    "sb_ret_1d", "sb_ret_5d", "sb_ret_10d", "sb_ret_20d", "sb_ret_60d",
    "sb_intraday_range", "sb_close_pos",
    "sb_rvol_5d", "sb_rvol_20d", "sb_rvol_60d", "sb_atr_14_pct",
    "sb_zscore_20d", "sb_zscore_60d", "sb_vol_ratio_20d",
    # Energy / ethanol parity & FX nexus
    "sb_brl_ret_1d", "sb_brl_ret_5d", "sb_brl_ret_20d", "sb_brl_zscore_60d",
    "sb_rb_ratio_ret_5d", "sb_rb_ratio_ret_20d", "sb_rb_ratio_zscore_60d",
    "bz_ret_1d", "bz_ret_5d", "bz_ret_20d",
    "cl_ret_1d", "cl_ret_5d", "cl_ret_20d",
    "rb_ret_1d", "rb_ret_5d", "rb_ret_20d",
    "zc_ret_1d", "zc_ret_5d", "zc_ret_20d",
    "usdbrl_ret_1d", "usdbrl_ret_5d", "usdbrl_ret_20d", "usdbrl_zscore_60d",
    "dxy_ret_1d", "dxy_ret_5d", "dxy_ret_20d",
    "corr_sb_rb_20d", "corr_sb_usdbrl_20d", "corr_sb_bz_20d",
    # Seasonality (cyclical)
    "doy_sin", "doy_cos", "dow",
]

WEATHER_FEATURES = [
    "wx_brazil_cs_precip_7d", "wx_brazil_cs_precip_30d", "wx_brazil_cs_precip_30d_anom",
    "wx_brazil_cs_temp_max_7d", "wx_brazil_cs_temp_mean_7d_anom",
    "wx_brazil_cs_et0_7d", "wx_brazil_cs_soil_7d",
    "wx_india_precip_7d", "wx_india_precip_30d", "wx_india_precip_30d_anom",
    "wx_india_temp_max_7d",
    "wx_thailand_precip_7d", "wx_thailand_precip_30d", "wx_thailand_precip_30d_anom",
    "wx_thailand_temp_max_7d",
]

COT_FEATURES = [
    "cot_mm_net_pct_oi",
    "cot_mm_net_chg_1w",
    "cot_mm_net_chg_4w",
    "cot_mm_pct_oi_pctile_52w",
    "cot_prod_merc_net_pct_oi",
    "cot_crowded_long",
    "cot_crowded_short",
]

FEATURE_SETS = {
    "Model_A": MODEL_A_FEATURES,
    "Model_B": MODEL_A_FEATURES + WEATHER_FEATURES,
    "Model_C": MODEL_A_FEATURES + COT_FEATURES,
    "ENS_ABC": MODEL_A_FEATURES + WEATHER_FEATURES + COT_FEATURES,
}


def _safe_zscore(s: pd.Series, window: int) -> pd.Series:
    mu = s.rolling(window, min_periods=max(5, window // 3)).mean()
    sd = s.rolling(window, min_periods=max(5, window // 3)).std()
    return (s - mu) / sd.replace(0, np.nan)


def _build_region_weather(weather_hist: pd.DataFrame, weather_fcst: pd.DataFrame) -> pd.DataFrame:
    frames = [f for f in [weather_hist, weather_fcst] if not f.empty]
    if not frames:
        return pd.DataFrame()

    wx = pd.concat(frames, ignore_index=True)
    wx["date"] = pd.to_datetime(wx["date"]).dt.normalize()
    for c in ["temperature_2m_mean", "temperature_2m_max", "precipitation_sum", "et0_fao_evapotranspiration", "soil_moisture_0_to_7cm_mean", "weight"]:
        if c in wx.columns:
            wx[c] = pd.to_numeric(wx[c], errors="coerce")

    # Prefer archive observations over forecast where both exist (keep first after sorting archive first)
    wx = wx.sort_values(["station_id", "date"]).drop_duplicates(subset=["station_id", "date"], keep="first")

    # Weighted average per region & date
    region_frames = []
    for region, grp in wx.groupby("region"):
        rows = []
        for dt, dgrp in grp.groupby("date"):
            w = dgrp["weight"].fillna(1.0).to_numpy(dtype=float)
            rec = {"date": dt}
            for col in ["temperature_2m_mean", "temperature_2m_max", "precipitation_sum", "et0_fao_evapotranspiration", "soil_moisture_0_to_7cm_mean"]:
                vals = dgrp[col].to_numpy(dtype=float)
                valid = np.isfinite(vals)
                rec[col] = float(np.average(vals[valid], weights=w[valid])) if valid.any() else np.nan
            rows.append(rec)
        rdf = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
        rdf["month"] = rdf["date"].dt.month

        # Rolling windows
        rdf[f"wx_{region}_precip_7d"] = rdf["precipitation_sum"].rolling(7, min_periods=3).sum()
        rdf[f"wx_{region}_precip_30d"] = rdf["precipitation_sum"].rolling(30, min_periods=10).sum()
        rdf[f"wx_{region}_temp_mean_7d"] = rdf["temperature_2m_mean"].rolling(7, min_periods=3).mean()
        rdf[f"wx_{region}_temp_max_7d"] = rdf["temperature_2m_max"].rolling(7, min_periods=3).max()
        rdf[f"wx_{region}_et0_7d"] = rdf["et0_fao_evapotranspiration"].rolling(7, min_periods=3).sum()
        rdf[f"wx_{region}_soil_7d"] = rdf["soil_moisture_0_to_7cm_mean"].rolling(7, min_periods=3).mean()

        # Strictly causal monthly climatology anomalies (expanding mean of prior observations shifted 30 days)
        prior_p30 = rdf.groupby("month")[f"wx_{region}_precip_30d"].transform(
            lambda s: s.shift(30).expanding(min_periods=15).mean()
        )
        prior_t7 = rdf.groupby("month")[f"wx_{region}_temp_mean_7d"].transform(
            lambda s: s.shift(30).expanding(min_periods=15).mean()
        )
        # Fallback to rolling 365-day shift if early history has NaN
        rdf[f"wx_{region}_precip_30d_anom"] = rdf[f"wx_{region}_precip_30d"] - prior_p30.fillna(
            rdf[f"wx_{region}_precip_30d"].rolling(365, min_periods=60).mean()
        )
        rdf[f"wx_{region}_temp_mean_7d_anom"] = rdf[f"wx_{region}_temp_mean_7d"] - prior_t7.fillna(
            rdf[f"wx_{region}_temp_mean_7d"].rolling(365, min_periods=60).mean()
        )

        keep_cols = ["date"] + [c for c in rdf.columns if c.startswith(f"wx_{region}_")]
        region_frames.append(rdf[keep_cols])

    merged = region_frames[0]
    for rf in region_frames[1:]:
        merged = pd.merge(merged, rf, on="date", how="outer")

    # Anti-leakage: shift weather availability forward by 1 day so trade date `t` only sees `<= t-1`
    merged["available_date"] = (merged["date"] + pd.Timedelta(days=1)).astype("datetime64[ns]")
    merged = merged.sort_values("available_date").reset_index(drop=True)
    return merged


def _build_cot_features(cot: pd.DataFrame) -> pd.DataFrame:
    if cot.empty:
        return pd.DataFrame()
    df = cot.copy()
    df["report_date"] = pd.to_datetime(df["report_date"]).dt.normalize()
    df["release_date"] = pd.to_datetime(df["release_date"]).dt.normalize()
    df = df.sort_values("release_date").drop_duplicates(subset=["release_date"], keep="last").reset_index(drop=True)

    # Anti-leakage: Friday 3:30 PM ET release is AFTER 1:00 PM ET SB settlement.
    # Make available on Saturday (+1 day) so Monday's close is the first row seeing it.
    df["available_date"] = (df["release_date"] + pd.Timedelta(days=1)).astype("datetime64[ns]")
    df["cot_mm_net_pct_oi"] = df["mm_net_pct_oi"]
    df["cot_mm_net_chg_1w"] = df["mm_net_pct_oi"].diff(1)
    df["cot_mm_net_chg_4w"] = df["mm_net_pct_oi"].diff(4)
    df["cot_mm_pct_oi_pctile_52w"] = df["mm_net_pct_oi"].rolling(52, min_periods=12).apply(
        lambda x: float(pd.Series(x).rank(pct=True).iloc[-1]), raw=False
    )
    df["cot_prod_merc_net_pct_oi"] = df["prod_merc_net_pct_oi"]
    df["cot_crowded_long"] = (df["cot_mm_pct_oi_pctile_52w"] >= 0.90).astype(float)
    df["cot_crowded_short"] = (df["cot_mm_pct_oi_pctile_52w"] <= 0.10).astype(float)
    df["cot_mm_net"] = df["mm_net"]
    df["cot_open_interest"] = df["open_interest"]
    keep = [
        "available_date", "report_date", "release_date",
        "cot_mm_net", "cot_open_interest",
        "cot_mm_net_pct_oi", "cot_mm_net_chg_1w", "cot_mm_net_chg_4w",
        "cot_mm_pct_oi_pctile_52w", "cot_prod_merc_net_pct_oi",
        "cot_crowded_long", "cot_crowded_short",
    ]
    return df[keep].sort_values("available_date").reset_index(drop=True)


def build_features() -> pd.DataFrame:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    market = pd.read_parquet(MARKET_PARQUET)
    market["date"] = pd.to_datetime(market["date"]).dt.normalize()
    market = market.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)

    # Forward-fill auxiliary market series strictly from prior closes (<= t)
    aux_cols = [c for c in market.columns if c not in ("date", "ingested_at_utc") and not c.startswith("sb_")]
    market[aux_cols] = market[aux_cols].ffill()

    # Keep only SB trading days as the master modeling calendar
    df = market.loc[market["sb_close"].notna()].copy().reset_index(drop=True)
    # Clean any rare zero/negative prices
    df = df.loc[df["sb_close"] > 0].reset_index(drop=True)

    # --- Sugar momentum, intraday shape, volatility ---
    for h in (1, 5, 10, 20, 60):
        df[f"sb_ret_{h}d"] = df["sb_close"].pct_change(h)
    df["sb_log_ret_1d"] = np.log(df["sb_close"] / df["sb_close"].shift(1))

    prev_close = df["sb_close"].shift(1)
    tr = pd.concat([
        (df["sb_high"] - df["sb_low"]).abs(),
        (df["sb_high"] - prev_close).abs(),
        (df["sb_low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    df["sb_atr_14_pct"] = tr.rolling(14, min_periods=5).mean() / df["sb_close"]
    df["sb_intraday_range"] = (df["sb_high"] - df["sb_low"]) / df["sb_close"]
    hl = (df["sb_high"] - df["sb_low"]).replace(0, np.nan)
    df["sb_close_pos"] = (df["sb_close"] - df["sb_low"]) / hl
    df["sb_rvol_5d"] = df["sb_ret_1d"].rolling(5, min_periods=3).std()
    df["sb_rvol_20d"] = df["sb_ret_1d"].rolling(20, min_periods=10).std()
    df["sb_rvol_60d"] = df["sb_ret_1d"].rolling(60, min_periods=20).std()
    df["sb_zscore_20d"] = _safe_zscore(df["sb_close"], 20)
    df["sb_zscore_60d"] = _safe_zscore(df["sb_close"], 60)
    if "sb_volume" in df.columns:
        df["sb_vol_ratio_20d"] = df["sb_volume"] / df["sb_volume"].rolling(20, min_periods=5).mean().replace(0, np.nan)
    else:
        df["sb_vol_ratio_20d"] = np.nan

    # --- Energy / ethanol parity & FX proxies ---
    for prefix in ("bz", "cl", "rb", "zc", "usdbrl", "dxy"):
        col = f"{prefix}_close"
        if col in df.columns:
            for h in (1, 5, 20):
                df[f"{prefix}_ret_{h}d"] = df[col].pct_change(h)
        else:
            for h in (1, 5, 20):
                df[f"{prefix}_ret_{h}d"] = np.nan

    # Brazil export revenue proxy: SB priced in BRL (¢/lb * USD/BRL)
    df["sb_brl"] = df["sb_close"] * df["usdbrl_close"]
    df["sb_brl_ret_1d"] = df["sb_brl"].pct_change(1)
    df["sb_brl_ret_5d"] = df["sb_brl"].pct_change(5)
    df["sb_brl_ret_20d"] = df["sb_brl"].pct_change(20)
    df["sb_brl_zscore_60d"] = _safe_zscore(df["sb_brl"], 60)
    df["usdbrl_zscore_60d"] = _safe_zscore(df["usdbrl_close"], 60)

    # Sugar / RBOB ethanol-parity proxy ratio (SB in ¢/lb divided by RB in ¢/gal)
    df["sb_rb_ratio"] = df["sb_close"] / (df["rb_close"].replace(0, np.nan) * 100.0)
    df["sb_rb_ratio_ret_5d"] = df["sb_rb_ratio"].pct_change(5)
    df["sb_rb_ratio_ret_20d"] = df["sb_rb_ratio"].pct_change(20)
    df["sb_rb_ratio_zscore_60d"] = _safe_zscore(df["sb_rb_ratio"], 60)

    # Rolling 20-day correlations with key macro drivers
    df["corr_sb_rb_20d"] = df["sb_ret_1d"].rolling(20, min_periods=10).corr(df["rb_ret_1d"])
    df["corr_sb_usdbrl_20d"] = df["sb_ret_1d"].rolling(20, min_periods=10).corr(df["usdbrl_ret_1d"])
    df["corr_sb_bz_20d"] = df["sb_ret_1d"].rolling(20, min_periods=10).corr(df["bz_ret_1d"])

    # --- Calendar / seasonality ---
    doy = df["date"].dt.day_of_year.astype(float)
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df["dow"] = df["date"].dt.day_of_week.astype(float)
    df["date"] = df["date"].astype("datetime64[ns]")

    # --- Weather (lagged strictly <= t-1) ---
    wx_hist = pd.read_parquet(WEATHER_HIST_PARQUET) if WEATHER_HIST_PARQUET.exists() else pd.DataFrame()
    wx_fcst = pd.read_parquet(WEATHER_FCST_PARQUET) if WEATHER_FCST_PARQUET.exists() else pd.DataFrame()
    wx_reg = _build_region_weather(wx_hist, wx_fcst)
    if not wx_reg.empty:
        df = pd.merge_asof(
            df.sort_values("date"),
            wx_reg.drop(columns=["date"]).sort_values("available_date"),
            left_on="date",
            right_on="available_date",
            direction="backward",
            tolerance=pd.Timedelta(days=10),
        ).drop(columns=["available_date"])
    else:
        for c in WEATHER_FEATURES:
            df[c] = np.nan

    # --- Season-aware Crop Stress features (month-specific, signed so + = bullish supply risk) ---
    mo = df["date"].dt.month
    br_a = df.get("wx_brazil_cs_precip_30d_anom", pd.Series(np.nan, index=df.index))
    in_a = df.get("wx_india_precip_30d_anom", pd.Series(np.nan, index=df.index))
    th_a = df.get("wx_thailand_precip_30d_anom", pd.Series(np.nan, index=df.index))

    # Brazil CS: Harvest Apr-Nov (wet = bullish delay); Growing Dec-Mar (dry = bullish stress)
    df["wx_br_harvest_wet"] = np.where(mo.isin([4, 5, 6, 7, 8, 9, 10, 11]), np.maximum(0.0, br_a.fillna(0.0)), 0.0)
    df["wx_br_grow_dry"] = np.where(mo.isin([12, 1, 2, 3]), np.maximum(0.0, -br_a.fillna(0.0)), 0.0)
    df["wx_br_stress"] = df["wx_br_harvest_wet"] + df["wx_br_grow_dry"]

    # India: Monsoon Jun-Sep (dry = bullish crop loss/ban risk); Harvest Nov-Apr (wet = bullish delay)
    df["wx_in_monsoon_dry"] = np.where(mo.isin([6, 7, 8, 9]), np.maximum(0.0, -in_a.fillna(0.0)), 0.0)
    df["wx_in_harvest_wet"] = np.where(mo.isin([11, 12, 1, 2, 3, 4]), np.maximum(0.0, in_a.fillna(0.0)), 0.0)
    df["wx_in_stress"] = df["wx_in_monsoon_dry"] + df["wx_in_harvest_wet"]

    # Thailand: Growing May-Oct (dry = bullish stress); Harvest Nov-Apr (wet = bullish delay)
    df["wx_th_grow_dry"] = np.where(mo.isin([5, 6, 7, 8, 9, 10]), np.maximum(0.0, -th_a.fillna(0.0)), 0.0)
    df["wx_th_harvest_wet"] = np.where(mo.isin([11, 12, 1, 2, 3, 4]), np.maximum(0.0, th_a.fillna(0.0)), 0.0)
    df["wx_th_stress"] = df["wx_th_grow_dry"] + df["wx_th_harvest_wet"]

    # Growing-season ET0 heat stress (Brazil CS Dec-Mar) & root-zone soil deficit (Thailand May-Oct)
    if "wx_brazil_cs_et0_7d" in df.columns:
        br_et0_z = _safe_zscore(df["wx_brazil_cs_et0_7d"], 90).fillna(0.0)
        df["wx_br_et0_stress"] = np.where(mo.isin([12, 1, 2, 3]), np.maximum(0.0, br_et0_z), 0.0)
    else:
        df["wx_br_et0_stress"] = 0.0

    if "wx_thailand_soil_7d" in df.columns:
        th_soil_z = _safe_zscore(df["wx_thailand_soil_7d"], 90).fillna(0.0)
        df["wx_th_soil_def"] = np.where(mo.isin([5, 6, 7, 8, 9, 10]), np.maximum(0.0, -th_soil_z), 0.0)
    else:
        df["wx_th_soil_def"] = 0.0

    # --- CFTC COT (strictly lagged to Saturday after Friday 3:30 PM ET release) ---
    cot_raw = pd.read_parquet(COT_PARQUET) if COT_PARQUET.exists() else pd.DataFrame()
    cot_feat = _build_cot_features(cot_raw)
    if not cot_feat.empty:
        df = pd.merge_asof(
            df.sort_values("date"),
            cot_feat.sort_values("available_date"),
            left_on="date",
            right_on="available_date",
            direction="backward",
            tolerance=pd.Timedelta(days=21),
        ).rename(columns={"available_date": "cot_available_date", "report_date": "cot_report_date", "release_date": "cot_release_date"})
    else:
        for c in COT_FEATURES:
            df[c] = np.nan

    # --- Forward targets (NEVER in FEATURE_SETS) ---
    df["r_fwd_1d"] = df["sb_close"].shift(-1) / df["sb_close"] - 1.0
    df["r_fwd_5d"] = df["sb_close"].shift(-5) / df["sb_close"] - 1.0
    df["r_fwd_20d"] = df["sb_close"].shift(-20) / df["sb_close"] - 1.0
    df["log_r_fwd_1d"] = np.log(df["sb_close"].shift(-1) / df["sb_close"])
    df["delta_cent_fwd_1d"] = df["sb_close"].shift(-1) - df["sb_close"]
    df["is_tail_move_1d"] = (df["r_fwd_1d"].abs() > 2.0 * df["sb_rvol_20d"]).astype(float)
    df.loc[df["r_fwd_1d"].isna() | df["sb_rvol_20d"].isna(), "is_tail_move_1d"] = np.nan

    # Replace inf with NaN
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)

    df = df.sort_values("date").reset_index(drop=True)
    df.to_parquet(FEATURES_PARQUET, index=False)

    print(
        f"[features] Built {len(df)} trading days x {len(df.columns)} cols "
        f"[{df['date'].min().date()} -> {df['date'].max().date()}] -> {FEATURES_PARQUET}"
    )
    print(f"  - Latest SB close: {df['sb_close'].iloc[-1]:.2f} ¢/lb | SB/RB ratio: {df['sb_rb_ratio'].iloc[-1]:.4f} | SB*BRL: {df['sb_brl'].iloc[-1]:.2f}")
    if "cot_mm_net_pct_oi" in df.columns and df["cot_mm_net_pct_oi"].notna().any():
        print(f"  - Latest lagged COT MM % OI: {df['cot_mm_net_pct_oi'].dropna().iloc[-1]:.3f} (release: {df['cot_release_date'].dropna().iloc[-1].date()})")
    return df


def main() -> None:
    build_features()


if __name__ == "__main__":
    main()
