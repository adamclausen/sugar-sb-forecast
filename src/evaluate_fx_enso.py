"""Quick, honest out-of-sample test of USD/INR, USD/THB, and NOAA El Nino (ONI) vs current live Model_A.

Current live champion:
  MIX Ridge (5d+20d, +IN/TH Seasonal, 20d Hold, +-0.25 z deadzone)
  9 features: sb_ret_5d, sb_ret_20d, rb_ret_5d, rb_ret_20d, bz_ret_5d, usdbrl_ret_5d,
              sb_rb_ratio_zscore_60d, wx_in_stress, wx_th_grow_dry
  Benchmark OOS: Net +$10,283 | Sharpe +0.31 | MaxDD -$12,970 | 20d IC +0.0073
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import DOLLAR_PER_CENT, FEATURES_PARQUET, INITIAL_EQUITY, REPORTS_DIR, TOTAL_FRICTION_RT_USD

LIVE_9 = [
    "sb_ret_5d", "sb_ret_20d", "rb_ret_5d", "rb_ret_20d",
    "bz_ret_5d", "usdbrl_ret_5d", "sb_rb_ratio_zscore_60d",
    "wx_in_stress", "wx_th_grow_dry",
]


def _fetch_yf_close(ticker: str, start: str, end: str) -> pd.DataFrame:
    df = yf.download(ticker, start=start, end=end, interval="1d", auto_adjust=False, progress=False, threads=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df = df.reset_index()
    dc = "Date" if "Date" in df.columns else df.columns[0]
    out = pd.DataFrame({
        "date": pd.to_datetime(df[dc]).dt.tz_localize(None).dt.normalize().astype("datetime64[ns]"),
        "close": pd.to_numeric(df["Close"], errors="coerce"),
    }).dropna().drop_duplicates(subset=["date"], keep="last").sort_values("date")
    return out


def _fetch_noaa_oni() -> pd.DataFrame:
    """Fetch NOAA CPC Oceanic Nino Index (monthly 3-month running mean), strictly lagged +45 days
    so a month's final ONI value is NEVER available before it is actually published!
    """
    url = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
    r = requests.get(url, timeout=20)
    r.raise_for_status()
    seas_to_month = {
        "DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4, "AMJ": 5, "MJJ": 6,
        "JJA": 7, "JAS": 8, "ASO": 9, "SON": 10, "OND": 11, "NDJ": 12,
    }
    rows = []
    for line in r.text.splitlines()[1:]:
        parts = line.split()
        if len(parts) < 4 or parts[0] not in seas_to_month:
            continue
        yr = int(parts[1])
        mo = seas_to_month[parts[0]]
        anom = float(parts[3])
        # Available strictly 45 days after the center month start (post-publication)
        dt = pd.Timestamp(year=yr, month=mo, day=1) + pd.Timedelta(days=45)
        rows.append({"available_date": dt, "oni_anom": anom})
    out = pd.DataFrame(rows)
    out["available_date"] = out["available_date"].astype("datetime64[ns]")
    return out.sort_values("available_date").reset_index(drop=True)


def _make_ridge(alpha: float = 500.0) -> Pipeline:
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("reg", Ridge(alpha=alpha)),
    ])


def _eval_hold(d1: np.ndarray, b: np.ndarray, hold_days: int = 20, dz: float = 0.25) -> dict:
    pos = np.zeros(len(b), dtype=int)
    c = 0
    for i, x in enumerate(b):
        if i % hold_days == 0:
            c = 1 if x > dz else (-1 if x < -dz else 0)
        pos[i] = c
    prev = np.concatenate([[0], pos[:-1]])
    turns = np.abs(pos - prev) / 2.0
    pnl = pos * d1 * DOLLAR_PER_CENT - turns * TOTAL_FRICTION_RT_USD
    eq = INITIAL_EQUITY + np.cumsum(pnl)
    peak = np.maximum.accumulate(np.concatenate([[INITIAL_EQUITY], eq]))[1:]
    sd = np.std(pnl / INITIAL_EQUITY, ddof=1)
    sh = float((np.mean(pnl / INITIAL_EQUITY) / sd) * np.sqrt(252)) if sd > 1e-12 else 0.0
    return {
        "net_pnl": round(float(pnl.sum()), 2),
        "sharpe": round(sh, 3),
        "max_dd": round(float(np.min(eq - peak)), 2),
        "rt": round(float(turns.sum()), 1),
    }


def main() -> None:
    df = pd.read_parquet(FEATURES_PARQUET)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize().astype("datetime64[ns]")
    df = df.sort_values("date").reset_index(drop=True)

    start_s = df["date"].min().strftime("%Y-%m-%d")
    end_s = (df["date"].max() + pd.Timedelta(days=2)).strftime("%Y-%m-%d")

    print("[test] Downloading USDINR=X, USDTHB=X, and NOAA CPC ONI...")
    inr = _fetch_yf_close("USDINR=X", start_s, end_s).rename(columns={"close": "usdinr_close"})
    thb = _fetch_yf_close("USDTHB=X", start_s, end_s).rename(columns={"close": "usdthb_close"})
    oni = _fetch_noaa_oni()
    print(f"  - USDINR: {len(inr)} rows | USDTHB: {len(thb)} rows | NOAA ONI: {len(oni)} months (latest: {oni['available_date'].max().date()}, anom={oni['oni_anom'].iloc[-1]:+.2f})")

    df = df.merge(inr, on="date", how="left").merge(thb, on="date", how="left")
    df[["usdinr_close", "usdthb_close"]] = df[["usdinr_close", "usdthb_close"]].ffill()
    df["usdinr_ret_5d"] = df["usdinr_close"].pct_change(5)
    df["usdinr_ret_20d"] = df["usdinr_close"].pct_change(20)
    df["usdthb_ret_5d"] = df["usdthb_close"].pct_change(5)
    df["usdthb_ret_20d"] = df["usdthb_close"].pct_change(20)

    df = pd.merge_asof(df.sort_values("date"), oni, left_on="date", right_on="available_date", direction="backward").drop(columns=["available_date"])
    df["oni_pos_el_nino"] = np.maximum(0.0, df["oni_anom"].fillna(0.0))

    eval_df = df.dropna(subset=["sb_ret_60d", "sb_rvol_20d", "delta_cent_fwd_1d"]).reset_index(drop=True)

    print("\n=== Standalone Correlations (IC) with Forward SB Returns ===")
    for c in ["usdinr_ret_5d", "usdinr_ret_20d", "usdthb_ret_5d", "usdthb_ret_20d", "oni_anom", "oni_pos_el_nino"]:
        print(f"  {c:20s} | 5d IC={eval_df[c].corr(eval_df['r_fwd_5d']):+.4f} | 20d IC={eval_df[c].corr(eval_df['r_fwd_20d']):+.4f}")

    variants = {
        "Live_9 (+IN/TH Wx)": LIVE_9,
        "+ USD/INR (5d)": LIVE_9 + ["usdinr_ret_5d"],
        "+ USD/THB (5d)": LIVE_9 + ["usdthb_ret_5d"],
        "+ USD/INR & THB (5d)": LIVE_9 + ["usdinr_ret_5d", "usdthb_ret_5d"],
        "+ USD/INR & THB (20d)": LIVE_9 + ["usdinr_ret_20d", "usdthb_ret_20d"],
        "+ NOAA ONI (raw)": LIVE_9 + ["oni_anom"],
        "+ NOAA El Nino (>0)": LIVE_9 + ["oni_pos_el_nino"],
        "+ All (FX5d + ONI)": LIVE_9 + ["usdinr_ret_5d", "usdthb_ret_5d", "oni_anom"],
    }

    print("\n=== Embargoed Walk-Forward (MIX Ridge 5d+20d, 20d Hold / 15d Hold / 10d Hold) ===")
    results = []
    for name, cols in variants.items():
        rows = []
        for s in range(504, len(eval_df), 63):
            e = min(s + 63, len(eval_df))
            test = eval_df.iloc[s:e]
            t5 = eval_df.iloc[: max(0, s - 5)].dropna(subset=["r_fwd_5d"])
            t20 = eval_df.iloc[: max(0, s - 20)].dropna(subset=["r_fwd_20d"])
            p5 = _make_ridge().fit(t5[cols], t5["r_fwd_5d"].to_numpy()).predict(test[cols])
            p20 = _make_ridge().fit(t20[cols], t20["r_fwd_20d"].to_numpy()).predict(test[cols])
            for j in range(len(test)):
                r = test.iloc[j]
                rows.append((r["delta_cent_fwd_1d"], r["r_fwd_5d"], r["r_fwd_20d"], p5[j], p20[j]))
        wf = pd.DataFrame(rows, columns=["d1", "r5", "r20", "p5", "p20"])
        z5 = ((wf["p5"] - wf["p5"].expanding(20).mean().shift(1).fillna(0)) / wf["p5"].expanding(20).std().shift(1).replace(0, np.nan).fillna(1)).clip(-3, 3)
        z20 = ((wf["p20"] - wf["p20"].expanding(20).mean().shift(1).fillna(0)) / wf["p20"].expanding(20).std().shift(1).replace(0, np.nan).fillna(1)).clip(-3, 3)
        b = (0.4 * z5 + 0.6 * z20).to_numpy()
        ic5, ic20 = float(wf["p5"].corr(wf["r5"])), float(wf["p20"].corr(wf["r20"]))
        m10 = _eval_hold(wf["d1"].to_numpy(), b, 10, 0.25)
        m15 = _eval_hold(wf["d1"].to_numpy(), b, 15, 0.25)
        m20 = _eval_hold(wf["d1"].to_numpy(), b, 20, 0.25)
        print(
            f"{name:22s} | 5d={ic5:+.4f} 20d={ic20:+.4f} | "
            f"10d=${m10['net_pnl']:+7,.0f}({m10['sharpe']:+.2f}) | "
            f"15d=${m15['net_pnl']:+7,.0f}({m15['sharpe']:+.2f}) | "
            f"20d=${m20['net_pnl']:+7,.0f}({m20['sharpe']:+.2f}, DD=${m20['max_dd']:+7,.0f})"
        )
        results.append({"variant": name, "ic_5d": round(ic5, 4), "ic_20d": round(ic20, 4), "h10": m10, "h15": m15, "h20": m20})

    out = REPORTS_DIR / "fx_enso_test.json"
    with open(out, "w") as fh:
        json.dump({"results": results}, fh, indent=2)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
