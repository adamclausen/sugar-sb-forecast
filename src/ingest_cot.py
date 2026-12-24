"""CFTC Disaggregated Futures-Only Commitments of Traders (COT) ingestion for Sugar No. 11.

Anti-leakage rule:
  CFTC reports positions as of Tuesday close (`report_date`), but releases them on
  Friday 3:30 PM ET (`release_date = report_date + 3 calendar days`).
  Features MUST strictly join on `release_date` (available after Friday 3:30 PM ET,
  so usable for Monday's trade / next close strictly >= release_date).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import io
import zipfile
import pandas as pd
import requests

from config import CFTC_SUGAR_CODE, COT_PARQUET, RAW_COT_DIR

CFTC_URL_TEMPLATE = "https://www.cftc.gov/files/dea/history/fut_disagg_txt_{year}.zip"


def _fetch_year(year: int) -> pd.DataFrame:
    url = CFTC_URL_TEMPLATE.format(year=year)
    r = requests.get(url, timeout=60)
    if r.status_code == 404:
        print(f"    ! CFTC archive not yet published for {year} (404)")
        return pd.DataFrame()
    r.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        txt_names = [n for n in zf.namelist() if n.lower().endswith((".txt", ".csv"))]
        if not txt_names:
            return pd.DataFrame()
        with zf.open(txt_names[0]) as fh:
            df = pd.read_csv(fh, low_memory=False)

    # Normalize column names
    df.columns = [c.strip() for c in df.columns]
    code_col = "CFTC_Contract_Market_Code"
    name_col = "Market_and_Exchange_Names"
    if code_col not in df.columns:
        return pd.DataFrame()

    codes = df[code_col].astype(str).str.strip().str.zfill(6)
    mask = codes == CFTC_SUGAR_CODE
    if not mask.any() and name_col in df.columns:
        mask = df[name_col].astype(str).str.upper().str.contains("SUGAR NO. 11", na=False)

    sub = df.loc[mask].copy()
    if sub.empty:
        return pd.DataFrame()

    date_col = "Report_Date_as_YYYY-MM-DD" if "Report_Date_as_YYYY-MM-DD" in sub.columns else "As_of_Date_In_Form_YYMMDD"
    if date_col == "Report_Date_as_YYYY-MM-DD":
        sub["report_date"] = pd.to_datetime(sub[date_col]).dt.normalize()
    else:
        sub["report_date"] = pd.to_datetime(sub[date_col], format="%y%m%d").dt.normalize()

    # Strictly lag to Friday 3:30 PM ET release date (Tuesday + 3 days)
    sub["release_date"] = sub["report_date"] + pd.Timedelta(days=3)

    def _num(col_name: str) -> pd.Series:
        if col_name not in sub.columns:
            return pd.Series(pd.NA, index=sub.index, dtype="float64")
        return pd.to_numeric(sub[col_name], errors="coerce")

    out = pd.DataFrame({
        "report_date": sub["report_date"],
        "release_date": sub["release_date"],
        "open_interest": _num("Open_Interest_All"),
        "mm_long": _num("M_Money_Positions_Long_All"),
        "mm_short": _num("M_Money_Positions_Short_All"),
        "mm_spread": _num("M_Money_Positions_Spread_All"),
        "prod_merc_long": _num("Prod_Merc_Positions_Long_All"),
        "prod_merc_short": _num("Prod_Merc_Positions_Short_All"),
        "swap_long": _num("Swap_Positions_Long_All"),
        "swap_short": _num("Swap__Positions_Short_All"),
    })
    out["mm_net"] = out["mm_long"] - out["mm_short"]
    out["mm_net_pct_oi"] = out["mm_net"] / out["open_interest"].replace(0, pd.NA)
    out["prod_merc_net"] = out["prod_merc_long"] - out["prod_merc_short"]
    out["prod_merc_net_pct_oi"] = out["prod_merc_net"] / out["open_interest"].replace(0, pd.NA)
    out["swap_net"] = out["swap_long"] - out["swap_short"]
    out = out.drop_duplicates(subset=["report_date"], keep="last").sort_values("report_date")
    return out


def fetch_cot(lookback_years: int = 10, force_full: bool = False) -> pd.DataFrame:
    RAW_COT_DIR.mkdir(parents=True, exist_ok=True)
    existing = pd.DataFrame()
    if COT_PARQUET.exists() and not force_full:
        existing = pd.read_parquet(COT_PARQUET)
        existing["report_date"] = pd.to_datetime(existing["report_date"]).dt.normalize()
        existing["release_date"] = pd.to_datetime(existing["release_date"]).dt.normalize()

    current_year = datetime.now(timezone.utc).year
    if not existing.empty and not force_full:
        # Always refresh current and previous year to catch any late revisions or year rollover
        years = sorted({current_year - 1, current_year})
        print(f"[cot] Incremental CFTC COT pull for years: {years}")
    else:
        start_year = current_year - lookback_years
        years = list(range(start_year, current_year + 1))
        print(f"[cot] Full CFTC COT pull for years: {years[0]}..{years[-1]}")

    frames = []
    for y in years:
        print(f"  - fetching {y}...")
        try:
            df_y = _fetch_year(y)
            if not df_y.empty:
                frames.append(df_y)
                print(f"    ok: {len(df_y)} weekly reports")
        except Exception as exc:
            print(f"    ! failed for {y}: {exc}")

    if not frames:
        if not existing.empty:
            print("[cot] No new rows fetched; keeping existing Parquet intact.")
            return existing
        raise RuntimeError("Failed to fetch any CFTC COT data.")

    new_df = pd.concat(frames, ignore_index=True)
    if not existing.empty:
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df

    combined = combined.sort_values("report_date").drop_duplicates(subset=["report_date"], keep="last").reset_index(drop=True)
    combined["ingested_at_utc"] = datetime.now(timezone.utc).isoformat()
    combined.to_parquet(COT_PARQUET, index=False)
    print(
        f"[cot] Saved {len(combined)} weekly reports "
        f"[{combined['report_date'].min().date()} -> {combined['report_date'].max().date()}] "
        f"(latest release_date: {combined['release_date'].max().date()}) to {COT_PARQUET}"
    )
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest CFTC Disaggregated COT for Sugar No. 11.")
    parser.add_argument("--lookback-years", type=int, default=10)
    parser.add_argument("--force-full", action="store_true")
    args = parser.parse_args()
    fetch_cot(lookback_years=args.lookback_years, force_full=args.force_full)


if __name__ == "__main__":
    main()
