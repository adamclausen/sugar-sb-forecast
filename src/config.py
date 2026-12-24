"""Central configuration for the ICE Sugar No. 11 (SB) Forecasting & Paper Trading Desk."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

# Directories
DATA_DIR = ROOT_DIR / "data"
RAW_MARKET_DIR = DATA_DIR / "raw" / "market"
RAW_WEATHER_DIR = DATA_DIR / "raw" / "weather"
RAW_COT_DIR = DATA_DIR / "raw" / "cot"
RAW_NEWS_DIR = DATA_DIR / "raw" / "news"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
DOCS_DIR = ROOT_DIR / "docs"

# Core Parquet / artifact paths
MARKET_PARQUET = RAW_MARKET_DIR / "market_daily.parquet"
WEATHER_HIST_PARQUET = RAW_WEATHER_DIR / "weather_daily.parquet"
WEATHER_FCST_PARQUET = RAW_WEATHER_DIR / "weather_forecast.parquet"
COT_PARQUET = RAW_COT_DIR / "cot_sugar_weekly.parquet"
NEWS_PARQUET = RAW_NEWS_DIR / "news_headlines.parquet"
FEATURES_PARQUET = PROCESSED_DIR / "features_daily.parquet"

SIGNALS_LOG_CSV = REPORTS_DIR / "signals_log.csv"
PAPER_LEDGER_CSV = REPORTS_DIR / "paper_ledger.csv"
PAPER_LEDGER_PARQUET = REPORTS_DIR / "paper_ledger.parquet"
ABLATION_JSON = REPORTS_DIR / "ablation_results.json"
BACKTEST_PARQUET = REPORTS_DIR / "walkforward_predictions.parquet"
BACKTEST_SUMMARY_JSON = REPORTS_DIR / "backtest_summary.json"
THRESHOLD_SWEEP_CSV = REPORTS_DIR / "threshold_sweep.csv"
RISK_BRIEF_JSON = REPORTS_DIR / "daily_risk_brief.json"
SHADOW_RACE_JSON = REPORTS_DIR / "shadow_race.json"
DASHBOARD_HTML = DOCS_DIR / "index.html"

# ICE Raw Sugar No. 11 (SB=F) Contract Specification
TARGET_SYMBOL = "SB=F"
CONTRACT_LBS = 112_000
DOLLAR_PER_CENT = 1_120.0   # 1.00 ¢/lb = $1,120.00
TICK_SIZE_CENT = 0.01       # 0.01 ¢/lb minimum price fluctuation
TICK_VALUE_USD = 11.20      # $11.20 per tick

# Settlement / Anti-Leakage Cutoff (US/Eastern)
SETTLEMENT_HOUR_ET = 13     # 1:00 PM ET
SETTLEMENT_MINUTE_ET = 0

# Paper Account & Friction Rules
INITIAL_EQUITY = 100_000.0
MAX_CONTRACTS = 1
COMMISSION_RT_USD = 15.00
SLIPPAGE_TICKS_RT = 2
SLIPPAGE_RT_USD = SLIPPAGE_TICKS_RT * TICK_VALUE_USD  # $22.40
TOTAL_FRICTION_RT_USD = COMMISSION_RT_USD + SLIPPAGE_RT_USD  # $37.40

# Market Tickers (yfinance)
MARKET_TICKERS = {
    "sb": "SB=F",       # ICE Sugar No. 11 (target)
    "bz": "BZ=F",       # Brent Crude Oil
    "cl": "CL=F",       # WTI Crude Oil
    "rb": "RB=F",       # RBOB Gasoline (ethanol parity proxy)
    "zc": "ZC=F",       # Corn Futures (US ethanol proxy)
    "usdbrl": "USDBRL=X",  # USD/BRL FX (Brazil export incentive)
    "dxy": "DX-Y.NYB",  # US Dollar Index
}

# Cane-belt weather stations (Open-Meteo, zero API keys)
WEATHER_STATIONS = [
    {"id": "br_ribeirao", "region": "brazil_cs", "name": "Ribeirão Preto (SP)", "lat": -21.1704, "lon": -47.8103, "weight": 0.40},
    {"id": "br_piracicaba", "region": "brazil_cs", "name": "Piracicaba (SP)", "lat": -22.7253, "lon": -47.6492, "weight": 0.30},
    {"id": "br_uberaba", "region": "brazil_cs", "name": "Uberaba (MG)", "lat": -19.7472, "lon": -47.9392, "weight": 0.30},
    {"id": "in_kolhapur", "region": "india", "name": "Kolhapur (MH)", "lat": 16.7050, "lon": 74.2433, "weight": 0.50},
    {"id": "in_lucknow", "region": "india", "name": "Lucknow (UP)", "lat": 26.8467, "lon": 80.9462, "weight": 0.50},
    {"id": "th_nakhonsawan", "region": "thailand", "name": "Nakhon Sawan (TH)", "lat": 15.7047, "lon": 100.1372, "weight": 1.00},
]

# CFTC Sugar No. 11 Contract Market Code
CFTC_SUGAR_CODE = "080732"

# Google News RSS search queries
NEWS_QUERIES = [
    "ICE sugar No 11 futures OR raw sugar price",
    "UNICA Brazil sugarcane crush sugar ethanol",
    "India sugar export quota ban monsoon",
    "Thailand sugar harvest production",
    "Brazil hydrous ethanol parity sugar mills",
]

# Model Feature Sets (A / B / C / Ensemble)
MODEL_NAMES = ["Model_A", "Model_B", "Model_C", "ENS_ABC"]
LIVE_CHAMPION = "Model_A"
LIVE_CHALLENGER = "ENS_ABC"
