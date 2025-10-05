import pandas as pd
import statsmodels.api as sm
import yfinance as yf

from pathlib import Path
OUT = Path("data"); OUT.mkdir(exist_ok=True)

# ---- 1. Lynx trappings (annual, 1821–1934) ----
import statsmodels.api as sm

lynx = sm.datasets.get_rdataset("lynx", package="datasets").data
lynx.to_csv("data/lynx.csv", index=False)
print(lynx.head())

from datetime import datetime
from meteostat import Stations, Daily

start = datetime(2000, 1, 1)
end = datetime(2020, 12, 31)
df = Daily("10382", start, end).fetch()

print(df.head())
print(df.columns)

df.to_csv("data/berlin_weather_daily_2000_2020.csv", index_label="date")

# Download file manually from:
# https://archive.ics.uci.edu/ml/datasets/individual+household+electric+power+consumption
hpc_path = OUT/"household_power_consumption.txt"
if hpc_path.exists():
    hpc = pd.read_csv(
        hpc_path, sep=";", na_values="?", low_memory=False,
        parse_dates={"datetime":["Date","Time"]}, infer_datetime_format=True
    ).set_index("datetime")
    # convert numeric
    for c in hpc.columns:
        hpc[c] = pd.to_numeric(hpc[c], errors="coerce")
    # resample to hourly mean
    hpc_hourly = hpc.resample("H").mean()
    hpc_hourly = hpc_hourly.loc["2007-01":"2007-03"]
    hpc_hourly.to_csv(OUT/"household_power_hourly.csv", index_label="date")
else:
    print("⚠️ Please download household_power_consumption.txt into ./data")

eurusd = yf.download("EURUSD=X", start="2010-01-01", end="2020-01-01", interval="1d")
eurusd.to_csv(OUT/"eurusd_daily.csv")

sp500 = yf.download("^GSPC", start="2010-01-01", end="2020-01-01", interval="1d")
sp500.to_csv(OUT/"sp500_daily.csv")
