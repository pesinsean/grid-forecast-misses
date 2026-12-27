"""Step 2: build the daily dataset (one row per region per day) -> ``data/interim/daily.csv``.

Targets
  peak_err   = (actual - forecast) / actual x 100 at the hour of the day's actual peak.
               Positive = demand came in ABOVE the forecast (an under-forecast).
  large_miss = 1 if |peak_err| is above that region's 90th percentile in the training years.

Features (27): weather averaged with equal weights across the region's three cities,
day-over-day weather change, temperature anomaly vs the training-years normal for that time
of year, calendar (weekday, weekend, holiday, season), the forecast error two days earlier,
and the region itself.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from .config import (
    BAS,
    CITIES,
    DAY_ANOMALY_PCT,
    FORECAST_SHIFT_HOURS,
    LARGE_MISS_PCTL,
    LOAD_SHED_DAYS,
    MIN_VALID_HOURS,
    MONTH_ANOMALY_PCT,
    RATIO_LIMITS,
    TRAIN_YEARS,
    YEARS,
    find_data_files,
    paths,
)

EIA_COLS = {
    "Balancing Authority": "ba",
    "Data Date": "date",
    "Hour Number": "hour",
    "Demand Forecast (MW)": "forecast",
    "Demand (MW)": "demand_raw",
    "Demand (MW) (Adjusted)": "demand_adj",
}
OPENMETEO_HEADERS = (
    "latitude,longitude,elevation",
    "location_id,latitude,longitude,elevation",
)


def num(s: pd.Series) -> pd.Series:
    """Parse numbers that EIA sometimes writes with thousands separators ("12,345").

    >>> num(pd.Series(["12,345", " 7 ", "x"])).tolist()[:2]
    [12345.0, 7.0]
    """
    if not pd.api.types.is_numeric_dtype(s):
        s = s.astype(str).str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(s, errors="coerce")


def read_eia_file(path: Path) -> pd.DataFrame:
    """One EIA-930 BALANCE file -> hourly rows for the seven regions."""
    header = pd.read_csv(path, nrows=0).columns
    cols = [c for c in EIA_COLS if c in header]
    df = pd.read_csv(path, usecols=cols, dtype=str, low_memory=False).rename(columns=EIA_COLS)
    df = df[df["ba"].isin(BAS)]
    df["forecast"], df["demand_raw"] = num(df["forecast"]), num(df["demand_raw"])
    # Use EIA's adjusted demand where available; it removes one-hour reporting spikes
    if "demand_adj" in df:
        df["demand"] = num(df["demand_adj"]).fillna(df["demand_raw"])
    else:
        df["demand"] = df["demand_raw"]
    df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y")
    df["hour"] = num(df["hour"])
    return df


def align_forecast(h: pd.DataFrame) -> pd.DataFrame:
    """Move early-stamped forecasts to the hour they describe (see ``FORECAST_SHIFT_HOURS``).

    Works on row order, because the EIA files have one row for every hour, also on the days
    when the clocks change. The first hours of the series are left without a forecast.
    """
    h = h.sort_values(["ba", "date", "hour"]).reset_index(drop=True)
    for ba, hours in FORECAST_SHIFT_HOURS.items():
        rows = h["ba"] == ba
        h.loc[rows, "forecast"] = h.loc[rows, "forecast"].shift(hours)
    return h


def load_eia_hourly() -> pd.DataFrame:
    files = sorted(
        {p.name: p for p in find_data_files() if p.name.startswith("EIA930_BALANCE_")}.values()
    )
    if not files:
        raise FileNotFoundError(
            "No EIA930_BALANCE_*.csv files under data/: run the download step first"
        )
    frames = []
    for f in files:
        df = read_eia_file(f)
        frames.append(df)
        print(f"  read {f.name}: {len(df):,} rows")
    h = pd.concat(frames, ignore_index=True)
    h = h[h["date"].dt.year.isin(YEARS)].drop_duplicates(["ba", "date", "hour"])
    h = align_forecast(h)
    return h[["ba", "date", "hour", "forecast", "demand", "demand_raw"]]


def daily_errors(h: pd.DataFrame) -> pd.DataFrame:
    """Hourly forecast and demand -> one row per region-day with the peak-hour error.

    Also flags reporting anomalies (not forecast misses): single days off by more than
    ``DAY_ANOMALY_PCT`` at the peak, and whole months whose mean peak-hour error exceeds
    ``MONTH_ANOMALY_PCT`` (a reporting change or outage of the forecast series).
    """
    ratio = h["forecast"] / h["demand"]
    h = h.assign(valid=(h["demand"] > 0) & (h["forecast"] > 0) & ratio.between(*RATIO_LIMITS))
    v = h[h["valid"]].copy()
    v["ape"] = (v["demand"] - v["forecast"]).abs() / v["demand"] * 100
    g = v.groupby(["ba", "date"])
    d = g.agg(
        valid_hours=("valid", "size"),
        mape=("ape", "mean"),
        peak_demand=("demand", "max"),
        mean_demand=("demand", "mean"),
    ).reset_index()
    peak = v.loc[g["demand"].idxmax(), ["ba", "date", "hour", "demand", "forecast"]]
    peak["peak_err"] = (peak["demand"] - peak["forecast"]) / peak["demand"] * 100
    d = d.merge(
        peak[["ba", "date", "hour", "peak_err"]].rename(columns={"hour": "peak_hour"}),
        on=["ba", "date"],
    )
    d = d[d["valid_hours"] >= MIN_VALID_HOURS].copy()
    d["month_key"] = d["date"].dt.to_period("M")
    month_bias = d.groupby(["ba", "month_key"])["peak_err"].transform("mean")
    d["anomaly"] = (
        (d["peak_err"].abs() > DAY_ANOMALY_PCT) | (month_bias.abs() > MONTH_ANOMALY_PCT)
    ).astype(int)
    flagged = d[d["anomaly"] == 1].groupby(["ba", "month_key"]).size()
    print("  Days flagged as reporting anomalies (excluded from modeling):")
    print(flagged.to_string() if len(flagged) else "  none")
    return d.drop(columns="month_key")


def parse_openmeteo_csv(path: Path) -> list[tuple[float, float, pd.DataFrame]]:
    """Read an Open-Meteo CSV saved from a browser (one or several locations).

    Returns a list of (latitude, longitude, hourly DataFrame).
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    split = next(
        i
        for i, ln in enumerate(lines)
        if ln.startswith("time,") or ln.startswith("location_id,time,")
    )
    meta = pd.read_csv(io.StringIO("\n".join(ln for ln in lines[:split] if ln.strip())))
    data = pd.read_csv(io.StringIO("\n".join(lines[split:])))
    data.columns = [c.split(" (")[0] for c in data.columns]  # drop units, e.g. "(°C)"
    if "location_id" not in data:
        data["location_id"] = 0
        meta["location_id"] = 0
    return [
        (
            m["latitude"],
            m["longitude"],
            data[data["location_id"] == m["location_id"]].copy(),
        )
        for _, m in meta.iterrows()
    ]


def city_file_name(ba: str, name: str) -> str:
    """File name the download step uses for one city's weather.

    >>> city_file_name("NYIS", "New York City")
    'weather_NYIS_New_York_City.csv'
    """
    return f"weather_{ba}_{name.replace(' ', '_')}.csv"


def available_weather() -> dict[tuple[str, str], pd.DataFrame]:
    """Every city's hourly weather we have, from either source.

    (a) one file per city written by the download step (``weather_<BA>_<city>.csv``), or
    (b) Open-Meteo CSVs saved from a browser, matched to the nearest configured city.
    """
    city_data: dict[tuple[str, str], pd.DataFrame] = {}
    files = find_data_files()
    by_name = {p.name: p for p in files}
    for ba, cs in CITIES.items():
        for name, _, _ in cs:
            p = by_name.get(city_file_name(ba, name))
            if p is not None:
                city_data[(ba, name)] = pd.read_csv(p)
    for p in files:
        with open(p, encoding="utf-8", errors="ignore") as f:
            head = f.readline().strip()
        if not head.startswith(OPENMETEO_HEADERS):
            continue
        for lat, lon, w in parse_openmeteo_csv(p):
            best = min(
                (
                    (ba, name, abs(lat - la) + abs(lon - lo))
                    for ba, cs in CITIES.items()
                    for name, la, lo in cs
                ),
                key=lambda t: t[2],
            )
            # the grid cell must lie within about 0.25 degrees of the city
            if best[2] < 0.5 and (best[0], best[1]) not in city_data:
                city_data[(best[0], best[1])] = w
    return city_data


def city_daily(w: pd.DataFrame) -> pd.DataFrame:
    """Hourly weather for one city -> daily summaries (local time)."""
    w = w.copy()
    w["time"] = pd.to_datetime(w["time"])
    w["date"] = w["time"].dt.normalize()
    return w.groupby("date").agg(
        tmax=("temperature_2m", "max"),
        tmin=("temperature_2m", "min"),
        tmean=("temperature_2m", "mean"),
        dewpt=("dew_point_2m", "mean"),
        rh=("relative_humidity_2m", "mean"),
        cloud=("cloud_cover", "mean"),
        solar=("shortwave_radiation", "sum"),
        wind=("wind_speed_10m", "mean"),
        precip=("precipitation", "sum"),
        snow=("snowfall", "sum"),
    )


def load_weather_daily(city_data: dict | None = None) -> pd.DataFrame:
    """Daily weather per region: equal-weight average of the region's cities."""
    if city_data is None:
        city_data = available_weather()
    missing = [(ba, n) for ba, cs in CITIES.items() for n, _, _ in cs if (ba, n) not in city_data]
    if missing:
        print("  WARNING: no weather file found for:", missing)
    rows = []
    for ba, cities in CITIES.items():
        frames = [city_daily(city_data[(ba, n)]) for n, _, _ in cities if (ba, n) in city_data]
        if not frames:
            continue
        avg = pd.concat(frames).groupby(level=0).mean()
        avg["ba"] = ba
        rows.append(avg.reset_index())
    w = pd.concat(rows, ignore_index=True)
    w["solar"] = w["solar"] / 1000  # Wh/m2 -> kWh/m2 per day
    w["cdd"] = (w["tmean"] - 18.3).clip(lower=0)  # cooling degree days, base 18.3 C (65 F)
    w["hdd"] = (18.3 - w["tmean"]).clip(lower=0)  # heating degree days, base 18.3 C (65 F)
    return w


def add_features(d: pd.DataFrame) -> pd.DataFrame:
    """Add change, anomaly, calendar and recent-error features to the daily table."""
    d = d.sort_values(["ba", "date"]).copy()
    g = d.groupby("ba")
    # Day-over-day changes: forecasters struggle most when the weather turns quickly
    for c in ["tmax", "tmin", "tmean", "cloud"]:
        d[f"d_{c}"] = g[c].diff()
    # Heat or cold that breaks the recent pattern (vs the previous 7 days)
    d["tmax_vs_prev7"] = d["tmax"] - g["tmax"].transform(
        lambda s: s.shift(1).rolling(7, min_periods=4).max()
    )
    d["tmin_vs_prev7"] = d["tmin"] - g["tmin"].transform(
        lambda s: s.shift(1).rolling(7, min_periods=4).min()
    )
    # Anomaly vs normal for this time of year; the normal uses training years only
    d["doy"] = d["date"].dt.day_of_year.clip(upper=365)
    tr = d[d["date"].dt.year.isin(TRAIN_YEARS)]
    clim = []
    for ba, grp in tr.groupby("ba"):
        s = (
            grp.groupby("doy")["tmean"]
            .mean()
            .reindex(range(1, 366))
            .interpolate(limit_direction="both")
        )
        wrap = pd.concat([s.iloc[-15:], s, s.iloc[:15]])  # wrap around New Year
        smooth = wrap.rolling(31, center=True, min_periods=1).mean().iloc[15:-15]
        clim.append(pd.DataFrame({"ba": ba, "doy": range(1, 366), "tmean_normal": smooth.values}))
    d = d.merge(pd.concat(clim), on=["ba", "doy"], how="left")
    d["t_anom"] = d["tmean"] - d["tmean_normal"]
    # Calendar
    hol = USFederalHolidayCalendar().holidays(f"{min(YEARS)}-01-01", f"{max(YEARS)}-12-31")
    d["holiday"] = d["date"].isin(hol).astype(int)
    d["weekday"] = d["date"].dt.day_of_week
    d["weekend"] = (d["weekday"] >= 5).astype(int)
    d["month"] = d["date"].dt.month
    d["month_sin"] = np.sin(2 * np.pi * d["month"] / 12)
    d["month_cos"] = np.cos(2 * np.pi * d["month"] / 12)
    # Recent forecast performance, known before the next forecast is issued (2 days back)
    g = d.groupby("ba")
    d["err_lag2"] = g["peak_err"].shift(2)
    d["abs_err_lag2_7d"] = g["peak_err"].transform(
        lambda s: s.abs().shift(2).rolling(7, min_periods=3).mean()
    )
    return d


def label(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Flag load-shedding days and add the large-miss label (thresholds from train years)."""
    d = d.copy()
    d["load_shed"] = 0
    for ba, (a, b) in LOAD_SHED_DAYS.items():
        d.loc[(d["ba"] == ba) & d["date"].between(a, b), "load_shed"] = 1
    train = d[d["date"].dt.year.isin(TRAIN_YEARS) & (d["load_shed"] == 0) & (d["anomaly"] == 0)]
    thr = train.groupby("ba")["peak_err"].apply(lambda s: s.abs().quantile(LARGE_MISS_PCTL))
    d["miss_threshold"] = d["ba"].map(thr)
    d["large_miss"] = (d["peak_err"].abs() > d["miss_threshold"]).astype(int)
    d["year"] = d["date"].dt.year
    return d, thr


def main() -> None:
    p = paths()
    print("Reading EIA-930 files...")
    h = load_eia_hourly()
    d = daily_errors(h)
    h.to_csv(p["interim"] / "hourly.csv.gz", index=False)  # kept for the hourly figures
    print(f"  {len(d):,} region-days with a usable forecast")
    print("Reading weather...")
    d = d.merge(load_weather_daily(), on=["ba", "date"], how="inner")
    d = add_features(d)
    d, thr = label(d)
    d.to_csv(p["interim"] / "daily.csv", index=False)
    print("Large-miss thresholds (% error at peak hour):")
    print(thr.round(2).to_string())
    print(f"Saved {len(d):,} rows to data/interim/daily.csv")


if __name__ == "__main__":
    main()
