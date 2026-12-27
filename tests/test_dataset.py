import numpy as np
import pandas as pd
import pytest
from conftest import hourly_day

from forecast_misses.dataset import (
    add_features,
    align_forecast,
    available_weather,
    daily_errors,
    label,
    load_eia_hourly,
    load_weather_daily,
    num,
    parse_openmeteo_csv,
    read_eia_file,
)


def test_num_handles_thousands_separators():
    assert num(pd.Series(["12,345", " 7 ", "x"])).iloc[:2].tolist() == [12345.0, 7.0]
    assert np.isnan(num(pd.Series(["x"])).iloc[0])


def test_peak_hour_error_sign_and_value():
    demand = np.full(24, 100.0)
    demand[17] = 200.0  # peak at hour 18
    forecast = np.full(24, 100.0)
    forecast[17] = 190.0  # under-forecast at the peak: demand ABOVE forecast
    d = daily_errors(hourly_day("PJM", "2020-06-01", demand, forecast))
    row = d.iloc[0]
    assert row["peak_hour"] == 18
    assert row["peak_err"] == pytest.approx((200 - 190) / 200 * 100)  # +5%, positive
    assert row["anomaly"] == 0


def test_pjm_forecast_is_moved_one_hour_later_and_other_regions_are_not():
    demand = np.arange(100.0, 124.0)
    days = [
        hourly_day(ba, date, demand, demand + 1000 * i)
        for ba in ("PJM", "MISO")
        for i, date in enumerate(("2020-06-01", "2020-06-02"))
    ]
    out = align_forecast(pd.concat(days, ignore_index=True)).set_index(["ba", "date", "hour"])
    f = out["forecast"]
    assert np.isnan(f["PJM", pd.Timestamp("2020-06-01"), 1])  # nothing before the first hour
    assert f["PJM", pd.Timestamp("2020-06-01"), 18] == 116.0  # was stamped hour 17
    assert f["PJM", pd.Timestamp("2020-06-02"), 1] == 123.0  # hour 24 of the day before
    assert f["MISO", pd.Timestamp("2020-06-01"), 18] == 117.0  # unchanged
    assert out["demand"].tolist() == list(demand) * 4


def test_bad_hours_are_dropped_and_short_days_removed():
    demand = np.full(24, 100.0)
    forecast = np.full(24, 100.0)
    forecast[:5] = 300.0  # ratio 3: data errors, not misses -> 19 usable hours
    d = daily_errors(hourly_day("PJM", "2020-06-01", demand, forecast))
    assert d.empty  # fewer than 20 usable hours


def test_single_day_over_25_percent_is_flagged():
    days = [
        hourly_day("MISO", f"2020-06-{i:02d}", np.full(24, 100.0), np.full(24, 99.0))
        for i in range(1, 11)
    ]
    days.append(hourly_day("MISO", "2020-06-11", np.full(24, 100.0), np.full(24, 60.0)))
    d = daily_errors(pd.concat(days, ignore_index=True))
    assert d.set_index("date").loc["2020-06-11", "anomaly"] == 1
    assert d.set_index("date").loc["2020-06-01", "anomaly"] == 0


def test_whole_month_with_large_bias_is_flagged():
    days = [
        hourly_day("CISO", f"2019-03-{i:02d}", np.full(24, 100.0), np.full(24, 90.0))
        for i in range(1, 29)
    ]  # every day +10%: a reporting break, not weather
    d = daily_errors(pd.concat(days, ignore_index=True))
    assert d["anomaly"].eq(1).all()


def _daily_for_features(n_days=40):
    dates = pd.date_range("2022-12-01", periods=n_days, freq="D")
    rng = np.random.default_rng(1)
    d = pd.DataFrame({"ba": "PJM", "date": dates})
    for c in ["tmax", "tmin", "tmean", "cloud"]:
        d[c] = rng.normal(10, 3, n_days)
    d["peak_err"] = np.arange(n_days, dtype=float)
    d["anomaly"] = 0
    return d


def test_recent_error_features_use_only_days_two_or_more_back():
    d = add_features(_daily_for_features())
    # err_lag2 on day t is the error on day t-2, so it is known when the forecast is made
    assert (d["err_lag2"].iloc[2:].to_numpy() == d["peak_err"].iloc[:-2].to_numpy()).all()
    # changing today's and yesterday's error must not change today's features
    d2 = _daily_for_features()
    d2.loc[30:31, "peak_err"] = 999.0
    f2 = add_features(d2)
    assert f2.loc[31, "err_lag2"] == d.loc[31, "err_lag2"]
    assert f2.loc[31, "abs_err_lag2_7d"] == d.loc[31, "abs_err_lag2_7d"]


def test_calendar_features():
    d = add_features(_daily_for_features())
    assert d.loc[d["date"] == "2022-12-25", "weekend"].item() == 1  # a Sunday
    assert d.loc[d["date"] == "2022-12-26", "holiday"].item() == 1  # observed Christmas
    assert d["month_sin"].between(-1, 1).all()


def test_large_miss_threshold_uses_training_years_only():
    d = pd.DataFrame(
        {
            "ba": "SWPP",
            "date": pd.to_datetime(["2020-01-01"] * 10 + ["2024-01-01"] * 10)
            + pd.to_timedelta(list(range(10)) * 2, unit="D"),
            "peak_err": list(range(1, 11)) + [100] * 10,
            "anomaly": 0,
        }
    )
    out, thr = label(d)
    assert thr["SWPP"] == pytest.approx(np.quantile(np.arange(1, 11), 0.9))
    assert out.loc[out["year"] == 2024, "large_miss"].eq(1).all()
    assert out.loc[out["year"] == 2020, "large_miss"].sum() == 1


def test_uri_days_are_flagged_as_load_shed():
    d = pd.DataFrame(
        {
            "ba": ["ERCO", "ERCO", "PJM"],
            "date": pd.to_datetime(["2021-02-16", "2021-02-25", "2021-02-16"]),
            "peak_err": [1.0, 2.0, 3.0],
            "anomaly": 0,
        }
    )
    out, _ = label(d)
    assert out["load_shed"].tolist() == [1, 0, 0]


OPENMETEO_ONE = """latitude,longitude,elevation,utc_offset_seconds,timezone,timezone_abbreviation
40.74,-74.04,27.0,-18000,America/New_York,GMT-5

time,temperature_2m (°C),dew_point_2m (°C),relative_humidity_2m (%),cloud_cover (%),\
shortwave_radiation (W/m²),wind_speed_10m (km/h),precipitation (mm),snowfall (cm)
2020-01-01T00:00,1.0,0.0,90,100,0,10,0.0,0.0
2020-01-01T12:00,5.0,1.0,70,50,400,12,1.5,0.0
"""


def test_parse_openmeteo_browser_csv(tmp_path):
    p = tmp_path / "open-meteo.csv"
    p.write_text(OPENMETEO_ONE, encoding="utf-8")
    [(lat, lon, w)] = parse_openmeteo_csv(p)
    assert (lat, lon) == (40.74, -74.04)
    assert "temperature_2m" in w.columns and len(w) == 2


def test_browser_csv_is_matched_to_nearest_city(tmp_root):
    raw = tmp_root / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "open-meteo-40.74N74.04W27m.csv").write_text(OPENMETEO_ONE, encoding="utf-8")
    have = available_weather()
    assert list(have) == [("NYIS", "New York City")]
    w = load_weather_daily(have)
    row = w.iloc[0]
    assert row["ba"] == "NYIS"
    assert row["tmax"] == 5.0 and row["tmin"] == 1.0
    assert row["precip"] == 1.5
    assert row["solar"] == pytest.approx(0.4)  # 400 Wh/m2 -> 0.4 kWh/m2
    assert row["hdd"] == pytest.approx(18.3 - 3.0)


def test_eia_file_uses_adjusted_demand_and_known_regions(tmp_path):
    p = tmp_path / "EIA930_BALANCE_2020_Jan_Jun.csv"
    p.write_text(
        "Balancing Authority,Data Date,Hour Number,Demand Forecast (MW),Demand (MW),"
        "Demand (MW) (Adjusted)\n"
        'PJM,01/02/2020,1,"90,000","999,999","91,000"\n'
        'PJM,01/02/2020,2,"90,000","92,000",\n'
        'DUK,01/02/2020,1,"10,000","10,000","10,000"\n',
        encoding="utf-8",
    )
    df = read_eia_file(p)
    assert df["ba"].tolist() == ["PJM", "PJM"]
    assert df["demand"].tolist() == [91000.0, 92000.0]  # adjusted first, then as reported
    assert df["date"].eq(pd.Timestamp("2020-01-02")).all()


def test_missing_eia_files_give_a_clear_error(tmp_root):
    with pytest.raises(FileNotFoundError, match="run the download step first"):
        load_eia_hourly()
