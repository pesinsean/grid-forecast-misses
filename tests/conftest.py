import numpy as np
import pandas as pd
import pytest

from forecast_misses.config import BAS, YEARS


@pytest.fixture
def tmp_root(tmp_path, monkeypatch):
    """Point the pipeline at an empty project folder."""
    monkeypatch.setenv("FORECAST_MISSES_ROOT", str(tmp_path))
    return tmp_path


def hourly_day(ba, date, demand, forecast):
    """24 hourly rows for one region-day."""
    return pd.DataFrame(
        {
            "ba": ba,
            "date": pd.Timestamp(date),
            "hour": np.arange(1, 25),
            "demand": demand,
            "forecast": forecast,
        }
    )


@pytest.fixture
def synthetic_daily():
    """A small daily table with every model feature, for 2019-2024 and all seven regions.

    Large misses are made more likely on days with a big temperature anomaly, so a model
    with any skill should beat random guessing.
    """
    rng = np.random.default_rng(0)
    rows = []
    for ba in BAS:
        dates = pd.date_range(f"{YEARS[0]}-01-01", f"{YEARS[-1]}-12-31", freq="5D")
        n = len(dates)
        t = rng.normal(15, 8, n)
        d = pd.DataFrame({"ba": ba, "date": dates})
        for c in ["tmax", "tmin", "tmean", "dewpt", "rh", "cloud", "solar", "wind"]:
            d[c] = t + rng.normal(0, 2, n)
        for c in ["precip", "snow", "cdd", "hdd"]:
            d[c] = rng.gamma(1.0, 1.0, n)
        for c in ["d_tmax", "d_tmin", "d_tmean", "d_cloud", "tmax_vs_prev7", "tmin_vs_prev7"]:
            d[c] = rng.normal(0, 3, n)
        d["t_anom"] = rng.normal(0, 4, n)
        d["holiday"] = 0
        d["weekday"] = d["date"].dt.day_of_week
        d["weekend"] = (d["weekday"] >= 5).astype(int)
        d["month"] = d["date"].dt.month
        d["month_sin"] = np.sin(2 * np.pi * d["month"] / 12)
        d["month_cos"] = np.cos(2 * np.pi * d["month"] / 12)
        d["peak_err"] = rng.normal(0, 2, n) + 0.8 * d["t_anom"].abs() * rng.choice([-1, 1], n)
        d["err_lag2"] = d["peak_err"].shift(2).fillna(0)
        d["abs_err_lag2_7d"] = d["peak_err"].abs().shift(2).rolling(7, min_periods=1).mean()
        d["abs_err_lag2_7d"] = d["abs_err_lag2_7d"].fillna(1)
        rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    d["anomaly"] = 0
    d["load_shed"] = 0
    d["year"] = d["date"].dt.year
    thr = d[d["year"] <= 2022].groupby("ba")["peak_err"].apply(lambda s: s.abs().quantile(0.9))
    d["large_miss"] = (d["peak_err"].abs() > d["ba"].map(thr)).astype(int)
    return d
