"""Step 1: download the raw data into ``data/raw/``.

- EIA-930 six-month BALANCE files: hourly demand and day-ahead demand forecast for every
  balancing authority. Public, no API key needed (about 520 MB for 2019-2024).
- Hourly historical weather for each city from the free Open-Meteo archive API.

Files already present anywhere under ``data/`` are skipped, so it is safe to re-run.
Open-Meteo CSVs saved from a browser also count, as long as they sit under ``data/``.
"""

from __future__ import annotations

import time

import pandas as pd
import requests

from .config import BAS, CITIES, YEARS, find_data_files, paths
from .dataset import available_weather, city_file_name

EIA_URL = (
    "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_{year}_{half}.csv"
)
METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY_VARS = [
    "temperature_2m",
    "dew_point_2m",
    "relative_humidity_2m",
    "cloud_cover",
    "shortwave_radiation",
    "wind_speed_10m",
    "precipitation",
    "snowfall",
]


def download_eia() -> None:
    raw = paths()["raw"]
    have = {p.name for p in find_data_files() if p.stat().st_size > 1_000_000}
    for year in YEARS:
        for half in ("Jan_Jun", "Jul_Dec"):
            dest = raw / f"EIA930_BALANCE_{year}_{half}.csv"
            if dest.name in have:
                print("  have", dest.name)
                continue
            url = EIA_URL.format(year=year, half=half)
            print("  downloading", url)
            with requests.get(url, stream=True, timeout=600) as r:
                r.raise_for_status()
                tmp = dest.with_suffix(".part")
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
                tmp.replace(dest)


def download_weather() -> None:
    raw = paths()["raw"]
    have = available_weather()
    start, end = f"{min(YEARS)}-01-01", f"{max(YEARS)}-12-31"
    for ba, cities in CITIES.items():
        tz = BAS[ba][1]
        for name, lat, lon in cities:
            if (ba, name) in have:
                print("  have weather for", ba, name)
                continue
            params = {
                "latitude": lat,
                "longitude": lon,
                "start_date": start,
                "end_date": end,
                "hourly": ",".join(HOURLY_VARS),
                "timezone": tz,
                "temperature_unit": "celsius",
                "wind_speed_unit": "kmh",
            }
            for attempt in range(5):
                r = requests.get(METEO_URL, params=params, timeout=300)
                if r.status_code == 429:  # rate limited: wait and retry
                    time.sleep(60 * (attempt + 1))
                    continue
                r.raise_for_status()
                break
            pd.DataFrame(r.json()["hourly"]).to_csv(raw / city_file_name(ba, name), index=False)
            print("  saved", city_file_name(ba, name))
            time.sleep(5)  # be polite to the free API


def main() -> None:
    print("EIA-930 files:")
    download_eia()
    print("Weather files:")
    download_weather()
    print("Done.")


if __name__ == "__main__":
    main()
