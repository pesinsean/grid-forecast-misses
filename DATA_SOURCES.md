# Data sources

One row per external dataset. If it is not listed here, the code does not use it.

| Dataset | Owner | URL | License / terms | Units | Time zone and interval convention | Retrieved |
|---|---|---|---|---|---|---|
| EIA-930 six-month BALANCE files, 2019-2024 | U.S. Energy Information Administration | https://www.eia.gov/electricity/gridmonitor/ (files: `sixMonthFiles/EIA930_BALANCE_<year>_<Jan_Jun or Jul_Dec>.csv`) | U.S. government publication, public domain; EIA asks for attribution (https://www.eia.gov/about/copyrights_reuse.php) | MW (demand, adjusted demand, day-ahead demand forecast) | Local time of each balancing authority, hour ending (`Data Date`, `Hour Number`) | Fall 2026 |
| Open-Meteo historical weather API (ERA5-based reanalysis), 2019-2024, 21 cities | Open-Meteo | https://open-meteo.com/en/docs/historical-weather-api | CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/) | degC, %, W/m2, km/h, mm (rain), cm (snow) | Local time zone of each region (requested with `timezone=`), hourly | Fall 2026 |

## Attribution

- Source: U.S. Energy Information Administration, Hourly Electric Grid Monitor (EIA-930).
- Weather data by Open-Meteo.com (https://open-meteo.com/), licensed under CC BY 4.0. The hourly
  values were averaged to daily summaries and across three cities per region.

## Notes

- Neither dataset is stored in this repository. `forecast-misses download` fetches both into
  `data/raw/`.
- The license for each source was checked on 2026-12-08: EIA on its copyright and reuse page, and
  Open-Meteo in the Data License section of its GitHub README
  (https://github.com/open-meteo/open-meteo). The Open-Meteo license page on its website did not
  load from the environment used for that check.
- The ERCOT Winter Storm Uri load-shed week (2021-02-14 to 2021-02-20) is kept in the daily table
  but excluded from modeling, because reported demand then reflects curtailment, not true demand.
