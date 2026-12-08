# data

- `raw/`: downloaded EIA-930 and Open-Meteo files (not committed; about 550 MB).
- `interim/`: cleaned daily and hourly tables and saved models written by the pipeline (not committed).

Run `forecast-misses download` and then `forecast-misses dataset` to fill both. See
[DATA_SOURCES.md](../DATA_SOURCES.md) for licenses and conventions.
