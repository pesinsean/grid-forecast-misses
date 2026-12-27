"""Project settings shared by every step.

Change things here (regions, years, cities, cleaning rules) rather than inside the steps.
"""

from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    """Folder that holds ``data/`` and ``results/``.

    Defaults to the current working directory. Set ``FORECAST_MISSES_ROOT`` to override.
    """
    return Path(os.environ.get("FORECAST_MISSES_ROOT", Path.cwd())).resolve()


def paths() -> dict[str, Path]:
    """Input and output folders under the project root, created if missing."""
    root = project_root()
    out = {
        "root": root,
        "raw": root / "data" / "raw",  # downloaded files, untouched
        "interim": root / "data" / "interim",  # cleaned intermediate tables
        "tables": root / "results" / "tables",  # result tables
        "figures": root / "results" / "figures",  # figures
    }
    for key in ("raw", "interim", "tables", "figures"):
        out[key].mkdir(parents=True, exist_ok=True)
    return out


# Study period and data split (split by time, never shuffled, to avoid leakage)
YEARS = list(range(2019, 2025))  # 2019-2024
TRAIN_YEARS = [2019, 2020, 2021, 2022]
VALID_YEARS = [2023]  # used for tuning, cut-offs and early stopping
TEST_YEARS = [2024]  # scored once, for the final results

# The seven U.S. wholesale market operators (ISOs/RTOs):
# EIA-930 code -> (display name, local time zone)
BAS = {
    "CISO": ("CAISO", "America/Los_Angeles"),
    "ERCO": ("ERCOT", "America/Chicago"),
    "PJM": ("PJM", "America/New_York"),
    "MISO": ("MISO", "America/Chicago"),
    "NYIS": ("NYISO", "America/New_York"),
    "ISNE": ("ISO-NE", "America/New_York"),
    "SWPP": ("SPP", "America/Chicago"),
}

# Three large load centers inside each region (name, latitude, longitude).
# Weather is averaged across these cities with equal weights.
CITIES = {
    "CISO": [
        ("San Jose", 37.34, -121.89),
        ("Fresno", 36.74, -119.79),
        ("Riverside", 33.95, -117.40),
    ],
    "ERCO": [
        ("Houston", 29.76, -95.37),
        ("Dallas", 32.78, -96.80),
        ("San Antonio", 29.42, -98.49),
    ],
    "PJM": [
        ("Chicago", 41.88, -87.63),
        ("Philadelphia", 39.95, -75.17),
        ("Washington DC", 38.91, -77.04),
    ],
    "MISO": [
        ("Minneapolis", 44.98, -93.27),
        ("Detroit", 42.33, -83.05),
        ("St. Louis", 38.63, -90.20),
    ],
    "NYIS": [
        ("New York City", 40.71, -74.01),
        ("Albany", 42.65, -73.75),
        ("Buffalo", 42.89, -78.88),
    ],
    "ISNE": [
        ("Boston", 42.36, -71.06),
        ("Hartford", 41.76, -72.67),
        ("Providence", 41.82, -71.41),
    ],
    "SWPP": [
        ("Oklahoma City", 35.47, -97.52),
        ("Kansas City", 39.10, -94.58),
        ("Omaha", 41.26, -95.94),
    ],
}

# Cleaning rules
MIN_VALID_HOURS = 20  # a day needs at least 20 usable hours
RATIO_LIMITS = (0.5, 2.0)  # forecast/demand outside this range = data error, not a miss
DAY_ANOMALY_PCT = 25  # a single day off by more than this at the peak = reporting anomaly
MONTH_ANOMALY_PCT = 8  # a month whose mean peak-hour error exceeds this = reporting anomaly
LARGE_MISS_PCTL = 0.90  # large miss = |peak-hour error| above the region's 90th pct (train years)

# Hours by which a region's forecast is stamped early in EIA-930. Each hour of demand is paired
# with the forecast stamped this many hours before it. PJM's forecast lines up with its demand
# better this way in 71 of the 72 months from 2019 to 2024 (all-hours error 2.40%, not 3.63%).
FORECAST_SHIFT_HOURS = {"PJM": 1}

# Known load-shedding emergencies: reported demand is curtailed, not true demand.
# These days are kept in the dataset but excluded from modeling and from the figures.
LOAD_SHED_DAYS = {
    "ERCO": ("2021-02-14", "2021-02-20"),  # Winter Storm Uri
}

RANDOM_STATE = 42

# Folders never searched for input files
SKIP_DIRS = {
    "interim",
    "results",
    ".git",
    "__pycache__",
    ".ipynb_checkpoints",
    ".venv",
}


def find_data_files(suffix: str = ".csv", max_depth: int = 3) -> list[Path]:
    """Files under ``<root>/data`` (at most ``max_depth`` folders deep), skipping ``SKIP_DIRS``."""
    base = project_root() / "data"
    found: list[Path] = []
    if not base.exists():
        return found
    for dirpath, dirnames, filenames in os.walk(base):
        depth = len(Path(dirpath).relative_to(base).parts)
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and depth < max_depth]
        found += [Path(dirpath) / f for f in filenames if f.endswith(suffix)]
    return sorted(found)
