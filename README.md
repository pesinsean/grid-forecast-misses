# When Grid Forecasts Miss

[![CI](https://github.com/pesinsean/grid-forecast-misses/actions/workflows/ci.yml/badge.svg)](https://github.com/pesinsean/grid-forecast-misses/actions/workflows/ci.yml)

Which days do U.S. grid operators' day-ahead load forecasts miss badly, and can weather and recent
forecast performance flag those days in advance?

This project compares each operator's published day-ahead demand forecast with actual demand for
the seven U.S. ISOs and RTOs (CAISO, ERCOT, PJM, MISO, NYISO, ISO-NE, SPP) from 2019 to 2024. It
then trains machine learning models to predict *large misses* and explains them with SHAP.

**[See the results page](https://pesinsean.github.io/grid-forecast-misses/)** for a short, visual
summary.

## Background

This was my final project for Environmental Machine Learning (ENV 514) at Duke, and I did it alone. I submitted it in December 2026.

- **Paper:** [When Grid Forecasts Miss](docs/paper.pdf), December 8, 2026
- **Notebook:** [the course notebook](notebooks/ENV_514_Final_Project.ipynb), with my interpretation of each step

After the class I turned the course scripts into this package, with tests and a results page.

## Key findings

All numbers come from the result tables in [results/tables](results/tables), which the pipeline
writes. The test year is 2024.

- **Large misses can be flagged, modestly.** A random forest reaches a PR-AUC of 0.134 (95%
  bootstrap interval 0.103 to 0.176) against a base rate of 0.074, 1.82 times better than
  guessing. Its ROC-AUC is 0.662.
- **The signal holds across years.** Tested year by year (walk-forward and leave-one-year-out), the
  random forest's lift over the base rate stays between 1.81 and 2.40.
- **The size of a miss is much harder to predict than whether one happens.** No regression model
  does better than an R² of about zero on the 2024 peak-hour error.
- **Recent accuracy and weather drive the predictions.** The largest SHAP contributions come from
  the forecast's recent 7-day accuracy, precipitation, cloud cover, the overnight low
  temperature and the season.
- **Operators lean in different directions.** Demand came in above the forecast on 87.2% of days in
  NYISO and 62.6% in PJM, but on only 12.8% of days in MISO.
- **CAISO has a growing midday gap.** In April and May, CAISO's average error at hour ending 13
  went from -0.6% in 2019 to +23.5% in 2024. This analysis does not explain the cause.

**Corrected in December 2026.** PJM's forecast in the EIA files is stamped one hour early relative
to its demand, and the first version of these results did not allow for that. See
[PJM's forecast hour](#pjms-forecast-hour). The paper and the course notebook are kept as
submitted, so their PJM and model numbers are the older ones.

![Direction of forecast bias by region](results/figures/fig12_bias_direction.png)

## Data

Both sources are public. See [DATA_SOURCES.md](DATA_SOURCES.md) for licenses, units and time zones.

- **EIA-930 six-month BALANCE files** (U.S. Energy Information Administration): hourly demand and
  day-ahead demand forecast for each balancing authority.
- **Open-Meteo historical weather API** (ERA5-based reanalysis): hourly weather for three large
  cities per region, averaged with equal weights.

The raw files take about 550 MB, so they are not in this repository. The download step fetches them.

## Method

1. **Hour alignment.** Pair each hour of PJM demand with the forecast stamped one hour earlier.
   The other six regions are used as reported.
2. **Daily errors.** For each region and day, take the error at the hour of actual peak demand:
   (actual - forecast) / actual x 100. Positive means demand came in above the forecast.
3. **Cleaning.** Drop hours where forecast/demand is outside 0.5 to 2, days with fewer than 20
   usable hours, days off by more than 25% at the peak, months whose mean error exceeds 8%, and
   ERCOT's Winter Storm Uri load-shed week.
4. **Label.** A large miss is a day whose absolute peak-hour error is above that region's 90th
   percentile in 2019 to 2022 (from 2.96% in ISO-NE to 7.32% in SPP).
5. **Features.** 27 features: temperature, dew point, humidity, wind, cloud, solar radiation,
   rain, snow, heating and cooling degree days, day-over-day weather changes, calendar, region, and lagged forecast errors
   (lagged two days, so they would be known in time).
6. **Models.** Logistic and ridge regression, random forest, XGBoost and a neural network (MLP).
   Train on 2019 to 2022, tune on 2023, test once on 2024 (15,219 region-days in all).
7. **Explanation and checks.** SHAP values from XGBoost, k-means clustering of miss days into five
   types, weekly-block bootstrap intervals, a run without CAISO, a tuning grid, model ensembles,
   and walk-forward and leave-one-year-out tests.

## PJM's forecast hour

In 71 of the 72 months from 2019 to 2024, PJM's demand is closer to the forecast stamped one hour
earlier than to the forecast stamped the same hour. The abstract of a
[December 2026 preprint](https://www.researchsquare.com/article/rs-12158831/v1) also reports a
one-hour offset for PJM. ERCOT, MISO, NYISO, ISO-NE and SPP fit best with no shift in every month.

| PJM, 2019 to 2024 | As reported | Shifted one hour |
|---|---|---|
| Average error, all hours | 3.63% | 2.40% |
| Average error at the peak hour | 2.26% | 1.91% |
| Days with demand above the forecast | 76.2% | 62.6% |
| Large misses | 209 | 193 |

The data doesn't show whether the demand or the forecast carries the wrong hour. CAISO fits better
with the same shift in 30 of 72 months. The cause is unknown, so CAISO is left as reported.

## Check against published numbers

PJM reports its own forecast error, so I compared one month. For December 2024, PJM gives an average error of 1.52% at the peak hour. The data here gives 1.55% for the same month, or 1.87% without the one-hour shift. PJM's figure uses the forecast it had at 6 pm the day before, and EIA's file doesn't say when its forecast was made, so a small gap is expected.

I checked one month for one of the seven regions. The other regions haven't been compared with their operators' own figures.

PJM's figure is from its [January 2025 operating metrics](https://www.pjm.com/-/media/DotCom/committees-groups/committees/oc/2025/20250109/20250109-item-08---operating-metrics.pdf).

## How to run

Requires Python 3.11 or newer.

```bash
pip install -e ".[dev]"
forecast-misses all          # or one step: download, dataset, models, explain
```

To install the exact versions CI uses, add `-c requirements-lock.txt` to the first command. The
published results were made with these versions on Python 3.13.

Steps:

| Step | Reads | Writes |
|---|---|---|
| `download` | EIA and Open-Meteo websites | `data/raw/` |
| `dataset` | `data/raw/` | `data/interim/daily.csv`, `hourly.csv.gz` |
| `models` | `data/interim/daily.csv` | `results/tables/` |
| `explain` | `data/interim/`, `results/tables/` | `results/figures/`, more tables |

Outputs go under the current folder. Set `FORECAST_MISSES_ROOT` to use another one. Weather CSVs
saved from the Open-Meteo website also work: put them anywhere under `data/`, and each is matched
to the nearest configured city.

Run the tests and lint with:

```bash
pytest --doctest-modules src tests
ruff check . && ruff format --check .
```

The tests use small synthetic data, so they need no downloads. One of them runs the dataset, models
and explain steps end to end. CI runs them on Python 3.11 to 3.13.

The appendix diagrams in [docs/figures](docs/figures) come from `scripts/make_diagrams.py`, which
needs `pip install -e ".[diagrams]"`.

The results page, `docs/index.html`, is written from the tables in `results/tables`. After changing
them or `scripts/page_template.html`, run `python scripts/build_page.py`. A test fails if the page is
out of date.

### Reproducibility

The package is a cleaned-up version of the course scripts. Before the PJM correction, it gave the
same daily dataset and the same values in all 18 original result tables on the same raw files.

The current results differ from the paper for two reasons: the PJM correction, and newer library
versions. To separate them, I reran the uncorrected code with the current versions. The daily
errors matched exactly, and the random forest scored 0.138 on PR-AUC, the same as in the paper. XGBoost
moved more, from 0.117 to 0.107.

## Repository layout

```
src/forecast_misses/   config, download, dataset, models, explain, style, cli
tests/                 unit tests and an end-to-end run on synthetic data
results/tables/        result tables (CSV) from the 2024 test run
results/figures/       figures 1 to 12
docs/index.html        results page
docs/paper.pdf         final course paper
notebooks/             course notebook (Google Colab), with interpretation
docs/figures/          appendix diagrams A1 to A3
scripts/               diagram script and results page builder
```

## Limitations

- The weather is from three cities per region, equally weighted, not load-weighted.
- EIA-930 data are as reported by each operator and include reporting errors, which the cleaning
  rules only partly catch.
- The models see daily weather, not the weather forecast the operator had when making its forecast.
- The test is one year (2024). The year-by-year checks help, but extreme events are still rare.

## Citation

See [CITATION.cff](CITATION.cff).

## License

Built with Claude.

- **Code:** MIT. See [LICENSE](LICENSE).
- **Paper, figures and written interpretation:** CC BY 4.0. See [docs/LICENSE](docs/LICENSE).
- **Data:** each source keeps its own terms. See [DATA_SOURCES.md](DATA_SOURCES.md).
