"""Runs dataset, models and explain end to end on made-up raw files.

The files copy the EIA-930 and weather formats, for the first ten days of every month. The
forests are small here to keep the run short, so the scores mean nothing. What is checked is
that the steps fit together and the tables agree with each other.
"""

import numpy as np
import pandas as pd
import pytest

from forecast_misses import dataset, explain, models
from forecast_misses.config import BAS, CITIES, YEARS
from forecast_misses.dataset import city_file_name
from forecast_misses.download import HOURLY_VARS


def write_raw_files(raw):
    rng = np.random.default_rng(0)
    days = pd.date_range(f"{YEARS[0]}-01-01", f"{YEARS[-1]}-12-31")
    days = days[days.day <= 10]
    hours = days.repeat(24)
    n = len(hours)
    shape = 100 + 20 * np.sin((np.tile(np.arange(24), len(days)) - 9) / 24 * 2 * np.pi)
    frames = []
    for ba, cities in CITIES.items():
        temp = np.repeat(rng.normal(15, 8, len(days)), 24)
        for name, _, _ in cities:
            w = pd.DataFrame({v: rng.gamma(1.0, 1.0, n) for v in HOURLY_VARS})
            w["temperature_2m"] = temp + rng.normal(0, 1, n)
            w.insert(0, "time", hours + pd.to_timedelta(np.tile(np.arange(24), len(days)), "h"))
            w.to_csv(raw / city_file_name(ba, name), index=False)
        demand = shape * 100
        # larger errors on unusually hot or cold days
        spread = 1 + 0.4 * np.abs(temp - 15)
        err = np.repeat(rng.normal(0, 1, len(days)), 24) * spread / 100
        frames.append(
            pd.DataFrame(
                {
                    "Balancing Authority": ba,
                    "Data Date": hours.strftime("%m/%d/%Y"),
                    "Hour Number": np.tile(np.arange(1, 25), len(days)),
                    "Demand Forecast (MW)": [f"{v:,.0f}" for v in demand * (1 - err)],
                    "Demand (MW)": [f"{v:,.0f}" for v in demand],
                }
            )
        )
    eia = pd.concat(frames, ignore_index=True)
    year = eia["Data Date"].str[-4:]
    for y, g in eia.groupby(year):
        g.to_csv(raw / f"EIA930_BALANCE_{y}_Jan_Jun.csv", index=False)


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    root = tmp_path_factory.mktemp("pipeline")
    raw = root / "data" / "raw"
    raw.mkdir(parents=True)
    write_raw_files(raw)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("FORECAST_MISSES_ROOT", str(root))
        for name in ("RandomForestClassifier", "RandomForestRegressor"):
            full = getattr(models, name)
            mp.setattr(models, name, lambda full=full, **k: full(**{**k, "n_estimators": 15}))
        boot, ens = models.bootstrap_ci, models.ensembles
        mp.setattr(models, "bootstrap_ci", lambda: boot(n_boot=30))
        mp.setattr(models, "ensembles", lambda: ens(n_boot=30))
        dataset.main()
        models.main()
        explain.main()
    return root


def table(root, name, **kwargs):
    return pd.read_csv(root / "results" / "tables" / f"{name}.csv", **kwargs)


def test_dataset_step_covers_every_region_and_year(pipeline):
    d = pd.read_csv(pipeline / "data" / "interim" / "daily.csv", parse_dates=["date"])
    assert set(d["ba"]) == set(BAS)
    assert set(d["year"]) == set(YEARS)
    assert not d.duplicated(["ba", "date"]).any()
    # PJM's forecast is moved one hour later, so its very first hour has none
    first_pjm = (d["ba"] == "PJM") & (d["date"] == d["date"].min())
    assert d.loc[first_pjm, "valid_hours"].tolist() == [23]
    assert d.loc[~first_pjm, "valid_hours"].eq(24).all()


def test_every_figure_and_table_is_written(pipeline):
    figures = {p.name.split("_")[0] for p in (pipeline / "results" / "figures").glob("*.png")}
    assert figures == {f"fig{i}" for i in range(1, 13)}
    assert len(list((pipeline / "results" / "tables").glob("*.csv"))) == 19


def test_scores_agree_between_tables(pipeline):
    scores = table(pipeline, "model_scores").query("task == 'classification'").set_index("model")
    ci = table(pipeline, "bootstrap_ci", index_col="model")
    assert ci["pr_auc"].to_numpy() == pytest.approx(scores.loc[ci.index, "pr_auc"].to_numpy())
    assert (ci["pr_auc_lo"] <= ci["pr_auc_hi"]).all()
    preds = table(pipeline, "test_predictions")
    assert preds["large_miss"].mean() == pytest.approx(scores.loc["Baseline (base rate)", "pr_auc"])


def test_predictions_are_for_the_test_year_only(pipeline):
    assert table(pipeline, "test_predictions", parse_dates=["date"])["date"].dt.year.eq(2024).all()
    assert table(pipeline, "valid_predictions", parse_dates=["date"])["date"].dt.year.eq(2023).all()


def test_walk_forward_trains_only_on_earlier_years(pipeline):
    t = table(pipeline, "by_test_year")
    w = t[t["scheme"] == "Walk-forward"]
    assert sorted(w["test_year"].unique()) == [2021, 2022, 2023, 2024]
    assert (w["train_years"].str[-4:].astype(int) < w["test_year"]).all()
    assert t["lift"].to_numpy() == pytest.approx((t["pr_auc"] / t["base_rate"]).to_numpy())


def test_without_caiso_leaves_caiso_out(pipeline):
    preds = table(pipeline, "test_predictions")
    base = table(pipeline, "without_caiso").iloc[0]["pr_auc"]
    assert base == pytest.approx(preds.loc[preds["ba"] != "CISO", "large_miss"].mean())


def test_shap_and_clusters_cover_the_data(pipeline):
    imp = table(pipeline, "shap_importance", index_col=0)["mean_abs_shap"]
    assert len(imp) == 27 and imp.is_monotonic_decreasing
    share = table(pipeline, "shap_share_by_region", index_col=0)
    assert share.sum(axis=1).to_numpy() == pytest.approx(np.full(len(BAS), 100), abs=1e-3)
    members = table(pipeline, "archetype_members")
    assert table(pipeline, "archetypes_summary")["days"].sum() == len(members)
