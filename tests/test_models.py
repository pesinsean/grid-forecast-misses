import numpy as np
import pandas as pd

from forecast_misses.config import TEST_YEARS, TRAIN_YEARS, VALID_YEARS
from forecast_misses.explain import bias_summary
from forecast_misses.models import FEATURES, best_f1_threshold, classification, xgb_matrix


def test_feature_count_matches_paper():
    assert len(FEATURES) == 27


def test_best_f1_threshold_finds_the_separating_cut():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.7, 0.8])
    t = best_f1_threshold(y, p)
    assert 0.3 < t <= 0.7


def test_xgb_matrix_keeps_all_regions_as_categories(synthetic_daily):
    x = xgb_matrix(synthetic_daily.head(3))
    assert x["ba"].cat.categories.size == 7


def test_classification_beats_base_rate_on_synthetic_data(tmp_root, synthetic_daily):
    d = synthetic_daily
    parts = {
        "train": d[d["year"].isin(TRAIN_YEARS)],
        "valid": d[d["year"].isin(VALID_YEARS)],
        "test": d[d["year"].isin(TEST_YEARS)],
    }
    rows = pd.DataFrame(classification(parts)).set_index("model")
    base = rows.loc["Baseline (base rate)", "pr_auc"]
    assert rows.loc["Random forest", "pr_auc"] > base
    assert (tmp_root / "results" / "tables" / "test_predictions.csv").exists()


def test_bias_summary_shares_and_order():
    d = pd.DataFrame({"ba": ["NYIS"] * 4 + ["MISO"] * 4, "peak_err": [1, 2, 3, -1, -1, -2, -3, 1]})
    t = bias_summary(d)
    assert t.index.tolist() == ["MISO", "NYISO"]  # sorted by share, lowest first
    assert t.loc["NYISO", "share"] == 75.0
    assert t.loc["MISO", "mean"] == -1.25
