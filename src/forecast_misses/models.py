"""Step 3: train and compare models -> ``results/tables/``.

Two tasks, same inputs:
  Classification: is a day a large miss?             (large_miss, about 10% of days)
  Regression:     what is the signed peak-hour error? (peak_err, in %; + = under-forecast)

Models: baseline, logistic/ridge regression, random forest, XGBoost and a neural network (MLP).
Split by time: train 2019-2022, tune on 2023, test on 2024 (never shuffled).

Also: robustness checks (weekly-block bootstrap intervals, a run without CAISO, a small tuning
grid), model combinations (averages, weighted, stacked) and training/testing on other years.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from .config import (
    BAS,
    LARGE_MISS_PCTL,
    RANDOM_STATE,
    TEST_YEARS,
    TRAIN_YEARS,
    VALID_YEARS,
    paths,
)

WEATHER = [
    "tmax",
    "tmin",
    "tmean",
    "cdd",
    "hdd",
    "dewpt",
    "rh",
    "cloud",
    "solar",
    "wind",
    "precip",
    "snow",
    "d_tmax",
    "d_tmin",
    "d_tmean",
    "d_cloud",
    "tmax_vs_prev7",
    "tmin_vs_prev7",
    "t_anom",
]
CALENDAR = ["holiday", "weekend", "weekday", "month_sin", "month_cos"]
HISTORY = ["err_lag2", "abs_err_lag2_7d"]
NUMERIC = WEATHER + CALENDAR + HISTORY
FEATURES = NUMERIC + ["ba"]


def load():
    d = pd.read_csv(paths()["interim"] / "daily.csv", parse_dates=["date"])
    d = d[(d["load_shed"] == 0) & (d["anomaly"] == 0)].dropna(subset=NUMERIC + ["peak_err"])
    d["abs_err"] = d["peak_err"].abs()
    parts = {
        k: d[d["year"].isin(v)].copy()
        for k, v in {
            "train": TRAIN_YEARS,
            "valid": VALID_YEARS,
            "test": TEST_YEARS,
        }.items()
    }
    return d, parts


def preprocessor():
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("ba", OneHotEncoder(handle_unknown="ignore"), ["ba"]),
        ]
    )


def xgb_matrix(df):
    X = df[FEATURES].copy()
    X["ba"] = pd.Categorical(X["ba"], categories=list(BAS))
    return X


def best_f1_threshold(y, p):
    """Pick the probability cut-off that maximizes F1 on the validation year."""
    grid = np.linspace(0.05, 0.9, 86)
    scores = [f1_score(y, p >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def classification(parts):
    tr, va, te = parts["train"], parts["valid"], parts["test"]
    ytr, yva, yte = tr["large_miss"], va["large_miss"], te["large_miss"]
    pos_weight = (ytr == 0).sum() / (ytr == 1).sum()
    models = {
        "Logistic regression": make_pipeline(
            preprocessor(), LogisticRegression(max_iter=2000, class_weight="balanced")
        ),
        "Random forest": make_pipeline(
            preprocessor(),
            RandomForestClassifier(
                n_estimators=400,
                min_samples_leaf=5,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
        ),
        "Neural network (MLP)": make_pipeline(
            preprocessor(),
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                alpha=1e-3,
                early_stopping=True,
                max_iter=500,
                random_state=RANDOM_STATE,
            ),
        ),
    }
    probs = {}
    for name, m in models.items():
        m.fit(tr[FEATURES], ytr)
        probs[name] = (
            m.predict_proba(va[FEATURES])[:, 1],
            m.predict_proba(te[FEATURES])[:, 1],
        )
    xgb = XGBClassifier(
        n_estimators=2000,
        learning_rate=0.03,
        max_depth=3,
        min_child_weight=10,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=pos_weight,
        eval_metric="aucpr",
        early_stopping_rounds=100,
        enable_categorical=True,
        tree_method="hist",
        random_state=RANDOM_STATE,
    )
    xgb.fit(xgb_matrix(tr), ytr, eval_set=[(xgb_matrix(va), yva)], verbose=False)
    probs["XGBoost"] = (
        xgb.predict_proba(xgb_matrix(va))[:, 1],
        xgb.predict_proba(xgb_matrix(te))[:, 1],
    )
    xgb.save_model(paths()["interim"] / "best_xgb_classifier.json")

    rows = [
        {
            "task": "classification",
            "model": "Baseline (base rate)",
            "pr_auc": yte.mean(),
            "roc_auc": 0.5,
            "precision": np.nan,
            "recall": np.nan,
            "f1": np.nan,
        }
    ]
    preds = te[["ba", "date", "large_miss", "peak_err"]].copy()
    vpreds = va[["ba", "date", "large_miss", "peak_err"]].copy()
    for name, (pva, pte) in probs.items():
        vpreds[f"p_{name}"] = pva
        t = best_f1_threshold(yva, pva)
        rows.append(
            {
                "task": "classification",
                "model": name,
                "threshold": t,
                "pr_auc": average_precision_score(yte, pte),
                "roc_auc": roc_auc_score(yte, pte),
                "precision": precision_score(yte, pte >= t, zero_division=0),
                "recall": recall_score(yte, pte >= t, zero_division=0),
                "f1": f1_score(yte, pte >= t, zero_division=0),
            }
        )
        preds[f"p_{name}"] = pte
    preds.to_csv(paths()["tables"] / "test_predictions.csv", index=False)
    vpreds.to_csv(paths()["tables"] / "valid_predictions.csv", index=False)
    return rows


def regression(parts):
    tr, va, te = parts["train"], parts["valid"], parts["test"]
    ytr, yva, yte = tr["peak_err"], va["peak_err"], te["peak_err"]
    rows = []
    # Baseline: each BA's average error in the training years (captures its usual bias)
    base = te["ba"].map(tr.groupby("ba")["peak_err"].mean())
    rows.append({"model": "Baseline (BA average)", "pred": base})
    models = {
        "Linear regression (ridge)": make_pipeline(preprocessor(), Ridge(alpha=1.0)),
        "Random forest": make_pipeline(
            preprocessor(),
            RandomForestRegressor(
                n_estimators=400,
                min_samples_leaf=5,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
        ),
        "Neural network (MLP)": make_pipeline(
            preprocessor(),
            MLPRegressor(
                hidden_layer_sizes=(64, 32),
                alpha=1e-3,
                early_stopping=True,
                max_iter=500,
                random_state=RANDOM_STATE,
            ),
        ),
    }
    for name, m in models.items():
        m.fit(tr[FEATURES], ytr)
        rows.append({"model": name, "pred": m.predict(te[FEATURES])})
    xgb = XGBRegressor(
        n_estimators=2000,
        learning_rate=0.03,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        early_stopping_rounds=100,
        enable_categorical=True,
        tree_method="hist",
        random_state=RANDOM_STATE,
    )
    xgb.fit(xgb_matrix(tr), ytr, eval_set=[(xgb_matrix(va), yva)], verbose=False)
    xgb.save_model(paths()["interim"] / "best_xgb_regressor.json")
    rows.append({"model": "XGBoost", "pred": xgb.predict(xgb_matrix(te))})
    return [
        {
            "task": "regression",
            "model": r["model"],
            "mae": mean_absolute_error(yte, r["pred"]),
            "rmse": root_mean_squared_error(yte, r["pred"]),
            "r2": r2_score(yte, r["pred"]),
        }
        for r in rows
    ]


def by_direction(parts):
    """Supplementary: are under-forecasts (demand above forecast) as predictable as over-forecasts?
    Targets: top 10% of signed error (large under-forecast) and bottom 10% (large over-forecast)."""
    tr, te = parts["train"], parts["test"]
    hi, lo = (
        tr.groupby("ba")["peak_err"].quantile(0.9),
        tr.groupby("ba")["peak_err"].quantile(0.1),
    )
    rows = []
    for name, f in {
        "Large under-forecast": lambda df: df["peak_err"] > df["ba"].map(hi),
        "Large over-forecast": lambda df: df["peak_err"] < df["ba"].map(lo),
    }.items():
        ytr, yte = f(tr).astype(int), f(te).astype(int)
        rf = make_pipeline(
            preprocessor(),
            RandomForestClassifier(
                n_estimators=400,
                min_samples_leaf=5,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
        ).fit(tr[FEATURES], ytr)
        p = rf.predict_proba(te[FEATURES])[:, 1]
        row = {
            "target": name,
            "share_test": yte.mean(),
            "pr_auc": average_precision_score(yte, p),
            "roc_auc": roc_auc_score(yte, p),
        }
        for ba in sorted(te["ba"].unique()):
            m = (te["ba"] == ba).values
            if yte[m].nunique() > 1:
                row[f"roc_auc_{ba}"] = roc_auc_score(yte[m], p[m])
        rows.append(row)
    pd.DataFrame(rows).to_csv(paths()["tables"] / "direction_scores.csv", index=False)
    return pd.DataFrame(rows)


def per_region(parts):
    """ROC-AUC of each classifier within each region (test year)."""
    p = pd.read_csv(paths()["tables"] / "test_predictions.csv")
    cols = [c for c in p.columns if c.startswith("p_")]
    out = {
        c[2:]: {
            ba: roc_auc_score(g["large_miss"], g[c])
            for ba, g in p.groupby("ba")
            if g["large_miss"].nunique() > 1
        }
        for c in cols
    }
    t = pd.DataFrame(out)
    t.to_csv(paths()["tables"] / "roc_auc_by_region.csv")
    return t


# ---------------------------------------------------------------------------------------------
# Robustness checks (added after the presentation; they do not change the main results above)
# ---------------------------------------------------------------------------------------------


def bootstrap_ci(n_boot=1000, block_days=7, seed=RANDOM_STATE):
    """95% confidence intervals for each classifier's test-year scores.
    Resamples whole WEEKS of the 2024 test year (all regions together), because misses come in
    streaks and regions share weather, so single days are not independent."""
    p = pd.read_csv(paths()["tables"] / "test_predictions.csv", parse_dates=["date"])
    p["block"] = (p["date"] - p["date"].min()).dt.days // block_days
    blocks = p["block"].unique()
    groups = {b: g.index.values for b, g in p.groupby("block")}
    cols = [c for c in p.columns if c.startswith("p_")]
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_boot):
        idx = np.concatenate(
            [groups[b] for b in rng.choice(blocks, size=len(blocks), replace=True)]
        )
        y = p["large_miss"].values[idx]
        r = {"base_rate": y.mean()}
        for c in cols:
            r[f"pr_auc|{c[2:]}"] = average_precision_score(y, p[c].values[idx])
            r[f"roc_auc|{c[2:]}"] = roc_auc_score(y, p[c].values[idx])
        rows.append(r)
    b = pd.DataFrame(rows)
    out = []
    for c in cols:
        m = c[2:]
        pr, roc = b[f"pr_auc|{m}"], b[f"roc_auc|{m}"]
        out.append(
            {
                "model": m,
                "pr_auc": average_precision_score(p["large_miss"], p[c]),
                "pr_auc_lo": pr.quantile(0.025),
                "pr_auc_hi": pr.quantile(0.975),
                "roc_auc": roc_auc_score(p["large_miss"], p[c]),
                "roc_auc_lo": roc.quantile(0.025),
                "roc_auc_hi": roc.quantile(0.975),
                "share_beats_random": (pr > b["base_rate"]).mean(),
            }
        )
    out.append(
        {
            "model": "Baseline (base rate)",
            "pr_auc": p["large_miss"].mean(),
            "pr_auc_lo": b["base_rate"].quantile(0.025),
            "pr_auc_hi": b["base_rate"].quantile(0.975),
            "roc_auc": 0.5,
        }
    )
    t = pd.DataFrame(out)
    t.to_csv(paths()["tables"] / "bootstrap_ci.csv", index=False)
    return t


def without_caiso(parts):
    """Does CAISO's data issue drive the overall results?
    (a) the original models scored on the other six regions only, and
    (b) models retrained and tested without CAISO."""
    p = pd.read_csv(paths()["tables"] / "test_predictions.csv")
    q = p[p["ba"] != "CISO"]
    rows = [
        {
            "setup": "Base rate (6 regions)",
            "model": "-",
            "pr_auc": q["large_miss"].mean(),
            "roc_auc": 0.5,
        }
    ]
    for c in [c for c in p.columns if c.startswith("p_")]:
        rows.append(
            {
                "setup": "(a) original models, CAISO days removed from test",
                "model": c[2:],
                "pr_auc": average_precision_score(q["large_miss"], q[c]),
                "roc_auc": roc_auc_score(q["large_miss"], q[c]),
            }
        )
    tr = parts["train"][parts["train"]["ba"] != "CISO"]
    te = parts["test"][parts["test"]["ba"] != "CISO"]
    models = {
        "Logistic regression": make_pipeline(
            preprocessor(), LogisticRegression(max_iter=2000, class_weight="balanced")
        ),
        "Random forest": make_pipeline(
            preprocessor(),
            RandomForestClassifier(
                n_estimators=400,
                min_samples_leaf=5,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
        ),
    }
    for name, m in models.items():
        m.fit(tr[FEATURES], tr["large_miss"])
        pr = m.predict_proba(te[FEATURES])[:, 1]
        rows.append(
            {
                "setup": "(b) retrained without CAISO",
                "model": name,
                "pr_auc": average_precision_score(te["large_miss"], pr),
                "roc_auc": roc_auc_score(te["large_miss"], pr),
            }
        )
    t = pd.DataFrame(rows)
    t.to_csv(paths()["tables"] / "without_caiso.csv", index=False)
    return t


def tuning_check(parts):
    """Small hyperparameter search, chosen on the 2023 validation year only (by PR-AUC),
    then scored once on 2024. Shows whether the default settings were holding the models back."""
    tr, va, te = parts["train"], parts["valid"], parts["test"]
    rows = []
    rf_grid = [
        {"min_samples_leaf": leaf, "max_features": mf}
        for leaf in (5, 20, 50)
        for mf in ("sqrt", 0.5)
    ]
    for g in rf_grid:
        m = make_pipeline(
            preprocessor(),
            RandomForestClassifier(
                n_estimators=400,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=RANDOM_STATE,
                **g,
            ),
        ).fit(tr[FEATURES], tr["large_miss"])
        rows.append(
            {
                "model": "Random forest",
                "params": g,
                "fitted": m,
                "valid_pr_auc": average_precision_score(
                    va["large_miss"], m.predict_proba(va[FEATURES])[:, 1]
                ),
            }
        )
    pos_weight = (tr["large_miss"] == 0).sum() / (tr["large_miss"] == 1).sum()
    xgb_grid = [{"max_depth": dep, "learning_rate": lr} for dep in (2, 3, 5) for lr in (0.03, 0.1)]
    for g in xgb_grid:
        m = XGBClassifier(
            n_estimators=2000,
            min_child_weight=10,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=pos_weight,
            eval_metric="aucpr",
            early_stopping_rounds=100,
            enable_categorical=True,
            tree_method="hist",
            random_state=RANDOM_STATE,
            **g,
        )
        m.fit(
            xgb_matrix(tr),
            tr["large_miss"],
            eval_set=[(xgb_matrix(va), va["large_miss"])],
            verbose=False,
        )
        rows.append(
            {
                "model": "XGBoost",
                "params": g,
                "fitted": m,
                "valid_pr_auc": average_precision_score(
                    va["large_miss"], m.predict_proba(xgb_matrix(va))[:, 1]
                ),
            }
        )
    grid = pd.DataFrame(rows)
    out = []
    for name, g in grid.groupby("model"):
        best = g.loc[g["valid_pr_auc"].idxmax()]
        X = xgb_matrix(te) if name == "XGBoost" else te[FEATURES]
        p = best["fitted"].predict_proba(X)[:, 1]
        out.append(
            {
                "model": name,
                "best_params": best["params"],
                "valid_pr_auc": best["valid_pr_auc"],
                "test_pr_auc": average_precision_score(te["large_miss"], p),
                "test_roc_auc": roc_auc_score(te["large_miss"], p),
            }
        )
    t = pd.DataFrame(out)
    t.to_csv(paths()["tables"] / "tuning_check.csv", index=False)
    grid.drop(columns="fitted").to_csv(paths()["tables"] / "tuning_grid.csv", index=False)
    return t


# ---------------------------------------------------------------------------------------------
# Extensions after instructor feedback: (1) combining models, (2) training/testing on other years
# ---------------------------------------------------------------------------------------------

BASE_MODELS = [
    "Logistic regression",
    "Random forest",
    "Neural network (MLP)",
    "XGBoost",
]


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def ensembles(n_boot=1000, block_days=7, seed=RANDOM_STATE):
    """Combine the four trained classifiers in five ways and score them on 2024.
    Anything that is fitted or chosen (the weight, the stacking model) uses ONLY the 2023
    validation-year predictions, so the 2024 test year stays untouched.
      - Average of RF + XGBoost probabilities (soft voting)
      - Average of RF + XGBoost + logistic regression
      - Average of all four models
      - Weighted RF + XGBoost, weight chosen on 2023
      - Stacked: a logistic-regression "meta-model" trained on 2023 that takes the four models'
        predictions (log-odds) as its inputs
    Each combination is compared with the random forest alone, using the same weekly-block
    bootstrap as the confidence intervals above (paired: same resampled weeks for both)."""
    va = pd.read_csv(paths()["tables"] / "valid_predictions.csv", parse_dates=["date"])
    te = pd.read_csv(paths()["tables"] / "test_predictions.csv", parse_dates=["date"])
    col = {m: f"p_{m}" for m in BASE_MODELS}
    rf, xg, lr = col["Random forest"], col["XGBoost"], col["Logistic regression"]

    def combos(df, w=None, stacker=None):
        out = {
            "RF + XGBoost (average)": (df[rf] + df[xg]) / 2,
            "RF + XGBoost + logistic (average)": (df[rf] + df[xg] + df[lr]) / 3,
            "All four models (average)": df[[col[m] for m in BASE_MODELS]].mean(axis=1),
        }
        if w is not None:
            out["RF + XGBoost (weighted on 2023)"] = w * df[rf] + (1 - w) * df[xg]
        if stacker is not None:
            Z = np.column_stack([_logit(df[col[m]].values) for m in BASE_MODELS])
            out["Stacked (meta-model fit on 2023)"] = stacker.predict_proba(Z)[:, 1]
        return out

    # choose the RF/XGBoost weight and fit the stacker on the 2023 validation year only
    grid = np.round(np.linspace(0, 1, 11), 1)
    w = float(
        grid[
            np.argmax(
                [
                    average_precision_score(va["large_miss"], g * va[rf] + (1 - g) * va[xg])
                    for g in grid
                ]
            )
        ]
    )
    Zva = np.column_stack([_logit(va[col[m]].values) for m in BASE_MODELS])
    stacker = LogisticRegression(max_iter=1000).fit(Zva, va["large_miss"])

    for name, p in combos(te, w, stacker).items():
        te[f"p_{name}"] = np.asarray(p)
    te.to_csv(paths()["tables"] / "test_predictions_with_ensembles.csv", index=False)

    models = ["Random forest", "XGBoost"] + [
        c[2:] for c in te.columns if c.startswith("p_") and c[2:] not in BASE_MODELS
    ]
    y = te["large_miss"].values
    te["block"] = (te["date"] - te["date"].min()).dt.days // block_days
    groups = {b: g.index.values for b, g in te.groupby("block")}
    blocks = np.array(list(groups))
    rng = np.random.default_rng(seed)
    boot = {m: [] for m in models}
    for _ in range(n_boot):
        idx = np.concatenate(
            [groups[b] for b in rng.choice(blocks, size=len(blocks), replace=True)]
        )
        for m in models:
            boot[m].append(average_precision_score(y[idx], te[f"p_{m}"].values[idx]))
    boot = {m: np.array(v) for m, v in boot.items()}
    rows = []
    for m in models:
        diff = boot[m] - boot["Random forest"]
        rows.append(
            {
                "model": m,
                "pr_auc": average_precision_score(y, te[f"p_{m}"]),
                "pr_auc_lo": np.quantile(boot[m], 0.025),
                "pr_auc_hi": np.quantile(boot[m], 0.975),
                "roc_auc": roc_auc_score(y, te[f"p_{m}"]),
                "diff_vs_rf": average_precision_score(y, te[f"p_{m}"])
                - average_precision_score(y, te[f"p_{rf[2:]}"]),
                "diff_lo": np.quantile(diff, 0.025),
                "diff_hi": np.quantile(diff, 0.975),
                "share_beats_rf": (diff > 0).mean() if m != "Random forest" else np.nan,
            }
        )
    t = pd.DataFrame(rows)
    t.attrs["rf_weight"] = w
    t.to_csv(paths()["tables"] / "ensemble_scores.csv", index=False)
    corr = te[[col[m] for m in BASE_MODELS]].corr(method="spearman")
    pd.Series(
        {
            "rf_weight_chosen_on_2023": w,
            **{f"stacker_coef_{m}": c for m, c in zip(BASE_MODELS, stacker.coef_[0], strict=True)},
            "rank_corr_RF_XGBoost_2024": corr.loc[rf, xg],
            "rank_corr_RF_logistic_2024": corr.loc[rf, lr],
        }
    ).to_csv(paths()["tables"] / "ensemble_settings.csv", header=["value"])
    return t


def _fold_models(tr, te, ytr):
    """Logistic regression, random forest, XGBoost (fixed 300 trees: no tuning year inside a fold)
    and their RF + XGBoost average, trained on one fold."""
    pos_weight = (ytr == 0).sum() / max((ytr == 1).sum(), 1)
    lr = make_pipeline(preprocessor(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    rf = make_pipeline(
        preprocessor(),
        RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    )
    xg = XGBClassifier(
        n_estimators=300,
        learning_rate=0.03,
        max_depth=3,
        min_child_weight=10,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=pos_weight,
        enable_categorical=True,
        tree_method="hist",
        random_state=RANDOM_STATE,
    )
    lr.fit(tr[FEATURES], ytr)
    rf.fit(tr[FEATURES], ytr)
    xg.fit(xgb_matrix(tr), ytr)
    p = {
        "Logistic regression": lr.predict_proba(te[FEATURES])[:, 1],
        "Random forest": rf.predict_proba(te[FEATURES])[:, 1],
        "XGBoost": xg.predict_proba(xgb_matrix(te))[:, 1],
    }
    p["RF + XGBoost (average)"] = (p["Random forest"] + p["XGBoost"]) / 2
    return p


def by_test_year(d):
    """Train and test on different years, two ways:
      - Walk-forward: train on every year before the test year, test on that year (2021-2024).
        This is how a model would be used in practice: only the past is available.
      - Leave-one-year-out: train on the other five years, test on the held-out year (2019-2024).
        This uses later years for training, so it measures year-to-year variation, not forecasting.
    In each fold the large-miss threshold (each region's 90th percentile of |error|) is recomputed
    from that fold's TRAINING years only, so the test year never defines its own labels.
    Scores: PR-AUC, ROC-AUC, and lift = PR-AUC / base rate (1.0 = random guessing), which makes
    years with different shares of large misses comparable."""
    years = sorted(d["year"].unique())
    folds = [("Walk-forward", [y for y in years if y < t], t) for t in years if t >= years[0] + 2]
    folds += [("Leave-one-year-out", [y for y in years if y != t], t) for t in years]
    rows = []
    for scheme, train_years, test_year in folds:
        tr = d[d["year"].isin(train_years)]
        te = d[d["year"] == test_year]
        thr = tr.groupby("ba")["peak_err"].apply(lambda s: s.abs().quantile(LARGE_MISS_PCTL))
        ytr = (tr["peak_err"].abs() > tr["ba"].map(thr)).astype(int)
        yte = (te["peak_err"].abs() > te["ba"].map(thr)).astype(int)
        for model, p in _fold_models(tr, te, ytr).items():
            ap = average_precision_score(yte, p)
            rows.append(
                {
                    "scheme": scheme,
                    "test_year": test_year,
                    "train_years": f"{min(train_years)}-{max(train_years)}"
                    if scheme == "Walk-forward"
                    else "all others",
                    "n_test": len(te),
                    "base_rate": yte.mean(),
                    "model": model,
                    "pr_auc": ap,
                    "roc_auc": roc_auc_score(yte, p),
                    "lift": ap / yte.mean(),
                }
            )
    t = pd.DataFrame(rows)
    t.to_csv(paths()["tables"] / "by_test_year.csv", index=False)
    return t


def main():
    d, parts = load()
    print(
        {k: len(v) for k, v in parts.items()},
        "days;",
        f"large-miss share in test year: {parts['test']['large_miss'].mean():.1%}",
    )
    scores = pd.DataFrame(classification(parts) + regression(parts))
    scores.to_csv(paths()["tables"] / "model_scores.csv", index=False)
    pd.set_option("display.width", 200)
    print(scores.round(3).to_string(index=False))
    print("\nROC-AUC by region (test year):")
    print(per_region(parts).round(2).to_string())
    print("\nBy direction (random forest):")
    print(by_direction(parts).round(3).to_string(index=False))
    print("\nRobustness 1 - bootstrap 95% CIs (weekly blocks, 2024):")
    print(bootstrap_ci().round(3).to_string(index=False))
    print("\nRobustness 2 - without CAISO:")
    print(without_caiso(parts).round(3).to_string(index=False))
    print("\nRobustness 3 - small hyperparameter search (chosen on 2023):")
    print(tuning_check(parts).round(3).to_string(index=False))
    print("\nExtension 1 - combining models (2024 test year):")
    print(ensembles().round(3).to_string(index=False))
    print(
        pd.read_csv(paths()["tables"] / "ensemble_settings.csv", index_col=0).round(3).to_string()
    )
    print("\nExtension 2 - training and testing on different years:")
    t = by_test_year(d)
    print(
        t.pivot_table(index=["scheme", "test_year", "base_rate"], columns="model", values="lift")
        .round(2)
        .to_string()
    )


if __name__ == "__main__":
    main()
