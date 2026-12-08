"""Step 4: explain the models (SHAP), find types of large-miss days (k-means), make figures.

Writes PNGs to ``results/figures/`` and tables to ``results/tables/``.
"""

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from xgboost import XGBClassifier

from .config import BAS, RANDOM_STATE, paths
from .models import FEATURES, load, xgb_matrix
from .style import BLUE_RAMP, DIVERGING, INK, INK2, MUTED, SERIES, SURFACE, plt

NAMES = {k: v[0] for k, v in BAS.items()}
LABELS = {  # plain-English feature names for slides
    "tmax": "Daily max temperature",
    "tmin": "Daily min temperature",
    "tmean": "Daily mean temperature",
    "cdd": "Cooling degree days",
    "hdd": "Heating degree days",
    "dewpt": "Dew point",
    "rh": "Humidity",
    "cloud": "Cloud cover",
    "solar": "Solar radiation",
    "wind": "Wind speed",
    "precip": "Precipitation",
    "snow": "Snowfall",
    "d_tmax": "Change in max temp vs yesterday",
    "d_tmin": "Change in min temp vs yesterday",
    "d_tmean": "Change in mean temp vs yesterday",
    "d_cloud": "Change in cloud cover vs yesterday",
    "tmax_vs_prev7": "Max temp vs hottest of prior week",
    "tmin_vs_prev7": "Min temp vs coldest of prior week",
    "t_anom": "Temperature anomaly vs normal",
    "holiday": "Federal holiday",
    "weekend": "Weekend",
    "weekday": "Day of week",
    "month_sin": "Season (sin)",
    "month_cos": "Season (cos)",
    "err_lag2": "Forecast error 2 days earlier",
    "abs_err_lag2_7d": "Recent forecast accuracy (7-day)",
    "ba": "Region",
}
SEQ = LinearSegmentedColormap.from_list("seq", BLUE_RAMP)
DIV = LinearSegmentedColormap.from_list("div", DIVERGING)


def fig_error_distribution(d):
    """How big and how biased are each region's peak-hour forecast errors (2019-2024)?"""
    order = d.groupby("ba")["peak_err"].apply(lambda s: s.abs().median()).sort_values().index
    fig, ax = plt.subplots(figsize=(9, 4.6))
    data = [d.loc[d["ba"] == b, "peak_err"].clip(-20, 20) for b in order]
    bp = ax.boxplot(
        data,
        orientation="horizontal",
        widths=0.55,
        showfliers=False,
        patch_artist=True,
        medianprops=dict(color=INK, lw=1.5),
        whiskerprops=dict(color=MUTED),
        capprops=dict(color=MUTED),
        boxprops=dict(edgecolor=MUTED),
    )
    for patch in bp["boxes"]:
        patch.set_facecolor(BLUE_RAMP[2])
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(range(1, len(order) + 1), [NAMES[b] for b in order])
    ax.set_xlabel("Peak-hour forecast error (%)   ← forecast too high  |  forecast too low →")
    for i, b in enumerate(order, 1):
        under = (d.loc[d["ba"] == b, "peak_err"] > 0).mean()
        ax.text(20.5, i, f"{under:.0%} of days under", va="center", fontsize=9, color=INK2)
    ax.set_xlim(-20, 27)
    ax.set_title("Each region's forecast misses differently (2019–2024)")
    ax.grid(axis="y", visible=False)
    fig.savefig(paths()["figures"] / "fig1_error_distribution.png")
    plt.close(fig)


def fig_miss_calendar(d):
    """Large-miss rate by region and month."""
    t = d.assign(month=d["date"].dt.month).pivot_table(
        index="ba", columns="month", values="large_miss"
    )
    t = t.loc[t.mean(axis=1).sort_values(ascending=False).index] * 100
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.imshow(t.values, cmap=SEQ, aspect="auto", vmin=0)
    ax.set_xticks(range(12), ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax.set_yticks(range(len(t)), [NAMES[b] for b in t.index])
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.values[i, j]
            ax.text(
                j,
                i,
                f"{v:.0f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if v > np.nanmax(t.values) * 0.55 else INK,
            )
    ax.grid(False)
    ax.set_title("Share of days that are large misses, by month (%)")
    fig.savefig(paths()["figures"] / "fig2_miss_calendar.png")
    plt.close(fig)


EVENTS = [  # (region, center day, title) - two contrasting 2024 misses from the test year
    ("SWPP", "2024-01-14", "SPP, January 2024 Arctic cold\ndemand ABOVE forecast"),
    ("ERCO", "2024-07-08", "ERCOT, July 8, 2024\ndemand BELOW forecast"),
]


def fig_example_events(d):
    """Hourly forecast vs actual around two contrasting 2024 misses."""
    h = pd.read_csv(paths()["interim"] / "hourly.csv.gz", parse_dates=["date"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, (ba, day, title) in zip(axes, EVENTS, strict=True):
        day = pd.Timestamp(day)
        w = h[
            (h["ba"] == ba)
            & h["date"].between(day - pd.Timedelta(days=2), day + pd.Timedelta(days=2))
        ]
        w = w.sort_values(["date", "hour"])
        x = w["date"] + pd.to_timedelta(w["hour"], unit="h")
        ax.plot(x, w["demand"] / 1000, color=SERIES[0], label="Actual demand")
        ax.plot(x, w["forecast"] / 1000, color=SERIES[1], ls="--", label="Day-ahead forecast")
        err = d.loc[(d["ba"] == ba) & (d["date"] == day), "peak_err"]
        ax.set_title(
            title + (f" ({err.iloc[0]:+.1f}% at the peak hour)" if len(err) else ""), fontsize=11
        )
        ax.set_ylabel("GW")
        ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b %d"))
    axes[0].legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(paths()["figures"] / "fig3_example_events.png")
    plt.close(fig)


def fig_caiso_midday():
    """CAISO's midday gap between reported demand and forecast, spring months, by year."""
    h = pd.read_csv(paths()["interim"] / "hourly.csv.gz", parse_dates=["date"])
    c = h[(h["ba"] == "CISO") & h["date"].dt.month.isin([4, 5])].copy()
    c["err"] = (c["demand"] - c["forecast"]) / c["demand"] * 100
    t = c.groupby([c["date"].dt.year, "hour"])["err"].mean().unstack(0)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    years = list(t.columns)
    ramp = [BLUE_RAMP[i] for i in np.linspace(1, len(BLUE_RAMP) - 1, len(years)).astype(int)]
    for y, col in zip(years, ramp, strict=True):
        ax.plot(t.index, t[y], color=col, lw=2.4 if y == years[-1] else 1.6, label=str(y))
    ax.legend(ncol=len(years), loc="upper left", fontsize=9)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xlabel("Hour of day (local, hour ending)")
    ax.set_ylabel("Error (%), + = demand above forecast")
    ax.set_xlim(1, 24)
    ax.set_ylim(top=max(28, t.max().max() + 4))
    ax.set_title("CAISO, April–May average error by hour: a midday gap since 2022")
    fig.savefig(paths()["figures"] / "fig9_caiso_midday_gap.png")
    plt.close(fig)


def fig_model_comparison():
    s = pd.read_csv(paths()["tables"] / "model_scores.csv")
    c = s[s["task"] == "classification"].set_index("model")
    base = c.loc["Baseline (base rate)", "pr_auc"]
    c = c.drop("Baseline (base rate)").sort_values("pr_auc")
    fig, ax = plt.subplots(figsize=(8, 3.4))
    colors = [SERIES[0] if m == c.index[-1] else BLUE_RAMP[2] for m in c.index]
    ax.barh(c.index, c["pr_auc"], color=colors, height=0.55)
    ax.axvline(base, color=INK2, ls=":", lw=1.2)
    ax.text(base, -0.75, f" random guess = {base:.2f}", color=INK2, fontsize=9, va="center")
    ax.set_ylim(-1.0, len(c) - 0.5)
    for i, (_m, r) in enumerate(c.iterrows()):
        ax.text(
            r["pr_auc"] + 0.005,
            i,
            f"{r['pr_auc']:.2f}  (F1 {r['f1']:.2f})",
            va="center",
            fontsize=9,
            color=INK,
        )
    ax.set_xlim(0, max(c["pr_auc"].max() * 1.35, base * 2))
    ax.set_xlabel("Precision-recall AUC on 2024 test year (higher is better)")
    ax.set_title("Predicting large-miss days: model comparison")
    ax.grid(axis="y", visible=False)
    fig.savefig(paths()["figures"] / "fig4_model_comparison.png")
    plt.close(fig)


def shap_analysis(parts):
    model = XGBClassifier()
    model.load_model(paths()["interim"] / "best_xgb_classifier.json")
    te = parts["test"]
    X = xgb_matrix(te)
    # XGBoost computes exact TreeSHAP contributions itself (handles the categorical region)
    contrib = model.get_booster().predict(
        xgb.DMatrix(X, enable_categorical=True), pred_contribs=True
    )
    S = pd.DataFrame(contrib[:, :-1], columns=FEATURES, index=te.index)  # last column = base value
    # Global importance
    imp = S.abs().mean().sort_values(ascending=False)
    imp.rename("mean_abs_shap").to_csv(paths()["tables"] / "shap_importance.csv")
    top = imp.index[:12]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    vals = imp[top][::-1]
    ax.barh([LABELS[f] for f in vals.index], vals.values, color=SERIES[0], height=0.6)
    ax.set_xlabel("Mean |SHAP value| (impact on predicted log-odds of a large miss)")
    ax.set_title("What drives large misses overall (XGBoost, 2024)")
    ax.grid(axis="y", visible=False)
    fig.savefig(paths()["figures"] / "fig5_shap_importance.png")
    plt.close(fig)
    # Beeswarm (direction of effects), numeric features only
    num = [f for f in top if f != "ba"][:10]
    plt.figure()
    shap.summary_plot(
        S[num].values,
        te[num].values,
        feature_names=[LABELS[f] for f in num],
        show=False,
        plot_size=(8, 4.8),
        cmap=DIV,
    )
    plt.title(
        "Direction of effects: high (red) vs low (blue) feature values", loc="left", fontsize=12
    )
    plt.savefig(paths()["figures"] / "fig6_shap_beeswarm.png")
    plt.close("all")
    # Per-region importance heatmap
    per = S[num].abs().groupby(te["ba"]).mean()
    per = per.div(per.sum(axis=1), axis=0) * 100
    per.to_csv(paths()["tables"] / "shap_share_by_region.csv")
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.imshow(per.values, cmap=SEQ, aspect="auto", vmin=0)
    ax.set_xticks(range(len(num)), [LABELS[f] for f in num], rotation=35, ha="right", fontsize=9)
    ax.set_yticks(range(len(per)), [NAMES[b] for b in per.index])
    for i in range(per.shape[0]):
        for j in range(per.shape[1]):
            v = per.values[i, j]
            ax.text(
                j,
                i,
                f"{v:.0f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if v > per.values.max() * 0.55 else INK,
            )
    ax.grid(False)
    ax.set_title("Drivers differ by region: share of each region's SHAP importance (%)")
    fig.savefig(paths()["figures"] / "fig7_shap_by_region.png")
    plt.close(fig)
    return imp, per


CLUSTER_VARS = [
    "t_anom",
    "d_tmean",
    "tmax_vs_prev7",
    "tmin_vs_prev7",
    "cloud",
    "solar",
    "precip",
    "snow",
    "wind",
]


def miss_archetypes(d):
    m = (
        d[(d["large_miss"] == 1)].dropna(subset=CLUSTER_VARS).copy()
    )  # d is already cleaned by load()
    # Standardize within each region so a "hot day" means hot for that place
    Z = m.groupby("ba")[CLUSTER_VARS].transform(lambda s: (s - s.mean()) / (s.std() + 1e-9))
    scores = {}
    for k in range(3, 8):
        km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(Z)
        scores[k] = silhouette_score(Z, km.labels_)
    k = max(scores, key=scores.get)
    km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(Z)
    m["cluster"] = km.labels_ + 1
    cent = pd.DataFrame(km.cluster_centers_, columns=CLUSTER_VARS, index=range(1, k + 1))
    summary = m.groupby("cluster").agg(
        days=("date", "size"),
        share_under=("peak_err", lambda s: (s > 0).mean()),
        mean_err=("peak_err", "mean"),
        weekend_share=("weekend", "mean"),
        summer_share=("month", lambda s: s.isin([6, 7, 8]).mean()),
        winter_share=("month", lambda s: s.isin([12, 1, 2]).mean()),
        top_month=("date", lambda s: s.dt.month.mode().iloc[0]),
    )

    def name(c):
        r = cent.loc[c]
        if r["snow"] > 2:
            return "Snowstorm"
        if r["t_anom"] > 0.6:
            return "Warm surge"
        if r["t_anom"] < -0.6:
            return "Cold snap"
        if r["cloud"] > 0.5 or r["precip"] > 0.5:
            return "Cloudy & wet"
        if r["solar"] > 0.4:
            return "Clear & sunny"
        return "Mixed"

    summary["name"] = [name(c) for c in summary.index]
    summary = summary.join(
        m.groupby("cluster")["ba"].agg(lambda s: s.value_counts().index[0]).rename("top_region")
    )
    summary.to_csv(paths()["tables"] / "archetypes_summary.csv")
    pd.Series(scores).rename("silhouette").to_csv(paths()["tables"] / "kmeans_silhouette.csv")
    m[["ba", "date", "peak_err", "cluster"]].to_csv(
        paths()["tables"] / "archetype_members.csv", index=False
    )
    fig, ax = plt.subplots(figsize=(10, 0.6 * k + 1.8))
    lim = np.abs(cent.values).max()
    ax.imshow(cent.values, cmap=DIV, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(
        range(len(CLUSTER_VARS)),
        [LABELS[c] for c in CLUSTER_VARS],
        rotation=35,
        ha="right",
        fontsize=9,
    )
    ax.set_yticks(
        range(k), [f"{summary.loc[c, 'name']} ({summary.loc[c, 'days']} days)" for c in cent.index]
    )
    for i in range(k):
        for j in range(len(CLUSTER_VARS)):
            ax.text(
                j, i, f"{cent.values[i, j]:+.1f}", ha="center", va="center", fontsize=8, color=INK
            )
    ax.grid(False)
    ax.set_title(
        f"Miss archetypes: k-means on large-miss days (k={k}; values are z-scores within region)"
    )
    fig.savefig(paths()["figures"] / "fig8_archetypes.png")
    plt.close(fig)
    return k, scores, summary


def fig_ensembles():
    """PR-AUC (with 95% bootstrap interval) of the random forest, XGBoost and each combination."""
    t = pd.read_csv(paths()["tables"] / "ensemble_scores.csv").sort_values("pr_auc")
    base = (
        pd.read_csv(paths()["tables"] / "model_scores.csv")
        .query("model == 'Baseline (base rate)'")["pr_auc"]
        .iloc[0]
    )
    fig, ax = plt.subplots(figsize=(9, 4.2))
    y = np.arange(len(t))
    colors = [SERIES[0] if m == "Random forest" else BLUE_RAMP[2] for m in t["model"]]
    ax.barh(y, t["pr_auc"], color=colors, height=0.55)
    ax.errorbar(
        t["pr_auc"],
        y,
        xerr=[t["pr_auc"] - t["pr_auc_lo"], t["pr_auc_hi"] - t["pr_auc"]],
        fmt="none",
        ecolor=INK2,
        elinewidth=1,
        capsize=3,
    )
    for yi, (_, r) in zip(y, t.iterrows(), strict=True):
        ax.text(
            r["pr_auc_hi"] + 0.004, yi, f"{r['pr_auc']:.3f}", va="center", fontsize=9, color=INK
        )
    ax.axvline(base, color=INK2, ls=":", lw=1.2)
    ax.text(base, -0.85, f" random guess = {base:.3f}", color=INK2, fontsize=9, va="center")
    ax.set_yticks(y, t["model"])
    ax.set_ylim(-1.1, len(t) - 0.5)
    ax.set_xlim(0, t["pr_auc_hi"].max() * 1.15)
    ax.set_xlabel("Precision-recall AUC on 2024 (bars: 95% weekly-block bootstrap interval)")
    ax.set_title("Combining models vs the random forest alone")
    ax.grid(axis="y", visible=False)
    fig.savefig(paths()["figures"] / "fig10_ensembles.png")
    plt.close(fig)


def fig_test_years():
    """Lift over random guessing (PR-AUC / base rate) by test year, under both split schemes."""
    t = pd.read_csv(paths()["tables"] / "by_test_year.csv")
    models = ["Logistic regression", "Random forest", "XGBoost", "RF + XGBoost (average)"]
    schemes = ["Walk-forward", "Leave-one-year-out"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, sch in zip(axes, schemes, strict=True):
        s = t[t["scheme"] == sch]
        for m, c in zip(models, SERIES, strict=False):
            r = s[s["model"] == m].sort_values("test_year")
            ax.plot(r["test_year"], r["lift"], marker="o", ms=6, color=c, label=m)
        ax.axhline(1, color=INK2, ls=":", lw=1.2)
        ax.set_xticks(sorted(s["test_year"].unique()))
        ax.set_title(
            sch
            + (
                " (train on all earlier years)"
                if sch == "Walk-forward"
                else " (train on the other 5)"
            ),
            fontsize=11,
        )
        ax.set_xlabel("Test year")
    axes[0].set_ylabel("Lift = PR-AUC / base rate")
    axes[0].set_ylim(0, max(2.6, t["lift"].max() + 0.3))
    axes[0].text(axes[0].get_xlim()[0], 1.05, " random guessing", color=INK2, fontsize=9)
    axes[1].legend(loc="lower left", fontsize=9)
    fig.suptitle(
        "Lift over random guessing, by test year", x=0.01, ha="left", fontsize=13, fontweight="bold"
    )
    fig.tight_layout()
    fig.savefig(paths()["figures"] / "fig11_test_years.png")
    plt.close(fig)


BIAS_RC = {  # this figure was drawn larger for the paper (font 12, 400 dpi)
    "font.size": 12,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 11,
    "axes.titlesize": 12,
    "axes.titlelocation": "center",
    "axes.grid": False,
    "lines.linewidth": 1.5,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3,
    "xtick.major.width": 0.6,
    "ytick.major.size": 3,
    "ytick.major.width": 0.6,
    "savefig.dpi": 400,
    "savefig.pad_inches": 0.1,
    "pdf.fonttype": 42,
}


def bias_summary(d):
    """Share of days with demand above forecast, and mean peak-hour error, by region."""
    clean = d.dropna(subset=["peak_err"])
    g = clean.groupby("ba")["peak_err"]
    t = pd.DataFrame(
        {"n": g.size(), "share": g.apply(lambda s: (s > 0).mean() * 100), "mean": g.mean()}
    )
    t.index = t.index.map(NAMES)
    return t.sort_values("share")  # bottom-to-top: highest share on top


def fig_bias_direction(daily):
    """Direction of forecast bias by region, on clean region-days (all dates, 2019-2024).

    Uses every clean day (reporting anomalies and Uri load shedding removed), including days
    without complete features, so the counts match the paper (15,248 region-days).
    """
    d = daily[(daily["load_shed"] == 0) & (daily["anomaly"] == 0)]
    t = bias_summary(d)
    blue, red = "#256abf", "#e34948"
    with plt.rc_context(BIAS_RC):
        fig, (a1, a2) = plt.subplots(
            1, 2, figsize=(9, 4.3), sharey=True, gridspec_kw={"wspace": 0.22}
        )
        y = np.arange(len(t))
        for ax, col, centre in ((a1, "mean", 0.0), (a2, "share", 50.0)):
            vals = t[col].to_numpy()
            cols = np.where(vals > centre, red, blue)
            ax.hlines(y, centre, vals, color=cols, lw=2.2, zorder=2)
            ax.scatter(vals, y, s=70, color=cols, edgecolor=SURFACE, linewidth=1.2, zorder=3)
            ax.axvline(centre, color=INK2, lw=1, zorder=1)
            ax.grid(axis="x", visible=True)
            ax.grid(axis="y", visible=False)
            ax.tick_params(axis="y", length=0)
        a1.set_xlim(-3.2, 3.2)
        a1.set_xticks([-3, -2, -1, 0, 1, 2, 3])
        a1.set_xlabel(
            "Mean peak-hour forecast error (%)\n← forecast too high  |  forecast too low →"
        )
        a2.set_xlim(0, 100)
        a2.set_xticks([0, 25, 50, 75, 100])
        a2.set_xlabel("Days with demand above forecast (%)\n← mostly too high  |  mostly too low →")
        a1.set_yticks(y, t.index)
        a1.set_ylim(-0.6, len(t) - 0.4)
        fig.suptitle(
            "The direction of forecast bias differs by region (2019–2024)",
            x=0.125,
            ha="left",
            fontweight="bold",
            fontsize=12,
            y=1.04,
        )
        handles = [
            Line2D(
                [],
                [],
                marker="o",
                ls="-",
                lw=2.2,
                color=red,
                markersize=7,
                label="Demand above forecast (forecast too low)",
            ),
            Line2D(
                [],
                [],
                marker="o",
                ls="-",
                lw=2.2,
                color=blue,
                markersize=7,
                label="Demand below forecast (forecast too high)",
            ),
        ]
        fig.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(0.115, 1.0),
            ncol=2,
            frameon=False,
            handlelength=1.6,
            columnspacing=1.6,
        )
        fig.text(
            0.125,
            -0.13,
            "Clean region-days only: reporting anomalies and Uri load-shedding days removed.\n"
            f"n = {int(t['n'].min()):,}–{int(t['n'].max()):,} days per region; "
            f"{int(t['n'].sum()):,} in total.",
            ha="left",
            va="top",
            fontsize=10,
            color=INK2,
            linespacing=1.4,
        )
        fig.savefig(paths()["figures"] / "fig12_bias_direction.png")
        plt.close(fig)
    t.round(2).to_csv(paths()["tables"] / "bias_by_region.csv")
    return t


def main():
    d, parts = load()
    fig_error_distribution(d)
    fig_miss_calendar(d)
    fig_example_events(d)
    fig_caiso_midday()
    fig_model_comparison()
    imp, per = shap_analysis(parts)
    k, sil, summ = miss_archetypes(d)
    if (paths()["tables"] / "ensemble_scores.csv").exists():
        fig_ensembles()
    if (paths()["tables"] / "by_test_year.csv").exists():
        fig_test_years()
    fig_bias_direction(pd.read_csv(paths()["interim"] / "daily.csv", parse_dates=["date"]))
    print("Top SHAP features:\n", imp.head(10).round(4).to_string())
    print("Top driver per region:\n", per.idxmax(axis=1).to_string())
    print(
        f"k-means: k={k}, silhouette by k: {{{', '.join(f'{a}: {b:.3f}' for a, b in sil.items())}}}"
    )
    print(summ.round(2).to_string())


if __name__ == "__main__":
    main()
