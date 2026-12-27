"""Write the results page, docs/index.html, from the tables in results/tables.

Every number on the page that comes from a table is read from it here, so the page cannot
drift from the results. Run: python scripts/build_page.py
"""

from __future__ import annotations

from html import escape
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
TEMPLATE = Path(__file__).with_name("page_template.html")
OUT = ROOT / "docs" / "index.html"

DRIVERS = {  # the page's wording for the top features in shap_importance.csv
    "abs_err_lag2_7d": "How accurate the forecast has been lately",
    "cloud": "Cloud cover",
    "precip": "Rain and snow",
    "d_tmean": "Temperature change since yesterday",
    "month_cos": "Time of year",
    "tmin": "Overnight low temperature",
}


def bar(label: str, value: float, top: float, text: str, extra: str = "") -> str:
    return (
        f'<div class="bar"><p><span>{escape(label)}</span><b>{text}</b></p>'
        f'<div class="tr"><i style="width:{value / top * 100:.1f}%"></i>{extra}</div></div>'
    )


def model_bars(ci: pd.DataFrame) -> str:
    """PR-AUC of each model with its 95% interval, best first, random guessing last."""
    top = ci["pr_auc_hi"].max() * 1.02
    rows = []
    for name, r in ci.sort_values("pr_auc", ascending=False).iterrows():
        label = "Random guessing" if name.startswith("Baseline") else name
        lo, hi = r["pr_auc_lo"] / top * 100, r["pr_auc_hi"] / top * 100
        whisker = f'<u style="left:{lo:.1f}%;width:{hi - lo:.1f}%"></u>'
        rows.append(bar(label, r["pr_auc"], top, f"{r['pr_auc']:.3f}", whisker))
    return "\n".join(rows)


def bias_rows(bias: pd.DataFrame) -> str:
    """Share of days with demand above the forecast, on a 0 to 100% line."""
    rows = []
    for name, r in bias.sort_values("share", ascending=False).iterrows():
        share = r["share"]
        side = "hi" if share > 50 else "lo"
        left, width = min(share, 50), abs(share - 50)
        rows.append(
            f'<div class="dot {side}"><span>{escape(name)}</span>'
            f'<div class="ln"><i style="left:{left:.1f}%;width:{width:.1f}%"></i>'
            f'<u style="left:{share:.1f}%"></u></div><b>{share:.0f}%</b></div>'
        )
    return "\n".join(rows)


def year_rows(years: pd.DataFrame) -> str:
    """Lift of the random forest in each walk-forward test year."""
    t = years[(years["scheme"] == "Walk-forward") & (years["model"] == "Random forest")]
    return "\n".join(
        f"<tr><td>{r.test_year}</td><td>{r.train_years.replace('-', ' to ')}</td>"
        f"<td>{r.base_rate:.1%}</td><td>{r.lift:.2f} times</td></tr>"
        for r in t.itertuples()
    )


def driver_bars(shap: pd.Series) -> str:
    top = shap.sort_values(ascending=False).head(len(DRIVERS))
    return "\n".join(bar(DRIVERS[f], v, top.max() * 1.02, f"{v:.3f}") for f, v in top.items())


def build() -> str:
    ci = pd.read_csv(TABLES / "bootstrap_ci.csv", index_col="model")
    bias = pd.read_csv(TABLES / "bias_by_region.csv", index_col="ba")
    years = pd.read_csv(TABLES / "by_test_year.csv")
    shap = pd.read_csv(TABLES / "shap_importance.csv", index_col=0)["mean_abs_shap"]
    scores = pd.read_csv(TABLES / "model_scores.csv")
    preds = pd.read_csv(TABLES / "test_predictions.csv")

    rf = scores.query("task == 'classification' and model == 'Random forest'").iloc[0]
    flagged = preds["p_Random forest"] >= rf["threshold"]
    miss = preds["large_miss"] == 1
    reg = scores.query("task == 'regression'")["r2"]
    lifts = years.loc[years["model"] == "Random forest", "lift"]
    values = {
        "LIFT": f"{rf['pr_auc'] / miss.mean():.2f}",
        "DAYS": f"{len(preds):,}",
        "MISSES": f"{miss.sum():,}",
        "FLAGGED": f"{flagged.sum():,}",
        "CAUGHT": f"{(flagged & miss).sum():,}",
        "RECALL": f"{(flagged & miss).sum() / miss.sum():.0%}",
        "PRECISION": f"{(flagged & miss).sum() / flagged.sum():.0%}",
        "BASE": f"{miss.mean():.0%}",
        "BEST_R2": f"{reg.max():.3f}".replace("-", "\N{MINUS SIGN}"),
        "LIFT_LO": f"{lifts.min():.2f}",
        "LIFT_HI": f"{lifts.max():.2f}",
        "NYISO": f"{bias.loc['NYISO', 'share']:.0f}%",
        "MISO": f"{bias.loc['MISO', 'share']:.0f}%",
        "REGION_DAYS": f"{bias['n'].sum():,}",
        "MODEL_BARS": model_bars(ci),
        "BIAS_ROWS": bias_rows(bias),
        "YEAR_ROWS": year_rows(years),
        "DRIVER_BARS": driver_bars(shap),
    }
    page = TEMPLATE.read_text(encoding="utf-8")
    for key, value in values.items():
        assert f"{{{{{key}}}}}" in page, f"{key} is not used in the template"
        page = page.replace(f"{{{{{key}}}}}", value)
    assert "{{" not in page, "the template has a value that was not filled in"
    return page


if __name__ == "__main__":
    OUT.write_text(build(), encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT))
