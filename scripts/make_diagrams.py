"""Draw the paper's appendix diagrams A1-A3 (ENV 514 final project).

Run:  python scripts/make_diagrams.py [path/to/cb_2016_us_state_500k.shp]
Needs matplotlib, numpy and pyshp (`pip install pyshp`). The state shapefile comes with the
`plotly-geo` package (`pip install plotly-geo`); if no path is given, the script looks for it there.
Writes A1_forecast_to_miss.png, A2_study_area.png and A3_workflow.png to docs/figures/.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shapefile
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent.parent / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 9,
        "savefig.dpi": 400,
        "savefig.bbox": "standard",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)
INK, INK2, GREY = "#1a1a1a", "#555555", "#8a8a8a"
OPER, STUDY = "#e8eef7", "#fdf0e3"
DATA, PROC, MOD, OUTC = "#e8eef7", "#f1f1ee", "#fdf0e3", "#e6f3ee"


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, fc, size=7):
    """Rounded box: first line bold as a heading, the rest centred below it."""
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=fc, ec="#9aa5b1", lw=0.7
        )
    )
    head, _, rest = text.partition("\n")
    ax.text(
        x + w / 2,
        y + h - 0.09,
        head,
        ha="center",
        va="top",
        fontsize=size + 1,
        fontweight="bold",
        color=INK,
    )
    ax.text(
        x + w / 2,
        y + (h - 0.22) / 2,
        rest,
        ha="center",
        va="center",
        fontsize=size,
        color=INK,
        linespacing=1.25,
    )


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(
        FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=0.9, color=INK2)
    )


def figure_a1():
    fig, ax = canvas(6.5, 2.2)
    bw, bh, y, gap = 1.17, 1.45, 0.5, 0.12
    xs = [0.04 + i * (bw + gap) for i in range(5)]
    texts = [
        ("Day D − 1\nOperator forecasts\neach hour of\nday D", OPER),
        ("Operations\nForecast guides\nplant commitment\nand reserves", OPER),
        ("Day D\nActual demand\nis recorded\neach hour", STUDY),
        (
            "Peak-hour error\n(actual − forecast)\n÷ actual × 100\n\n+ = demand above\nforecast",
            STUDY,
        ),
        (
            "Large miss\n|error| > region's\n90th percentile,\n2019–2022:\n2.96% (ISO-NE) to\n7.32% (SPP)",
            STUDY,
        ),
    ]
    for x, (t, fc) in zip(xs, texts):
        box(ax, x, y, bw, bh, t, fc)
    for i in range(4):
        arrow(ax, xs[i] + bw + 0.005, y + bh / 2 - 0.1, xs[i + 1] - 0.005, y + bh / 2 - 0.1)

    def bracket(x0, x1, label):
        yb = y - 0.12
        ax.plot([x0, x0, x1, x1], [yb + 0.06, yb, yb, yb + 0.06], color=GREY, lw=0.8)
        ax.text((x0 + x1) / 2, yb - 0.06, label, ha="center", va="top", fontsize=7, color=INK2)

    bracket(xs[0], xs[1] + bw, "Operator's own process (method not public)")
    bracket(xs[2], xs[4] + bw, "This study (EIA-930 data, 2019–2024)")
    fig.savefig(OUT / "A1_forecast_to_miss.png")
    plt.close(fig)


CITIES = {  # same cities and coordinates as Code/config.py
    "CAISO": [
        ("San Jose", 37.34, -121.89),
        ("Fresno", 36.74, -119.79),
        ("Riverside", 33.95, -117.40),
    ],
    "ERCOT": [
        ("Houston", 29.76, -95.37),
        ("Dallas", 32.78, -96.80),
        ("San Antonio", 29.42, -98.49),
    ],
    "SPP": [
        ("Oklahoma City", 35.47, -97.52),
        ("Kansas City", 39.10, -94.58),
        ("Omaha", 41.26, -95.94),
    ],
    "MISO": [
        ("Minneapolis", 44.98, -93.27),
        ("Detroit", 42.33, -83.05),
        ("St. Louis", 38.63, -90.20),
    ],
    "PJM": [
        ("Chicago", 41.88, -87.63),
        ("Philadelphia", 39.95, -75.17),
        ("Washington DC", 38.91, -77.04),
    ],
    "NYISO": [
        ("New York City", 40.71, -74.01),
        ("Albany", 42.65, -73.75),
        ("Buffalo", 42.89, -78.88),
    ],
    "ISO-NE": [
        ("Boston", 42.36, -71.06),
        ("Hartford", 41.76, -72.67),
        ("Providence", 41.82, -71.41),
    ],
}
COL = {
    "CAISO": "#E69F00",
    "ERCOT": "#D55E00",
    "SPP": "#009E73",
    "MISO": "#0072B2",
    "PJM": "#CC79A7",
    "NYISO": "#56B4E9",
    "ISO-NE": "#000000",
}  # Okabe-Ito
MARK = {
    "CAISO": "o",
    "ERCOT": "s",
    "SPP": "^",
    "MISO": "D",
    "PJM": "v",
    "NYISO": "P",
    "ISO-NE": "X",
}


def find_shapefile():
    if len(sys.argv) > 1:
        return sys.argv[1]
    import importlib.metadata as md

    return str(
        md.distribution("plotly-geo").locate_file(
            "_plotly_geo/package_data/cb_2016_us_state_500k.shp"
        )
    )


def figure_a2():
    sf = shapefile.Reader(find_shapefile())
    fields = [f[0] for f in sf.fields[1:]]
    skip = {"AK", "HI", "PR", "VI", "GU", "MP", "AS"}
    fig = plt.figure(figsize=(6.5, 3.8))
    ax = fig.add_axes([0.0, 0.0, 0.76, 1.0])
    for rec, sh in zip(sf.records(), sf.shapes()):
        if dict(zip(fields, rec)).get("STUSPS") in skip:
            continue
        pts = np.array(sh.points)
        parts = list(sh.parts) + [len(pts)]
        for a, b in zip(parts[:-1], parts[1:]):
            ax.fill(pts[a:b, 0], pts[a:b, 1], fc="#efefec", ec="#b8b8b2", lw=0.35)
    for reg, cs in CITIES.items():
        for _, lat, lon in cs:
            ax.scatter(
                lon,
                lat,
                s=26,
                marker=MARK[reg],
                color=COL[reg],
                edgecolor="white",
                lw=0.5,
                zorder=3,
            )
    ax.set_xlim(-125.5, -66.5)
    ax.set_ylim(24, 50)
    ax.set_aspect(1 / np.cos(np.radians(38)))
    ax.axis("off")
    lax = fig.add_axes([0.77, 0.08, 0.22, 0.86])
    lax.axis("off")
    for i, reg in enumerate(CITIES):
        yy = 1 - i * 0.135
        lax.scatter(0.05, yy, s=26, marker=MARK[reg], color=COL[reg], edgecolor="white", lw=0.5)
        lax.text(0.14, yy, reg, va="center", fontsize=8, color=INK)
        lax.text(
            0.14,
            yy - 0.055,
            ", ".join(c[0] for c in CITIES[reg]),
            va="center",
            fontsize=7,
            color=INK2,
            wrap=True,
        )
    lax.set_xlim(0, 1)
    lax.set_ylim(0.1, 1.05)
    fig.savefig(OUT / "A2_study_area.png")
    plt.close(fig)


def figure_a3():
    fig, ax = canvas(6.5, 6.4)
    x0, full_w = 0.05, 6.4

    def row(y, h, items, fc):
        n, g = len(items), 0.12
        w = (full_w - g * (n - 1)) / n
        for i, t in enumerate(items):
            box(ax, x0 + i * (w + g), y, w, h, t, fc)

    rows = [
        (
            5.45,
            0.85,
            [
                "1. Load data\nEIA-930: 12 six-month files, 2019–2024\nhourly demand + day-ahead forecast, 7 ISOs/RTOs",
                "1. Weather data\nOpen-Meteo (ERA5-based reanalysis)\nhourly, 21 cities, local time",
            ],
            DATA,
        ),
        (
            4.25,
            0.95,
            [
                "2. Cleaning and daily target\nforecast ÷ demand 0.5–2; ≥ 20 usable hours; peak-hour error\n"
                "15,322 region-days → drop 68 anomaly days + 7 Uri days (74 in all)\n"
                "→ 15,248 clean → 15,220 with all features"
            ],
            PROC,
        ),
        (
            3.2,
            0.8,
            [
                "3. Features (27)\n19 weather · 5 calendar\n2 recent-error · 1 region",
                "3. Label\nlarge miss = |error| above the\nregion's 90th percentile (2019–2022)",
            ],
            PROC,
        ),
        (
            2.2,
            0.75,
            [
                "4. Train\n2019–2022\n10,142 region-days",
                "4. Tune\n2023\n2,554 region-days",
                "4. Test (once)\n2024\n2,524 region-days",
            ],
            PROC,
        ),
        (
            1.15,
            0.8,
            [
                "5. Four models\nlogistic / ridge regression · random forest\nXGBoost · neural network (MLP)",
                "5. Scores\nclassification: PR-AUC, ROC-AUC, F1\nregression: MAE, RMSE, R²",
            ],
            MOD,
        ),
        (
            0.05,
            0.85,
            [
                "6. Explain\nSHAP (XGBoost)\noverall and by region",
                "6. Miss types\nk-means on 1,444\nlarge-miss days, k = 5",
                "6. Robustness\nbootstrap ×1,000 · without CAISO\ntuning · combined models · year splits",
            ],
            OUTC,
        ),
    ]
    for y, h, items, fc in rows:
        row(y, h, items, fc)
    for (ya, _, _, _), (yb, hb, _, _) in zip(rows[:-1], rows[1:]):
        arrow(ax, 3.25, ya - 0.01, 3.25, yb + hb + 0.01)
    fig.savefig(OUT / "A3_workflow.png")
    plt.close(fig)


if __name__ == "__main__":
    figure_a1()
    figure_a2()
    figure_a3()
    print("Saved to", OUT)
