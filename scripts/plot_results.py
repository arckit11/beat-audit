"""Draw the README charts from saved reports."""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from beataudit.config import ROOT

REPORTS = ROOT / "reports"
INK, SOFT, GRID = "#191919", "#666666", "#e3e3e3"
COMBINED, USUAL, GUARANTEED = "#257de0", "#f47230", "#00b894"
# Colour shows the family, the line style shows the method, and every line is named at its end.
METHODS = {
    "M7": ("M7 combined", COMBINED, "-"),
    "M1": ("M1 usual, labels only", USUAL, "-"),
    "M2": ("M2 usual, with model", USUAL, "--"),
    "M3": ("M3 usual, two groups", USUAL, ":"),
    "M4": ("M4 exact", GUARANTEED, "-"),
    "M5": ("M5 betting, labels only", GUARANTEED, "--"),
    "M6": ("M6 betting, two groups", GUARANTEED, ":"),
}


def spread_out(places: list[float], gap: float) -> list[float]:
    """Move label heights apart until none overlap, keeping their order."""
    order = np.argsort(places)
    moved = np.array(places, dtype=float)[order]
    for _ in range(200):
        close = np.diff(moved) < gap
        if not close.any():
            break
        for i in np.flatnonzero(close):
            push = (gap - (moved[i + 1] - moved[i])) / 2 + 1e-6
            moved[i] -= push
            moved[i + 1] += push
    out = np.empty_like(moved)
    out[order] = moved
    return [float(value) for value in out]


def lines(axis: Axes, table: pl.DataFrame, column: str) -> None:
    """One line per method against strips checked, named at the right end."""
    ends = []
    for method, (_, colour, style) in METHODS.items():
        part = table.filter(pl.col("method") == method).sort("budget")
        values = 100 * part[column].to_numpy()
        wide = 2.8 if method == "M7" else 1.8
        axis.plot(part["budget"], values, style, color=colour, lw=wide, marker="o", ms=5, mec="white")
        ends.append(float(values[-1]))
    lowest, highest = axis.get_ylim()
    gap = 0.056 * (highest - lowest)
    for (name, colour, _), end, place in zip(METHODS.values(), ends, spread_out(ends, gap), strict=True):
        axis.annotate(
            name,
            (400, end),
            xytext=(455, place),
            color=INK,
            fontsize=9,
            va="center",
            fontweight="bold" if colour == COMBINED else "normal",
            arrowprops={"arrowstyle": "-", "color": colour, "lw": 1, "relpos": (0, 0.5), "shrinkA": 0},
        )
    axis.set_xscale("log")
    axis.set_xticks([50, 100, 200, 400], ["50", "100", "200", "400"])
    axis.minorticks_off()
    axis.set_xlabel("strips checked (10 beats each)", color=SOFT)
    axis.grid(axis="y", color=GRID, lw=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=SOFT, length=0)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)


def main_chart(table: pl.DataFrame, title: str, name: str) -> None:
    table = table.filter(pl.col("group") == "all")
    figure, (left, right) = plt.subplots(1, 2, figsize=(13, 4.8))
    lines(left, table, "coverage")
    left.axhline(95, color=INK, lw=1, ls=(0, (6, 4)))
    left.set_yticks([tick for tick in left.get_yticks() if tick <= 100])
    left.set_title(
        "Truth inside the interval, % (dashed: 95% target)", loc="left", fontsize=11, color=INK, pad=16
    )
    lines(right, table, "width_mean")
    right.set_ylim(0, None)
    right.set_title(
        "Average width of the interval, percentage points", loc="left", fontsize=11, color=INK, pad=16
    )
    figure.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    figure.tight_layout(w_pad=3)
    save(figure, name)


def worst_patients(rows: pl.DataFrame, title: str, name: str, budget: int = 200) -> None:
    """The five patients that M7 covers worst: truth, model and typical interval width."""
    part = rows.filter(pl.col("method") == "M7", pl.col("budget") == budget).sort("coverage").head(5)
    figure, axis = plt.subplots(figsize=(9, 3.2))
    for place, row in enumerate(part.iter_rows(named=True)):
        axis.plot(
            [100 * row["burden"], 100 * row["model_burden"]], [place, place], color=GRID, lw=3, zorder=1
        )
        axis.plot(
            100 * row["burden"], place, "o", color=INK, ms=9, label="reference burden" if not place else ""
        )
        axis.plot(
            100 * row["model_burden"],
            place,
            "D",
            mfc="white",
            mec=INK,
            ms=8,
            label="model alone" if not place else "",
        )
    names = [
        f"patient {row['patient']}: covered in {100 * row['coverage']:.1f}%, width {100 * row['width']:.1f}"
        for row in part.iter_rows(named=True)
    ]
    axis.set_yticks(range(len(names)), names)
    axis.set_ylim(len(names) - 0.4, -0.6)
    axis.set_xlabel("burden, % of beats", color=SOFT)
    axis.grid(axis="x", color=GRID, lw=0.8)
    axis.tick_params(length=0)
    axis.spines[["top", "right", "left", "bottom"]].set_visible(False)
    axis.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncols=2)
    axis.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK)
    save(figure, name)


def save(figure: Figure, name: str) -> None:
    path = REPORTS / name
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130, facecolor="white", bbox_inches="tight")
    plt.close(figure)
    print(path)


def development(model: str) -> None:
    table = pl.read_csv(REPORTS / "e2" / f"development_{model}.csv")
    title = f"Development recordings (91 patients), {model}"
    main_chart(table, title, f"e2/development_{model}.png")
    rows = pl.read_csv(REPORTS / "e2" / f"development_{model}_patients.csv")
    worst_patients(rows, f"Five worst patients for M7, {title}", f"e2/worst_{model}.png")


def confirmation(model: str) -> None:
    table = pl.read_csv(REPORTS / "confirmation" / "e2_coverage.csv").filter(pl.col("model") == model)
    rows = pl.read_csv(REPORTS / "confirmation" / "e2_patients.csv").filter(pl.col("model") == model)
    for name, about in (("A", "typical patients"), ("B", "burden 2 to 20%")):
        part = table.filter(pl.col("set") == name)
        count = len(rows.filter(pl.col("set") == name)["patient"].unique())
        title = f"Confirmation set {name}: {count} unseen patients, {about} ({model})"
        main_chart(part, title, f"confirmation/coverage_{name}_{model}.png")
        worst = rows.filter(pl.col("set") == name)
        worst_patients(
            worst, f"Five worst patients for M7, set {name}", f"confirmation/worst_{name}_{model}.png"
        )


if __name__ == "__main__":
    stage, chosen = sys.argv[1], sys.argv[2]
    confirmation(chosen) if stage == "confirmation" else development(chosen)
