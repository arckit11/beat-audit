"""Apply the preregistered decision rules to the confirmation tables.

Written and committed while the confirmation signals were still downloading, before any result.
"""

import json
from pathlib import Path
from typing import Any

import polars as pl

from beataudit.config import ROOT

REPORTS = ROOT / "reports" / "confirmation"
SUPPORTED, NOT_SUPPORTED, UNCLEAR = "supported", "not supported", "unclear"
TARGET = 0.95
BUDGETS = (100, 200)
MAIN = "lightgbm"


def one(table: pl.DataFrame, **where: Any) -> dict[str, Any]:
    for name, value in where.items():
        table = table.filter(pl.col(name) == value)
    if len(table) != 1:
        raise LookupError(f"{len(table)} rows match {where}")
    return table.row(0, named=True)


def usual_intervals_are_too_optimistic(coverage: pl.DataFrame) -> str:
    """H1: upper end of the coverage interval below 95% for M1 and M2 at 100 and 200 strips."""
    rows = [
        one(coverage, set="A", model=MAIN, group="all", method=method, budget=budget)
        for method in ("M1", "M2")
        for budget in BUDGETS
    ]
    if all(row["coverage_high"] < TARGET for row in rows):
        return SUPPORTED
    return NOT_SUPPORTED if any(row["coverage"] >= TARGET for row in rows) else UNCLEAR


def combined_is_honest_and_narrower(coverage: pl.DataFrame) -> str:
    """H2: M7 reaches 95% average coverage and is narrower than M4, at 100 and 200 strips."""
    pairs = [
        [one(coverage, set="A", model=MAIN, group="all", method=m, budget=b) for m in ("M7", "M4")]
        for b in BUDGETS
    ]
    if any(m7["coverage_high"] < TARGET or m7["width_mean"] >= m4["width_mean"] for m7, m4 in pairs):
        return NOT_SUPPORTED
    return SUPPORTED if all(m7["coverage"] >= TARGET for m7, _ in pairs) else UNCLEAR


def better_classifier_is_narrower(alone: pl.DataFrame, widths: pl.DataFrame) -> str:
    """H3: in Set B, patients with 5% or more, M7 at 200 strips."""
    errors = {name: one(alone, set="B", model=name)["mean_error"] for name in ("lightgbm", "cnn")}
    row = one(widths, set="B", method="M7", budget=200)
    low, high = row["difference_low"], row["difference_high"]  # CNN minus LightGBM
    if errors["lightgbm"] < errors["cnn"]:
        low, high = -high, -low
    # Now: better model minus worse model.
    return SUPPORTED if high < 0 else NOT_SUPPORTED if low > 0 else UNCLEAR


def settings_carry_over(coverage: pl.DataFrame) -> str:
    """H4: M7 with the frozen prior reaches 95% in Set A and Set B, at 100 and 200 strips."""
    rows = [
        one(coverage, set=name, model=MAIN, group="all", method="M7", budget=budget)
        for name in ("A", "B")
        for budget in BUDGETS
    ]
    if any(row["coverage_high"] < TARGET for row in rows):
        return NOT_SUPPORTED
    return SUPPORTED if all(row["coverage"] >= TARGET for row in rows) else UNCLEAR


def targets(coverage: pl.DataFrame) -> dict[str, bool]:
    """S1 to S3 for Set A and for Set B, at 100 and 200 strips."""
    out = {}
    for name in ("A", "B"):
        for budget in BUDGETS:
            m7, m4 = (
                one(coverage, set=name, model=MAIN, group="all", method=method, budget=budget)
                for method in ("M7", "M4")
            )
            label = f"set {name}, {budget} strips"
            out[f"S1 coverage at least 95%, {label}"] = m7["coverage"] >= TARGET
            share = m7["patients_below_90"] / m7["patients"]
            out[f"S2 at most 10% of patients below 90%, {label}"] = share <= 0.10
            narrower = m7["width_mean"] <= 0.75 * m4["width_mean"]
            out[f"S3 at least 25% narrower than M4, {label}"] = narrower
    return out


def judge(folder: Path = REPORTS) -> dict[str, Any]:
    coverage, alone, widths = (
        pl.read_csv(folder / f"{name}.csv") for name in ("e2_coverage", "m0_model_alone", "e3_width_by_model")
    )
    result = {
        "H1": usual_intervals_are_too_optimistic(coverage),
        "H2": combined_is_honest_and_narrower(coverage),
        "H3": better_classifier_is_narrower(alone, widths),
        "H4": settings_carry_over(coverage),
        "targets": targets(coverage),
    }
    (folder / "hypotheses.json").write_text(json.dumps(result, indent=1) + "\n")
    return result
