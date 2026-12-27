"""Experiments on the development recordings (LTAFDB and LTDB)."""

import polars as pl

from beataudit.config import ROOT, load
from beataudit.evals.burden import run_model_alone
from beataudit.evals.coverage import M7_VERSIONS, METHODS, evaluate_patient, leave_one_out_priors
from beataudit.evals.decisions import evaluate_decisions
from beataudit.evals.patients import (
    development_patients,
    group_of,
    spread,
    summarise_coverage,
    write_csv,
)
from beataudit.evals.stress import detected_patients

REPORTS = ROOT / "reports"


def run_coverage(model: str, methods: tuple[str, ...] = ()) -> pl.DataFrame:
    """E2: coverage and width of every method. The prior never includes the tested patient."""
    methods = methods or tuple(dict.fromkeys([*METHODS, *M7_VERSIONS]))
    patients = development_patients(model)
    priors = leave_one_out_priors(patients)
    seed = int(load("audit")["seed"])
    jobs = [
        (patient, prior, methods, [seed, number])
        for number, (patient, prior) in enumerate(zip(patients, priors, strict=True))
    ]
    rows = spread(evaluate_patient, jobs).with_columns(
        pl.col("burden").map_elements(group_of, return_dtype=pl.String).alias("group")
    )
    summary = summarise_coverage(rows)
    write_csv(rows, REPORTS / "e2" / f"development_{model}_patients.csv")
    write_csv(summary, REPORTS / "e2" / f"development_{model}.csv")
    return summary


def summarise_decisions(rows: pl.DataFrame) -> pl.DataFrame:
    """E4 by threshold and strategy, for all patients and for those near the threshold."""
    near = rows.filter((pl.col("burden") - pl.col("threshold")).abs() <= 0.05)
    parts = [rows.with_columns(group=pl.lit("all")), near.with_columns(group=pl.lit("within 5 points"))]
    return (
        pl.concat(parts)
        .group_by(["group", "threshold", "strategy"], maintain_order=True)
        .agg(
            pl.len().alias("patients"),
            pl.col("strips_median").median(),
            pl.col("strips_mean").mean(),
            pl.col("wrong").mean(),
            pl.col("wrong").max().alias("wrong_worst_patient"),
            pl.col("undecided").mean(),
        )
    )


def run_decisions(model: str) -> pl.DataFrame:
    """E4: strips needed to settle a threshold question."""
    seed = int(load("audit")["seed"])
    jobs = [(patient, [seed, number]) for number, patient in enumerate(development_patients(model))]
    rows = spread(evaluate_decisions, jobs)
    summary = summarise_decisions(rows)
    write_csv(rows, REPORTS / "e4" / f"development_{model}_patients.csv")
    write_csv(summary, REPORTS / "e4" / f"development_{model}.csv")
    return summary


def run_stress(model: str) -> pl.DataFrame:
    """E6: coverage when the reviewer makes mistakes, and when beats are found automatically."""
    seed = int(load("audit")["seed"])
    methods = ("M1", "M2", "M4", "M5", "M7")
    patients = development_patients(model)
    priors = leave_one_out_priors(patients)
    parts = []
    for mistakes in (0.0, 0.01, 0.03, 0.05):
        jobs = [
            (patient, prior, methods, [seed, number, 6], mistakes)
            for number, (patient, prior) in enumerate(zip(patients, priors, strict=True))
        ]
        rows = spread(evaluate_patient, jobs)
        parts.append(rows.with_columns(condition=pl.lit(f"{mistakes:.0%} of beats mislabelled")))

    found = detected_patients(model)
    write_csv(pl.DataFrame([one.scores for one in found]), REPORTS / "e6" / f"detector_{model}.csv")
    priors = leave_one_out_priors([one.patient for one in found])
    real = [
        (one.patient, prior, methods, [seed, number, 6], 0.0, one.true_burden)
        for number, (one, prior) in enumerate(zip(found, priors, strict=True))
    ]
    parts.append(spread(evaluate_patient, real).with_columns(condition=pl.lit("beats found automatically")))
    rows = pl.concat(parts).with_columns(
        pl.col("burden").map_elements(group_of, return_dtype=pl.String).alias("group")
    )
    summary = pl.concat(
        [
            summarise_coverage(part.drop("condition")).with_columns(condition=pl.lit(name))
            for (name,), part in rows.group_by(["condition"], maintain_order=True)
        ]
    )
    write_csv(rows, REPORTS / "e6" / f"development_{model}_patients.csv")
    write_csv(summary, REPORTS / "e6" / f"development_{model}.csv")
    return summary


def run_alone(model: str) -> pl.DataFrame:
    """M0: the model without any checking."""
    result = pl.DataFrame([run_model_alone(model)])
    write_csv(result, REPORTS / "m0" / f"development_{model}.csv")
    return result


EXPERIMENTS = {"m0": run_alone, "e2": run_coverage, "e4": run_decisions, "e6": run_stress}
