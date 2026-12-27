"""What does the classifier add to M7? Exploratory: done after the confirmation run.

M7 learns from three things: the classifier, the checked strips and earlier patients. Here it is
run again on the same confirmation patients with the classifier taken away, so that only the
checks and the earlier patients are left. This comparison was not in the preregistration.
"""

import json
from typing import Any

import numpy as np
import polars as pl

from beataudit.audit.combined import Prior, fit_prior
from beataudit.config import ROOT
from beataudit.data import confirm
from beataudit.evals.bootstrap import patient_interval
from beataudit.evals.confirmation import coverage_rows, load_set
from beataudit.evals.coverage import Patient, reference_of
from beataudit.evals.patients import development_patients, write_csv

MODEL = "lightgbm"
WITH_MODEL = ROOT / "reports" / "confirmation" / "e2_patients.csv"
REPORT = ROOT / "reports" / "exploratory" / "m7_without_classifier.csv"


def without_calls(patient: Patient) -> Patient:
    """The same strips as if there were no classifier: nothing is flagged, so f is 0 everywhere."""
    return Patient(patient.name, patient.y, np.zeros_like(patient.f))


def prior_without_model(patients: list[Patient]) -> Prior:
    """M7's prior when no strip is flagged: it then describes the whole burden of earlier patients.

    The error variance belongs to flagged strips. There are none, so it is never used and set to 0.
    """
    references = [reference_of(without_calls(patient)) for patient in patients]
    shape = fit_prior([type(r)(r.missed, r.unflagged, 0.0) for r in references])
    return Prior(shape.a, shape.b, 0.0)


def saving(with_model: np.ndarray, without: np.ndarray) -> tuple[float, float, float]:
    """How much narrower the average interval is with the classifier, with a 95% interval.

    In words: 1 - average width with the classifier / average width without it. The interval
    redraws patients and keeps the two widths of a patient together. Negative means wider.
    Source: ratio of means with a percentile bootstrap, Efron and Tibshirani.
    """

    def narrower(rows: np.ndarray) -> np.ndarray:
        out: np.ndarray = 1 - rows[..., 0].mean(axis=1) / rows[..., 1].mean(axis=1)
        return out

    pairs = np.stack([with_model, without], axis=1)
    low, high = patient_interval(pairs, narrower)
    return float(narrower(pairs[None])[0]), low, high


def compare(with_model: pl.DataFrame, without: pl.DataFrame) -> list[dict[str, Any]]:
    """One row per budget and burden group. Both tables must list the same patients in order."""
    rows = []
    for budget in without["budget"].unique().sort():
        ours = [table.filter(pl.col("budget") == budget) for table in (with_model, without)]
        if not np.allclose(ours[0]["burden"], ours[1]["burden"], atol=1e-5):
            raise ValueError("the two tables do not list the same patients")
        for group in ("all", *without["group"].unique().sort()):
            chosen = np.full(len(ours[1]), True) if group == "all" else (ours[1]["group"] == group).to_numpy()
            one, two = (table.filter(chosen) for table in ours)
            narrower, low, high = saving(one["width"].to_numpy(), two["width"].to_numpy())
            rows.append(
                {
                    "group": group,
                    "budget": budget,
                    "patients": len(one),
                    "coverage_with": one["coverage"].mean(),
                    "coverage_without": two["coverage"].mean(),
                    "below_90_with": int((one["coverage"] < 0.9).sum()),
                    "below_90_without": int((two["coverage"] < 0.9).sum()),
                    "width_with": one["width"].mean(),
                    "width_without": two["width"].mean(),
                    "narrower_with": narrower,
                    "narrower_low": low,
                    "narrower_high": high,
                    "patients_narrower_with": int((one["width"] < two["width"]).sum()),
                }
            )
    return rows


def explore() -> None:
    """Run M7 without the classifier and compare it with the published confirmation rows."""
    prior = prior_without_model(development_patients(MODEL))
    print(prior)
    lists = json.loads(confirm.LISTS.read_text())
    published = pl.read_csv(WITH_MODEL).filter(pl.col("model") == MODEL, pl.col("method") == "M7")
    rows = []
    for number, name in enumerate(("A", "B")):
        patients = [without_calls(patient) for patient in load_set(MODEL, lists[name])]
        without = coverage_rows(patients, prior, ("M7",), number)
        found = compare(published.filter(pl.col("set") == name), without)
        rows += [{"set": name, **row} for row in found]
    write_csv(pl.DataFrame(rows), REPORT)
