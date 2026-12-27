"""The confirmation run on Icentia11k: E2, E3, E4 and E5 on sets A and B, done once."""

import json
from dataclasses import asdict
from typing import Any

import numpy as np
import polars as pl

from beataudit.audit.combined import Prior, fit_prior
from beataudit.config import ROOT, load
from beataudit.data import confirm
from beataudit.data.stream import MODEL_NAMES, prediction_path
from beataudit.evals.bootstrap import patient_interval
from beataudit.evals.coverage import METHODS, Patient, evaluate_patient, reference_of
from beataudit.evals.decisions import evaluate_decisions
from beataudit.evals.development import summarise_decisions
from beataudit.evals.patients import (
    development_patients,
    group_of,
    load_patient,
    spread,
    summarise_coverage,
    write_csv,
)

REPORTS = ROOT / "reports" / "confirmation"
PRIORS = ROOT / "config" / "frozen_prior.json"


def freeze_priors() -> dict[str, Any]:
    """Fit M7's prior once on all development patients and store it for the confirmation run."""
    priors = {
        model: asdict(fit_prior([reference_of(p) for p in development_patients(model)]))
        for model in MODEL_NAMES
    }
    PRIORS.write_text(json.dumps(priors, indent=1) + "\n")
    return priors


def load_set(model: str, members: list[dict[str, Any]]) -> list[Patient]:
    return [load_patient(prediction_path(model, entry["patient"])) for entry in members]


def with_group(rows: pl.DataFrame) -> pl.DataFrame:
    return rows.with_columns(pl.col("burden").map_elements(group_of, return_dtype=pl.String).alias("group"))


def without_names(rows: pl.DataFrame) -> pl.DataFrame:
    """Replace patient names by numbers. Only summary results are published for this database."""
    order = {name: number for number, name in enumerate(rows["patient"].unique(maintain_order=True), 1)}
    return rows.with_columns(pl.col("patient").replace_strict(order, return_dtype=pl.Int64))


def coverage_rows(patients: list[Patient], prior: Prior, methods: tuple[str, ...], tag: int) -> pl.DataFrame:
    seed = int(load("audit")["seed"])
    jobs = [(patient, prior, methods, [seed, number, tag]) for number, patient in enumerate(patients)]
    return with_group(spread(evaluate_patient, jobs))


def classifier_errors(patients: list[Patient], members: list[dict[str, Any]]) -> dict[str, Any]:
    """M0: how wrong the model's burden is when nobody checks anything."""
    truth = np.array([p.burden for p in patients])
    model = np.array([p.f.mean() for p in patients])
    error = np.abs(model - truth)
    sides = {
        f"wrong_side_of_{level:.0%}": int(((truth > level) != (model > level)).sum())
        for level in load("audit")["thresholds"]
    }
    return {
        "patients": len(patients),
        "median_burden": float(np.median(truth)),
        "patients_with_5_percent_or_more": int((truth >= 0.05).sum()),
        "median_error": float(np.median(error)),
        "mean_error": float(error.mean()),
        "worst_error": float(error.max()),
        **sides,
        "median_q_share": float(np.median([entry["q_share"] for entry in members])),
    }


def unclassifiable_beats(members: list[dict[str, Any]]) -> dict[str, float]:
    """Worst case for beats marked Q: the burden if none or all of them were V."""
    share = np.array([entry["q_share"] for entry in members])
    burden = np.array([entry["burden"] for entry in members])
    none, every = burden * (1 - share), burden * (1 - share) + share
    return {
        "median_burden_without_q": float(np.median(burden)),
        "median_burden_if_no_q_is_v": float(np.median(none)),
        "median_burden_if_every_q_is_v": float(np.median(every)),
        "patients_whose_10_percent_answer_could_change": int(((none <= 0.10) & (every > 0.10)).sum()),
    }


def compare_models(rows: pl.DataFrame) -> pl.DataFrame:
    """E3: width with the CNN minus width with LightGBM, for the same patients."""
    out = []
    keys = ["set", "method", "budget"]
    high = rows.filter(pl.col("burden") >= 0.05, pl.col("method").is_in(["M2", "M7"]))
    for (name, method, budget), part in high.group_by(keys, maintain_order=True):
        wide = part.pivot(on="model", index="patient", values="width")
        difference = (wide["cnn"] - wide["lightgbm"]).to_numpy()
        low, top = patient_interval(difference)
        out.append(
            {
                "set": name,
                "method": method,
                "budget": budget,
                "patients": len(difference),
                "width_lightgbm": wide["lightgbm"].mean(),
                "width_cnn": wide["cnn"].mean(),
                "cnn_minus_lightgbm": float(difference.mean()),
                "difference_low": low,
                "difference_high": top,
            }
        )
    return pl.DataFrame(out)


def analyse() -> None:
    """Every confirmation table, exactly as listed in the preregistration."""
    confirm.check_preregistered()
    lists = json.loads(confirm.LISTS.read_text())
    frozen = {model: Prior(**values) for model, values in json.loads(PRIORS.read_text()).items()}
    all_rows, decisions, refitted, errors = [], [], [], []
    for model in MODEL_NAMES:
        own = fit_prior([reference_of(patient) for patient in load_set(model, lists["C"])])
        for number, name in enumerate(("A", "B")):
            label = {"set": pl.lit(name), "model": pl.lit(model)}
            patients = load_set(model, lists[name])
            errors.append({"set": name, "model": model, **classifier_errors(patients, lists[name])})
            rows = coverage_rows(patients, frozen[model], METHODS, number)
            all_rows.append(rows.with_columns(**label))
            again = coverage_rows(patients, own, ("M7",), number)
            for source, part in (
                ("development", rows.filter(pl.col("method") == "M7")),
                ("set C", again),
            ):
                table = summarise_coverage(part).with_columns(**label, prior=pl.lit(source))
                refitted.append(table)
            seed = int(load("audit")["seed"])
            jobs = [(patient, [seed, i, number]) for i, patient in enumerate(patients)]
            found = summarise_decisions(spread(evaluate_decisions, jobs))
            decisions.append(found.with_columns(**label))
            print(f"{model}, set {name}: done", flush=True)
    rows = pl.concat(all_rows)
    summaries = [
        summarise_coverage(part.drop("set", "model")).with_columns(set=pl.lit(name), model=pl.lit(model))
        for (name, model), part in rows.group_by(["set", "model"], maintain_order=True)
    ]
    write_csv(pl.concat(summaries), REPORTS / "e2_coverage.csv")
    write_csv(without_names(rows), REPORTS / "e2_patients.csv")
    write_csv(compare_models(rows), REPORTS / "e3_width_by_model.csv")
    write_csv(pl.concat(decisions), REPORTS / "e4_decisions.csv")
    write_csv(pl.concat(refitted), REPORTS / "e5_prior.csv")
    write_csv(pl.DataFrame(errors), REPORTS / "m0_model_alone.csv")
    quality = {name: unclassifiable_beats(lists[name]) for name in ("A", "B")}
    (REPORTS / "unclassifiable_beats.json").write_text(json.dumps(quality, indent=1) + "\n")
