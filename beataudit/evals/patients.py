"""Load predictions as strips, and write per-patient results and their summaries."""

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from beataudit.audit.strips import cut_strips
from beataudit.config import ROOT, load
from beataudit.data.labels import F, V
from beataudit.data.splits import records_for
from beataudit.evals.bootstrap import patient_interval
from beataudit.evals.coverage import Patient

PREDICTIONS = ROOT / "artifacts" / "predictions"
WORKERS = 10


def load_patient(path: Path, fusion_counts: bool = False) -> Patient:
    """Cut one stored recording into strips and average the truth and the calls in each.

    fusion_counts: also count fusion beats as V, for the sensitivity check.
    """
    with np.load(path) as stored:
        seconds = stored["position"] / float(load("data")["rate_hz"])
        strips = cut_strips(seconds, stored["segment"])
        wanted = [V, F] if fusion_counts else [V]
        truth = np.isin(stored["label"], wanted)[strips].mean(axis=1)
        called = stored["called_v"][strips].mean(axis=1)
        return Patient(str(stored["patient"]), truth, called)


def development_patients(model: str, fusion_counts: bool = False) -> list[Patient]:
    folder = PREDICTIONS / model
    return [load_patient(folder / d / f"{r}.npz", fusion_counts) for d, r in records_for("development")]


def group_of(burden: float) -> str:
    """Burden group of a patient: under 1%, 1 to 5%, 5% or more."""
    low, high = load("audit")["burden_groups"]
    return "under 1%" if burden < low else "1 to 5%" if burden < high else "5% or more"


def spread(work: Callable[..., list[dict[str, Any]]], jobs: list[tuple[Any, ...]]) -> pl.DataFrame:
    """Run one job per patient on several cores and stack the rows."""
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        parts = list(pool.map(work, *zip(*jobs, strict=True)))
    return pl.DataFrame([row for part in parts for row in part])


def summarise_coverage(rows: pl.DataFrame) -> pl.DataFrame:
    """Average over patients, for all patients and for each burden group."""
    everyone = rows.with_columns(pl.lit("all").alias("group"))
    out = []
    keys = ["group", "method", "budget"]
    for (group, method, budget), part in pl.concat([everyone, rows]).group_by(keys, maintain_order=True):
        coverage = part["coverage"].to_numpy()
        low, high = patient_interval(coverage)
        out.append(
            {
                "group": group,
                "method": method,
                "budget": budget,
                "patients": len(part),
                "coverage": coverage.mean(),
                "coverage_low": low,
                "coverage_high": high,
                "patients_below_90": int((coverage < 0.9).sum()),
                "width_mean": part["width"].mean(),
                "width_median": part["width"].median(),
            }
        )
    return pl.DataFrame(out)


def write_csv(frame: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_csv(path, float_precision=6)
