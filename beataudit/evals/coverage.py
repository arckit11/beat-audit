"""How often does each interval contain the true burden? (experiments E2 and E3)

Checking is simulated: draw random strips, reveal their reference labels, build the interval and
compare it with the true burden, 1,000 times per patient.
"""

from dataclasses import dataclass

import numpy as np

from beataudit.audit import betting, combined, exact, normal
from beataudit.audit.combined import STRIP_BEATS
from beataudit.audit.normal import Interval
from beataudit.config import load

METHODS = ("M1", "M2", "M3", "M4", "M5", "M6", "M7")
M7_VERSIONS = {"M7": combined.FINAL, "M7plan": combined.AS_PLANNED}


@dataclass(frozen=True)
class Patient:
    """All strips of one recording: true and predicted share of V beats in each."""

    name: str
    y: np.ndarray
    f: np.ndarray

    @property
    def burden(self) -> float:
        return float(self.y.mean())


def draw_strips(count: int, wanted: int, draws: int, rng: np.random.Generator) -> np.ndarray:
    """Random strips in random order without repeats: `draws` rows of min(wanted, count) indices."""
    wanted = min(wanted, count)
    keys = rng.random((draws, count), dtype=np.float32)
    if wanted < count:
        nearest = np.argpartition(keys, wanted - 1, axis=1)[:, :wanted]
        order = np.argsort(np.take_along_axis(keys, nearest, axis=1), axis=1)
        return np.take_along_axis(nearest, order, axis=1)
    return np.argsort(keys, axis=1)


def review(truth: np.ndarray, mistakes: float, rng: np.random.Generator) -> np.ndarray:
    """What the reviewer writes down for each strip: some PVCs missed, some normal beats called."""
    if mistakes == 0:
        return truth
    pvcs = np.rint(truth * STRIP_BEATS).astype(int)
    kept = rng.binomial(pvcs, 1 - mistakes)
    invented = rng.binomial(STRIP_BEATS - pvcs, mistakes)
    out: np.ndarray = (kept + invented) / STRIP_BEATS
    return out


def split_budget(budget: int, unflagged: int, flagged: int) -> tuple[int, int]:
    """Half the checks for each group. What a small group cannot use goes to the other one."""
    for_flagged = min(budget // 2, flagged)
    for_unflagged = min(budget - for_flagged, unflagged)
    return for_unflagged, min(budget - for_unflagged, flagged)


def intervals(
    patient: Patient,
    budget: int,
    draws: int,
    prior: combined.Prior,
    rng: np.random.Generator,
    methods: tuple[str, ...] = METHODS,
    mistakes: float = 0.0,
) -> dict[str, Interval]:
    """Intervals of every method for one patient and one budget, one per random draw.

    mistakes: chance that the reviewer gets a single beat wrong, in either direction.
    """

    def look(truth: np.ndarray) -> np.ndarray:
        return review(truth, mistakes, rng)

    y, f, count = patient.y, patient.f, len(patient.y)
    model_burden = float(f.mean())
    out: dict[str, Interval] = {}
    if set(methods) & {"M1", "M2", "M4", "M5"}:
        picked = draw_strips(count, budget, draws, rng)
        checked = look(y[picked])
        if "M1" in methods:
            out["M1"] = normal.mean_interval(checked)
        if "M2" in methods:
            out["M2"] = normal.ppi_interval(checked, f[picked], model_burden)
        if "M4" in methods:
            # One random beat of a strip is a PVC with probability y.
            hits = (rng.random(checked.shape) < checked).sum(axis=1)
            out["M4"] = exact.clopper_pearson(hits, checked.shape[1])
        if "M5" in methods:
            out["M5"] = betting.betting_interval(checked, count)
    if set(methods) & {"M3", "M6", *M7_VERSIONS}:
        quiet, flagged = np.flatnonzero(f == 0), np.flatnonzero(f > 0)
        sizes = (len(quiet), len(flagged))
        checks = split_budget(budget, *sizes)
        none = np.empty((draws, 0))
        quiet_y = look(y[quiet[draw_strips(sizes[0], checks[0], draws, rng)]]) if checks[0] else none
        flagged_y, flagged_f = none, none
        if checks[1]:
            at = flagged[draw_strips(sizes[1], checks[1], draws, rng)]
            flagged_y, flagged_f = look(y[at]), f[at]
        errors = [quiet_y, flagged_y - flagged_f]
        if "M3" in methods:
            out["M3"] = normal.stratified_interval(errors, list(sizes), model_burden)
        if "M6" in methods:
            out["M6"] = betting.stratified_betting_interval(errors, list(sizes), model_burden)
        for name in [version for version in M7_VERSIONS if version in methods]:
            out[name] = combined.combined_interval(
                quiet_y, flagged_y, flagged_f, sizes, model_burden, prior, rng, M7_VERSIONS[name]
            )
    return out


def covers(interval: Interval, truth: float) -> np.ndarray:
    """True for each draw whose interval contains the truth, with room for rounding only."""
    low, high = interval
    inside: np.ndarray = (low <= truth + 1e-9) & (truth <= high + 1e-9)
    return inside


def width(interval: Interval) -> np.ndarray:
    """Width after cutting the interval to the possible range, 0 to 100%."""
    out: np.ndarray = np.clip(interval[1], 0, 1) - np.clip(interval[0], 0, 1)
    return out


def reference_of(patient: Patient) -> combined.Reference:
    return combined.summarise(patient.y, patient.f)


def evaluate_patient(
    patient: Patient,
    prior: combined.Prior,
    methods: tuple[str, ...],
    seed: list[int],
    mistakes: float = 0.0,
    truth: float | None = None,
) -> list[dict[str, object]]:
    """Coverage and width of every method at every budget, for one patient.

    truth: the real burden, if it is not the average of the strips (automatic beat detection).
    """
    truth = patient.burden if truth is None else truth
    settings = load("audit")
    rows: list[dict[str, object]] = []
    for budget in settings["budgets"]:
        rng = np.random.default_rng([*seed, budget])
        found = intervals(patient, budget, int(settings["draws"]), prior, rng, methods, mistakes)
        for method, interval in found.items():
            rows.append(
                {
                    "patient": patient.name,
                    "burden": truth,
                    "model_burden": float(patient.f.mean()),
                    "strips": len(patient.y),
                    "method": method,
                    "budget": budget,
                    "coverage": float(covers(interval, truth).mean()),
                    "width": float(width(interval).mean()),
                }
            )
    return rows


def leave_one_out_priors(patients: list[Patient]) -> list[combined.Prior]:
    """The prior for each patient, fitted to all the others."""
    references = [reference_of(patient) for patient in patients]
    return [
        combined.fit_prior([r for r, other in zip(references, patients, strict=True) if other.name != p.name])
        for p in patients
    ]
