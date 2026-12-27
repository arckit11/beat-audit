"""How many strips settle "is the burden above 10%?" (experiment E4)

Three ways to use the checks, all with the same guarantee: at most 5% wrong decisions.
"""

from typing import Any

import numpy as np

from beataudit.audit import stopping
from beataudit.config import load
from beataudit.evals.coverage import Patient, draw_strips

STRATEGIES = {
    "labels only": "random strips, reference labels only",
    "model-adjusted": "random strips, only the model's error has to be estimated",
    "model-chosen": "strips the model flagged are chosen more often, and weighted back",
}


def values_to_bet_on(
    patient: Patient, strategy: str, draws: int, rounds: int, rng: np.random.Generator
) -> tuple[np.ndarray, float, float, int]:
    """Values whose average is the burden, with their lowest and highest possible value.

    labels only: y. model-adjusted: mean f + (y - f), which varies less if the model is good.
    model-chosen: mean f + (y - f) / (N q), where q is the chance of choosing that strip. Half of
    q is spread evenly and half goes to flagged strips, so no single strip can weigh more than
    two. Dividing by the chance keeps the average right (importance sampling).

    Returns (values, lowest, highest, population). Drawing with repeats has no fixed population.
    """
    y, f, count = patient.y, patient.f, len(patient.y)
    average = float(f.mean())
    if strategy == "labels only":
        return y[draw_strips(count, rounds, draws, rng)], 0.0, 1.0, count
    if strategy == "model-adjusted":
        picked = draw_strips(count, rounds, draws, rng)
        return average + y[picked] - f[picked], average - float(f.max()), average + 1.0, count
    chance = np.full(count, 1 / count) if average == 0 else 0.5 / count + 0.5 * f / f.sum()
    chance = chance / chance.sum()
    picked = rng.choice(count, size=(draws, rounds), p=chance)
    weight = 1 / (count * chance)
    lowest, highest = average - float((f * weight).max()), average + float(((1 - f) * weight).max())
    return average + (y[picked] - f[picked]) * weight[picked], lowest, highest, 10**12


def evaluate_decisions(patient: Patient, seed: list[int]) -> list[dict[str, Any]]:
    """Strips used, wrong answers and undecided cases at each threshold, for one patient."""
    settings = load("audit")
    rows = []
    for number, strategy in enumerate(STRATEGIES):
        rng = np.random.default_rng([*seed, 7, number])
        x, low, high, population = values_to_bet_on(
            patient, strategy, int(settings["draws"]), int(settings["max_strips"]), rng
        )
        x = (x - low) / (high - low)
        for threshold in settings["thresholds"]:
            moved = (threshold - low) / (high - low)
            decision, used = stopping.decide(x, moved, population) if 0 < moved < 1 else certain(x, moved)
            right = stopping.ABOVE if patient.burden > threshold else stopping.BELOW
            rows.append(
                {
                    "patient": patient.name,
                    "burden": patient.burden,
                    "strategy": strategy,
                    "threshold": threshold,
                    "strips_median": float(np.median(used)),
                    "strips_mean": float(used.mean()),
                    "wrong": float((decision == -right).mean()),
                    "undecided": float((decision == stopping.UNDECIDED).mean()),
                }
            )
    return rows


def certain(x: np.ndarray, moved: float) -> tuple[np.ndarray, np.ndarray]:
    """The threshold lies outside the possible range, so the model's calls alone settle it."""
    answer = stopping.ABOVE if moved <= 0 else stopping.BELOW
    return np.full(len(x), answer), np.zeros(len(x), dtype=int)
