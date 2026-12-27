"""Uncertainty of an average over patients."""

from collections.abc import Callable

import numpy as np


def patient_interval(
    values: np.ndarray,
    statistic: Callable[[np.ndarray], np.ndarray] = lambda rows: rows.mean(axis=1),
    draws: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    """95% bootstrap interval that redraws whole patients, never single beats.

    values has one row per patient. statistic gets an array of shape (draws, patients, ...) and
    returns one number per draw. Assumes the patients are a random sample of those of interest.
    Source: Efron and Tibshirani, An Introduction to the Bootstrap, percentile interval.
    """
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(values), size=(draws, len(values)))
    low, high = np.nanpercentile(statistic(values[picks]), [2.5, 97.5])
    return float(low), float(high)
