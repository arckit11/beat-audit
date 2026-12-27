"""The usual large-sample intervals: M1 (labels only), M2 (PPI) and M3 (stratified PPI).

Every function works on many random draws at once: one row per draw, one column per checked
strip. Every function returns (lower, upper), one value per draw.
"""

import numpy as np
from scipy.stats import norm

Interval = tuple[np.ndarray, np.ndarray]


def mean_interval(y: np.ndarray, confidence: float = 0.95) -> Interval:
    """M1. Average of the checked strips, plus or minus 1.96 standard errors.

    In words: standard error = spread between checked strips / square root of their number.
    Assumes the average is close to normally distributed, which needs many strips with PVCs. If
    no checked strip has a PVC the spread is 0, and the interval shrinks to a single point.
    Source: any statistics textbook (Wald interval).
    """
    centre = y.mean(axis=1)
    half = norm.ppf(0.5 + confidence / 2) * y.std(axis=1, ddof=1) / np.sqrt(y.shape[1])
    return centre - half, centre + half


def ppi_interval(y: np.ndarray, f: np.ndarray, model_burden: float, confidence: float = 0.95) -> Interval:
    """M2. Prediction-powered inference: the model's burden, corrected by its average error.

    In words: burden = mean of f over all strips + mean of (y - f) over checked strips. Only the
    error y - f is estimated from the sample, so a good model gives a narrow interval.
    Assumes strips were chosen at random and that the average error is close to normal. The mean
    of f has no sampling error here, because the model has seen every strip.
    Source: Angelopoulos et al., Prediction-powered inference, Science 2023.
    """
    low, high = mean_interval(y - f, confidence)
    return model_burden + low, model_burden + high


def stratified_interval(
    errors: list[np.ndarray], sizes: list[int], model_burden: float, confidence: float = 0.95
) -> Interval:
    """M3. PPI inside groups of strips, then added up by group size.

    errors: per group, the y - f of its checked strips. sizes: how many strips each group has.
    In words: variance = sum over groups of (group share)^2 x variance of errors / strips checked
    x share of the group not checked. The last factor matters when a small group is nearly all
    checked. Assumes the same as M2 inside every group.
    Source: Fisch et al., Stratified prediction-powered inference, 2024.
    """
    total = sum(sizes)
    draws = errors[0].shape[0]
    centre, variance = np.full(draws, model_burden), np.zeros(draws)
    for error, size in zip(errors, sizes, strict=True):
        checked = error.shape[1]
        if size == 0:
            continue
        share = size / total
        centre = centre + share * error.mean(axis=1)
        if 1 < checked < size:
            spread = error.var(axis=1, ddof=1) / checked * (1 - checked / size)
            variance = variance + share**2 * spread
    half = norm.ppf(0.5 + confidence / 2) * np.sqrt(variance)
    return centre - half, centre + half
