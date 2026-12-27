"""M7: model predictions, checked strips and what other patients looked like, combined."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln

from beataudit.audit.normal import Interval

STRIP_BEATS = 10


@dataclass(frozen=True)
class Prior:
    """What other patients tell us before the first strip of a new patient is checked."""

    a: float  # shape of the Beta distribution of the missed-PVC rate
    b: float
    error_variance: float  # typical variance of y - f in flagged strips


@dataclass(frozen=True)
class Reference:
    """Summary of one fully labelled patient, used to fit the prior."""

    missed: float  # sum of y over unflagged strips
    unflagged: int
    error_variance: float  # variance of y - f over flagged strips, nan if fewer than 20


def summarise(y: np.ndarray, f: np.ndarray) -> Reference:
    flagged = f > 0
    enough = flagged.sum() >= 20
    variance = float((y - f)[flagged].var(ddof=1)) if enough else float("nan")
    return Reference(float(y[~flagged].sum()), int((~flagged).sum()), variance)


def fit_prior(patients: list[Reference]) -> Prior:
    """Fit the prior to other patients.

    In words: find the Beta(a, b) under which the missed-PVC counts of the reference patients are
    most likely (beta-binomial maximum likelihood). The typical error variance is their median.
    Assumes a new patient is like a random draw from these patients. This is the assumption that
    makes the method's guarantee an average one, and it can fail.
    Source: empirical Bayes, e.g. Efron, Large-Scale Inference, chapter 1.
    """
    missed = np.array([p.missed for p in patients])
    strips = np.array([p.unflagged for p in patients], dtype=float)
    missed, strips = missed[strips > 0], strips[strips > 0]

    def unlikeliness(logs: np.ndarray) -> float:
        a, b = np.exp(np.clip(logs, -12, 12))
        return -float((betaln(a + missed, b + strips - missed) - betaln(a, b)).sum())

    best = minimize(unlikeliness, np.log([0.5, 50.0]), method="Nelder-Mead")
    a, b = np.exp(np.clip(best.x, -12, 12))
    variance = float(np.nanmedian([p.error_variance for p in patients]))
    return Prior(float(a), float(b), variance)


def combined_interval(
    y_unflagged: np.ndarray,
    error_flagged: np.ndarray,
    sizes: tuple[int, int],
    model_burden: float,
    prior: Prior,
    rng: np.random.Generator,
    pseudo_count: float = 5,
    posterior_draws: int = 4000,
    confidence: float = 0.95,
    whole_beats: bool = True,
) -> Interval:
    """M7. sizes: number of unflagged and flagged strips in the recording.

    Unflagged strips, did the model miss anything? The missed rate has the distribution
    Beta(a + sum of y, b + n - sum of y). It never shrinks to zero just because nothing was
    found. Counting a strip with 3 of 10 PVCs as 0.3 of a success is an approximation.
    With `whole_beats` the missed PVCs in the unchecked strips are then drawn as a whole number
    (beta-binomial), so that "none at all" is a possible answer. Without it the lower end is
    always slightly above zero, which is wrong for every patient with no missed PVC.

    Flagged strips, how wrong is the model? The average error follows a Student t distribution
    around the checked average. Its variance is mixed with `pseudo_count` observations of the
    typical variance in other patients, so it cannot be zero.

    Strips already checked are known, so only the rest is uncertain. Random values from the two
    parts are weighted by group size and added; the 2.5% and 97.5% points give the interval.
    Assumes strips were chosen at random within each group, and that the new patient resembles
    the reference patients. Then it is right 95% of the time on average over patients.
    """
    draws = len(y_unflagged)
    total = sum(sizes)
    n_unflagged, n_flagged = y_unflagged.shape[1], error_flagged.shape[1]
    burden = np.full((draws, posterior_draws), model_burden)
    if sizes[0] > 0:
        seen = y_unflagged.sum(axis=1)[:, None]
        shape = (draws, posterior_draws)
        rate = rng.beta(prior.a + seen, prior.b + n_unflagged - seen, size=shape)
        left = sizes[0] - n_unflagged
        missed = rng.binomial(left * STRIP_BEATS, rate) / STRIP_BEATS if whole_beats else left * rate
        burden += (seen + missed) / total
    if sizes[1] > 0:
        average = error_flagged.mean(axis=1) if n_flagged else np.zeros(draws)
        squares = ((error_flagged - average[:, None]) ** 2).sum(axis=1)
        freedom = max(n_flagged - 1, 0) + pseudo_count
        variance = (squares + pseudo_count * prior.error_variance) / freedom
        spread = np.sqrt(variance / max(n_flagged, 1) * (1 - n_flagged / sizes[1]))
        noise = rng.standard_t(freedom, size=(draws, posterior_draws))
        burden += sizes[1] / total * (average[:, None] + spread[:, None] * noise)
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(np.clip(burden, 0, 1), [tail, 100 - tail], axis=1)
    return low, high
