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


@dataclass(frozen=True)
class Version:
    """Which refinements M7 uses. The plan's first version has none of them."""

    whole_beats: bool = True
    doubt: float = 0.1  # weight of a vague second prior, for patients unlike the reference ones
    tune_trust: bool = True


FINAL = Version()
AS_PLANNED = Version(whole_beats=False, doubt=0.0, tune_trust=False)
VAGUE = (0.5, 5.0)  # Beta shape of the second prior: missed rates up to about 40% are possible


def draw_missed_rate(
    seen: np.ndarray, checked: int, prior: Prior, doubt: float, draws: int, rng: np.random.Generator
) -> np.ndarray:
    """Random missed-PVC rates given the checked unflagged strips, one row per value of `seen`.

    In words: start from the reference patients' Beta(a, b), and with chance `doubt` from a vague
    Beta(0.5, 5) instead. Checked strips update both shapes, and also how likely each one is. If
    far more PVCs were missed than the reference patients suggest, the vague one takes over.
    Source: robust mixture priors, Schmidli et al., Biometrics 2014.
    """
    shape = (len(seen), draws)
    row = seen[:, None]
    rate = rng.beta(prior.a + row, prior.b + checked - row, size=shape)
    if doubt == 0:
        return rate

    def log_chance(a: float, b: float) -> np.ndarray:
        """How well a Beta(a, b) prior predicted what was seen."""
        out: np.ndarray = betaln(a + seen, b + checked - seen) - betaln(a, b)
        return out

    odds = np.log(doubt / (1 - doubt)) + log_chance(*VAGUE) - log_chance(prior.a, prior.b)
    vague_chance = 1 / (1 + np.exp(-np.clip(odds, -50, 50)))
    vague = rng.beta(VAGUE[0] + row, VAGUE[1] + checked - row, size=shape)
    return np.where(rng.random(shape) < vague_chance[:, None], vague, rate)


def trust_in_model(y: np.ndarray, f: np.ndarray) -> np.ndarray:
    """How far the model's strip values should be believed inside flagged strips, 0 to 1.

    In words: the slope of y against f in the checked strips. If the flags are all false alarms,
    y does not move with f, the slope is 0 and the model is ignored.
    Source: "power tuning" in Angelopoulos et al., PPI++, 2023.
    """
    if f.shape[1] < 2:
        return np.zeros(len(f))
    from_mean = f - f.mean(axis=1, keepdims=True)
    slope = ((y - y.mean(axis=1, keepdims=True)) * from_mean).sum(axis=1)
    out: np.ndarray = np.clip(slope / ((from_mean**2).sum(axis=1) + 1e-9), 0, 1)
    return out


def combined_interval(
    y_unflagged: np.ndarray,
    y_flagged: np.ndarray,
    f_flagged: np.ndarray,
    sizes: tuple[int, int],
    model_burden: float,
    prior: Prior,
    rng: np.random.Generator,
    version: Version = FINAL,
    pseudo_count: float = 5,
    posterior_draws: int = 4000,
    confidence: float = 0.95,
) -> Interval:
    """M7. sizes: number of unflagged and flagged strips in the recording.

    Unflagged strips, did the model miss anything? The missed rate gets the distribution of
    `draw_missed_rate`. It never shrinks to zero just because nothing was found. Counting a strip
    with 3 of 10 PVCs as 0.3 of a success is an approximation. The missed PVCs in the unchecked
    strips are then drawn as a whole number, so that "none at all" is a possible answer.

    Flagged strips, how wrong is the model? With t the trust in the model, the average of
    y - t f follows a Student t distribution around its checked average. Its variance is mixed
    with `pseudo_count` observations of the typical variance in other patients, so that it cannot
    be zero. The average of t f over all flagged strips is known and is added back.

    Strips already checked are known, so only the rest is uncertain. Random values from the two
    parts are weighted by group size and added; the 2.5% and 97.5% points give the interval.
    Assumes strips were chosen at random within each group, and that the new patient resembles
    the reference patients. Then it is right 95% of the time on average over patients.
    """
    draws, total = len(y_unflagged), sum(sizes)
    n_unflagged, n_flagged = y_unflagged.shape[1], y_flagged.shape[1]
    burden = np.zeros((draws, posterior_draws))
    if sizes[0] > 0:
        seen = y_unflagged.sum(axis=1)
        left = sizes[0] - n_unflagged
        rate = draw_missed_rate(seen, n_unflagged, prior, version.doubt, posterior_draws, rng)
        missed = left * rate
        if version.whole_beats:
            missed = rng.binomial(left * STRIP_BEATS, rate) / STRIP_BEATS
        burden += (seen[:, None] + missed) / total
    if sizes[1] > 0:
        trust = trust_in_model(y_flagged, f_flagged) if version.tune_trust else np.ones(draws)
        error = y_flagged - trust[:, None] * f_flagged
        average = error.mean(axis=1) if n_flagged else np.zeros(draws)
        squares = ((error - average[:, None]) ** 2).sum(axis=1)
        freedom = max(n_flagged - 1, 0) + pseudo_count
        variance = (squares + pseudo_count * prior.error_variance) / freedom
        spread = np.sqrt(variance / max(n_flagged, 1) * (1 - n_flagged / sizes[1]))
        noise = rng.standard_t(freedom, size=(draws, posterior_draws))
        # The model's burden is the sum of f over flagged strips, divided by all strips.
        burden += (trust * model_burden)[:, None]
        burden += sizes[1] / total * (average[:, None] + spread[:, None] * noise)
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(np.clip(burden, 0, 1), [tail, 100 - tail], axis=1)
    return low, high
