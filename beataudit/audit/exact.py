"""M4: the exact Clopper-Pearson interval."""

import numpy as np
from scipy.stats import beta

from beataudit.audit.normal import Interval


def clopper_pearson(hits: np.ndarray, checked: int, confidence: float = 0.95) -> Interval:
    """Interval for a proportion that is right at least 95% of the time at any sample size.

    hits: number of PVCs among `checked` beats, one random beat from each randomly chosen strip.
    In words: the lower end is the smallest burden that would still give this many hits or more
    in 2.5% of samples, and the upper end is the mirror image. With no hits the upper end is
    about 3.7 / checked (the one-sided version is the "rule of three", 3 / checked).
    Assumes independent draws. Taking one beat per strip is what gives this: ten beats of a
    strip are not independent, because PVCs come in runs. Strips are drawn without repeats,
    which only makes the count less variable and the interval more careful.
    Source: Clopper and Pearson, Biometrika 1934.
    """
    tail = (1 - confidence) / 2
    hits = np.asarray(hits, dtype=float)
    with np.errstate(invalid="ignore"):
        low = np.where(hits > 0, beta.ppf(tail, hits, checked - hits + 1), 0.0)
        high = np.where(hits < checked, beta.ppf(1 - tail, hits + 1, checked - hits), 1.0)
    return low, high
