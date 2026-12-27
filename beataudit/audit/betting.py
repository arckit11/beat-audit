"""Betting intervals (M5 and M6): valid at any sample size, for values between 0 and 1.

The idea: to test whether the average is m, bet against it in a game that is fair if the average
really is m. A bettor's money then grows 40-fold with probability at most 1/40. So every m
against which the money did grow that much can be ruled out, and the rest is the interval.
Source: Waudby-Smith and Ramdas, Estimating means of bounded random variables by betting, 2024.
"""

import numpy as np

from beataudit.audit.normal import Interval

LARGEST_BET = 0.75  # share of the money at risk in one round, so it can never reach zero


def bet_sizes(x: np.ndarray, confidence: float) -> np.ndarray:
    """Size of each bet, using only the values seen before it.

    In words: bet more when the values so far vary little. Size = square root of
    (2 log(2/alpha) / (rounds x variance so far)), starting from a variance of 1/4.
    Using later values would break the guarantee.
    """
    rounds = np.arange(1, x.shape[1] + 1)
    average = (0.5 + np.cumsum(x, axis=1)) / (rounds + 1)
    variance = (0.25 + np.cumsum((x - average) ** 2, axis=1)) / (rounds + 1)
    before = np.concatenate([np.full((len(x), 1), 0.25), variance[:, :-1]], axis=1)
    sizes: np.ndarray = np.sqrt(2 * np.log(2 / (1 - confidence)) / (x.shape[1] * before))
    return sizes


def remaining_mean(x: np.ndarray, mean: np.ndarray, population: int) -> np.ndarray:
    """Average of the strips not yet drawn, if the average of all strips were `mean`.

    Drawing without repeats changes what is left: after high values the rest must be lower.
    In words: (population x mean - sum drawn so far) / strips left.
    """
    drawn = np.cumsum(x, axis=1) - x
    left = population - np.arange(x.shape[1])
    out: np.ndarray = (population * mean[:, None] - drawn) / left
    return out


def log_money(x: np.ndarray, mean: np.ndarray, bets: np.ndarray, population: int) -> np.ndarray:
    """Log of the money after betting that the average is above `mean`. One value per draw."""
    fair = remaining_mean(x, mean, population)
    impossible = (fair < 0).any(axis=1)  # the drawn strips already add up to more than allowed
    fair = np.clip(fair, 1e-12, None)
    growth = np.log1p(np.minimum(bets, LARGEST_BET / fair) * (x - fair)).sum(axis=1)
    out: np.ndarray = np.where(impossible, np.inf, growth)
    return out


def lower_bound(x: np.ndarray, population: int, confidence: float) -> np.ndarray:
    """Largest average that can be ruled out from below, by halving the search range.

    This works because the money falls steadily as the tested average rises.
    """
    bets = bet_sizes(x, confidence)
    goal = np.log(2 / (1 - confidence))  # half the error is spent on each side
    low, high = np.zeros(len(x)), np.ones(len(x))
    for _ in range(22):
        middle = (low + high) / 2
        ruled_out = log_money(x, middle, bets, population) >= goal
        low, high = np.where(ruled_out, middle, low), np.where(ruled_out, high, middle)
    return low


def betting_interval(x: np.ndarray, population: int, confidence: float = 0.95) -> Interval:
    """M5. Interval for the average of a population of values in [0, 1].

    x: checked values in the random order they were drawn, one row per draw, without repeats.
    population: number of strips the draws come from. Assumes only random choice and the range.
    """
    if x.shape[1] >= population:  # everything was checked
        return x.mean(axis=1), x.mean(axis=1)
    return lower_bound(x, population, confidence), 1 - lower_bound(1 - x, population, confidence)


def stratified_betting_interval(
    errors: list[np.ndarray], sizes: list[int], model_burden: float, confidence: float = 0.95
) -> Interval:
    """M6. A betting interval for the model's average error in each group, added by group size.

    With two groups each interval has 97.5% confidence, so both are right at the same time in at
    least 95% of draws (Bonferroni). Errors lie between -1 and 1 and are moved to [0, 1] first.
    A group of strips the model did not flag has f = 0, so its errors are already in [0, 1].
    """
    groups = sum(size > 0 for size in sizes)
    each = 1 - (1 - confidence) / groups
    low = np.full(errors[0].shape[0], model_burden)
    high = low.copy()
    for error, size in zip(errors, sizes, strict=True):
        if size == 0:
            continue
        share = size / sum(sizes)
        if error.min() >= 0:
            left, right = betting_interval(error, size, each)
        else:
            left, right = (2 * end - 1 for end in betting_interval((error + 1) / 2, size, each))
        low, high = low + share * left, high + share * right
    return low, high
