"""Stop checking as soon as it is clear whether the burden is above or below a threshold."""

import numpy as np

from beataudit.audit.betting import LARGEST_BET, remaining_mean

ABOVE, BELOW, UNDECIDED = 1, -1, 0


def money_paths(x: np.ndarray, threshold: float, population: int) -> tuple[np.ndarray, np.ndarray]:
    """Log money after each strip for two bettors: one bets on "above", one on "below".

    In words: each round, bet (average so far - threshold) / (variance so far + that difference
    squared), and nothing when the evidence points the other way. This is close to the bet that
    makes money grow fastest. If the burden is not above the threshold, the first bettor's money
    reaches 20 with probability at most 1/20, no matter how often we look (Ville's inequality).
    Source: Waudby-Smith and Ramdas 2024, the "approximate GRAPA" bet.
    """
    rounds = np.arange(1, x.shape[1] + 1)
    average = (threshold + np.cumsum(x, axis=1)) / (rounds + 1)
    variance = (0.05 + np.cumsum((x - average) ** 2, axis=1)) / (rounds + 1)
    average = np.concatenate([np.full((len(x), 1), threshold), average[:, :-1]], axis=1)
    variance = np.concatenate([np.full((len(x), 1), 0.05), variance[:, :-1]], axis=1)
    fair = remaining_mean(x, np.full(len(x), threshold), population)
    certain_above, certain_below = fair < 0, fair > 1
    fair = np.clip(fair, 1e-9, 1 - 1e-9)
    edge = average - fair
    bet = edge / (variance + edge**2)
    up = np.log1p(np.clip(bet, 0, LARGEST_BET / fair) * (x - fair))
    down = np.log1p(np.clip(-bet, 0, LARGEST_BET / (1 - fair)) * (fair - x))
    above = np.where(certain_above, np.inf, np.cumsum(up, axis=1))
    below = np.where(certain_below, np.inf, np.cumsum(down, axis=1))
    return above, below


def first_time(path: np.ndarray, goal: float) -> np.ndarray:
    """Round in which each row first reaches the goal, or one past the end if it never does."""
    hit = path >= goal
    return np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, path.shape[1] + 1)


def decide(
    x: np.ndarray, threshold: float, population: int, goal: float = 20
) -> tuple[np.ndarray, np.ndarray]:
    """Decision and number of strips checked, for each row of values in drawing order.

    Stops when either bettor has multiplied the starting money by `goal`. At most one of the two
    answers is wrong, so a wrong decision has probability at most 1/goal.
    """
    above, below = money_paths(x, threshold, population)
    last = x.shape[1]
    reached = [first_time(path, float(np.log(goal))) for path in (above, below)]
    decision = np.where(reached[0] < reached[1], ABOVE, BELOW)
    used = np.minimum(*reached)
    decision = np.where(used > last, UNDECIDED, decision)
    if last >= population:  # every strip was checked, so the answer is known
        known = np.where(x.mean(axis=1) >= threshold, ABOVE, BELOW)
        decision = np.where(decision == UNDECIDED, known, decision)
    return decision, np.minimum(used, last)
