"""Automatic beat detection, matching and reviewer mistakes."""

import numpy as np

from beataudit.evals.coverage import review
from beataudit.evals.stress import detect_beats, match


def test_detector_finds_beats_of_either_direction() -> None:
    rng = np.random.default_rng(0)
    truth = np.cumsum(rng.integers(80, 140, size=500))
    signal = rng.normal(0, 0.02, truth[-1] + 200)
    shape = np.exp(-0.5 * (np.arange(-8, 9) / 2.0) ** 2)
    for number, place in enumerate(truth):
        signal[place - 8 : place + 9] += shape * (1 if number % 3 else -1)
    found = detect_beats(signal)
    pairs = match(found, truth)
    assert (pairs >= 0).mean() > 0.99 and len(np.unique(pairs[pairs >= 0])) >= 0.99 * len(truth)


def test_matching_uses_each_reference_beat_once() -> None:
    pairs = match(np.array([100, 105, 300, 700]), np.array([102, 310, 500]))
    assert pairs.tolist() == [0, -1, 1, -1]


def test_reviewer_mistakes_have_the_right_rate() -> None:
    rng = np.random.default_rng(0)
    truth = np.repeat([0.0, 0.5, 1.0], 100_000)
    seen = review(truth, 0.03, rng).reshape(3, -1).mean(axis=1)
    assert np.allclose(seen, [0.03, 0.5, 0.97], atol=0.001)
    assert review(truth, 0.0, rng) is truth
