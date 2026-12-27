"""The audit methods on simulated patients whose burden is known."""

import numpy as np
import pytest
from scipy.stats import binom

from beataudit.audit import betting, combined, exact, normal, stopping
from beataudit.evals import coverage, decisions
from beataudit.evals.coverage import Patient

STRIPS, DRAWS = 6000, 1000
BURDENS = [0.0, 0.001, 0.01, 0.10, 0.30, 1.0]


def simulate(burden: float, runs: bool, seed: int = 0) -> Patient:
    """A day of beats with PVCs scattered at random or bunched in long runs, and a fair model."""
    rng = np.random.default_rng(seed)
    beats = np.zeros(STRIPS * 10, dtype=bool)
    wanted = round(burden * beats.size)
    if runs and 0 < wanted < beats.size:
        while beats.sum() < wanted:
            start = rng.integers(beats.size)
            beats[start : start + min(rng.integers(20, 200), wanted - beats.sum())] = True
    else:
        beats[rng.permutation(beats.size)[:wanted]] = True
    called = np.where(beats, rng.random(beats.size) < 0.8, rng.random(beats.size) < 0.004)
    return Patient("p", beats.reshape(-1, 10).mean(axis=1), called.reshape(-1, 10).mean(axis=1))


def prior() -> combined.Prior:
    others = [simulate(b, r, 9) for b in (0.0, 0.002, 0.01, 0.05, 0.2) for r in (False, True)]
    return combined.fit_prior([combined.summarise(p.y, p.f) for p in others])


@pytest.mark.parametrize("budget", [50, 200])
@pytest.mark.parametrize("runs", [False, True], ids=["scattered", "runs"])
@pytest.mark.parametrize("burden", BURDENS)
def test_guaranteed_methods_cover_the_truth(burden: float, runs: bool, budget: int) -> None:
    patient = simulate(burden, runs)
    methods = ("M4", "M5", "M6")
    found = coverage.intervals(patient, budget, DRAWS, prior(), np.random.default_rng(1), methods)
    # Coverage of exactly 95% gives fewer hits than this in one simulation out of 1,000.
    least = binom.ppf(0.001, DRAWS, 0.95)
    for method in methods:
        assert coverage.covers(found[method], patient.burden).sum() >= least, method


@pytest.mark.parametrize("burden", BURDENS)
def test_every_method_gives_finite_ordered_intervals(burden: float) -> None:
    patient = simulate(burden, True)
    found = coverage.intervals(patient, 100, 50, prior(), np.random.default_rng(2))
    assert set(found) == set(coverage.METHODS)
    for low, high in found.values():
        assert np.isfinite(low).all() and np.isfinite(high).all() and (low <= high).all()


def test_usual_interval_collapses_when_nothing_is_found_but_m7_does_not() -> None:
    nothing = np.zeros((3, 100))
    low, high = normal.mean_interval(nothing)
    assert (high - low == 0).all()
    _, upper = combined.combined_interval(
        nothing, np.empty((3, 0)), np.empty((3, 0)), (6000, 0), 0.0, prior(), np.random.default_rng(0)
    )
    assert (upper > 0).all()


@pytest.mark.parametrize("runs", [False, True], ids=["scattered", "runs"])
@pytest.mark.parametrize("burden", BURDENS)
def test_stopping_rule_is_wrong_at_most_one_time_in_twenty(burden: float, runs: bool) -> None:
    patient = simulate(burden, runs)
    picks = coverage.draw_strips(STRIPS, 1500, DRAWS, np.random.default_rng(3))
    for threshold in (0.05, 0.10, 0.15, burden * 0.999, burden * 1.001 + 1e-4):
        if not 0 < threshold < 1:
            continue
        decision, used = stopping.decide(patient.y[picks], threshold, STRIPS)
        wrong = stopping.BELOW if patient.burden > threshold else stopping.ABOVE
        assert (decision == wrong).sum() <= binom.ppf(0.999, DRAWS, 0.05)
        assert ((used >= 1) & (used <= 1500)).all()


def test_checking_everything_gives_the_exact_answer() -> None:
    y = np.random.default_rng(0).random(60).round(1)
    patient = Patient("small", y, np.where(y > 0.5, y, 0))
    found = coverage.intervals(patient, 400, 5, prior(), np.random.default_rng(0), ("M5", "M6"))
    for low, high in found.values():
        assert low == pytest.approx(patient.burden) and high == pytest.approx(patient.burden)
    picks = coverage.draw_strips(60, 400, 5, np.random.default_rng(0))
    decision, _ = stopping.decide(y[picks], patient.burden - 0.001, 60)
    assert (decision == stopping.ABOVE).all()


def test_clopper_pearson_known_values() -> None:
    low, high = exact.clopper_pearson(np.array([0, 10, 100]), 100)
    # Published values for 0, 10 and 100 hits in 100.
    assert low == pytest.approx([0, 0.0490, 0.9638], abs=1e-4)
    assert high == pytest.approx([0.0362, 0.1762, 1], abs=1e-4)


def test_drawing_without_repeats_is_fair() -> None:
    picks = coverage.draw_strips(20, 5, 40_000, np.random.default_rng(0))
    assert (np.diff(np.sort(picks, axis=1), axis=1) > 0).all()
    for column in (0, 4):  # every strip is equally likely in every place
        shares = np.bincount(picks[:, column], minlength=20) / len(picks)
        assert shares == pytest.approx(np.full(20, 0.05), abs=0.006)


@pytest.mark.parametrize(
    ("budget", "unflagged", "flagged", "expected"),
    [
        (100, 900, 900, (50, 50)),
        (100, 900, 0, (100, 0)),
        (100, 900, 7, (93, 7)),
        (100, 20, 900, (20, 80)),
        (100, 30, 40, (30, 40)),
    ],
)
def test_budget_split(budget: int, unflagged: int, flagged: int, expected: tuple[int, int]) -> None:
    assert coverage.split_budget(budget, unflagged, flagged) == expected


def test_prior_fit_recovers_the_source() -> None:
    rng = np.random.default_rng(0)
    rates = rng.beta(0.5, 40, size=3000)
    patients = [combined.Reference(rng.binomial(5000, r), 5000, 0.02) for r in rates]
    fitted = combined.fit_prior(patients)
    assert fitted.a == pytest.approx(0.5, rel=0.1) and fitted.b == pytest.approx(40, rel=0.15)


def test_partial_strips_as_partial_successes_is_acceptable() -> None:
    """The Beta update treats 3 PVCs of 10 as 0.3 of a success. Check it where the prior is true."""
    rng = np.random.default_rng(5)
    source = combined.Prior(0.5, 40, 0.02)
    hits, patients = 0, 3000
    for _ in range(patients // 100):
        rates = rng.beta(source.a, source.b, size=100)
        # Runs: a strip is either free of missed PVCs or half full of them.
        strips = 0.5 * (rng.random((100, 4000)) < 2 * rates[:, None])
        truth = strips.mean(axis=1)
        low, high = combined.combined_interval(
            strips[:, :100], np.empty((100, 0)), np.empty((100, 0)), (4000, 0), 0.0, source, rng
        )
        hits += int(((low <= truth) & (truth <= high)).sum())
    assert hits / patients >= 0.95 - 3 * np.sqrt(0.95 * 0.05 / patients)


def test_ppi_matches_the_reference_package() -> None:
    ppi_py = pytest.importorskip("ppi_py")
    patient = simulate(0.1, True)
    picks = np.random.default_rng(0).permutation(STRIPS)[:200]
    y, f = patient.y[picks], patient.f[picks]
    low, high = normal.ppi_interval(y[None], f[None], patient.f.mean())
    # The package also adds the sampling error of the model's average, which is zero for us:
    # we have the model's answer on every strip. Repeating the strips makes its term vanish.
    many = np.tile(patient.f, 2000)
    theirs = ppi_py.ppi_mean_ci(y, f, many, alpha=0.05, lam=1)
    assert np.ravel(theirs) == pytest.approx([low[0], high[0]], abs=2e-4)


def test_betting_matches_the_reference_package() -> None:
    confseq = pytest.importorskip("confseq.betting")
    x = np.random.default_rng(0).random(200) * 0.3
    low, high = betting.betting_interval(x[None], 10**9)
    theirs = confseq.betting_ci(x, alpha=0.05, breaks=10_000)
    assert [low[0], high[0]] == pytest.approx(list(theirs), abs=0.01)


@pytest.mark.parametrize("strategy", list(decisions.STRATEGIES))
@pytest.mark.parametrize("burden", [0.0, 0.04, 0.10, 0.30])
def test_every_way_of_choosing_strips_keeps_the_error_promise(strategy: str, burden: float) -> None:
    patient = simulate(burden, True)
    x, low, high, population = decisions.values_to_bet_on(
        patient, strategy, DRAWS, 1500, np.random.default_rng(4)
    )
    assert x.min() >= low - 1e-9 and x.max() <= high + 1e-9
    assert x.mean() == pytest.approx(patient.burden, abs=0.002)  # weighted back correctly
    for threshold in (0.05, 0.10, max(burden - 0.003, 0.001), burden + 0.003):
        moved = (threshold - low) / (high - low)
        decision, _ = stopping.decide((x - low) / (high - low), moved, population)
        wrong = stopping.BELOW if patient.burden > threshold else stopping.ABOVE
        assert (decision == wrong).sum() <= binom.ppf(0.999, DRAWS, 0.05)


def test_checked_strips_overrule_a_prior_that_does_not_fit() -> None:
    """Reference patients had few missed PVCs, but this one has them in a third of the strips."""
    strict, rng = combined.Prior(0.3, 60, 0.02), np.random.default_rng(0)
    seen = np.full((1, 50), 1 / 3)
    empty = np.empty((1, 0))
    planned, final = (
        combined.combined_interval(seen, empty, empty, (6000, 0), 0.0, strict, rng, version)
        for version in (combined.AS_PLANNED, combined.FINAL)
    )
    assert planned[1][0] < 1 / 3 < final[1][0]


def test_false_alarms_are_not_trusted_and_good_flags_are() -> None:
    f = np.random.default_rng(0).choice([0.1, 0.2, 0.5], size=(4, 100))
    assert combined.trust_in_model(np.zeros_like(f), f) == pytest.approx(0)
    assert combined.trust_in_model(f, f) == pytest.approx(1)
