"""M7 without the classifier: nothing flagged, and an honest comparison of widths."""

import numpy as np
import polars as pl
import pytest

from beataudit.evals.coverage import Patient, intervals
from beataudit.evals.without_model import compare, prior_without_model, saving, without_calls


def made_up_patients(count: int) -> list[Patient]:
    rng = np.random.default_rng(0)
    burdens = rng.beta(0.5, 20, size=count)
    truth = [rng.binomial(10, burden, size=3000) / 10 for burden in burdens]
    return [Patient(str(i), y, y) for i, y in enumerate(truth)]


def test_removing_the_classifier_keeps_the_truth_and_every_call_is_gone() -> None:
    patient = made_up_patients(1)[0]
    bare = without_calls(patient)
    assert bare.burden == patient.burden
    assert not bare.f.any()


def test_result_does_not_depend_on_the_classifier_in_any_way() -> None:
    patients = made_up_patients(30)
    blind = [Patient(p.name, p.y, np.ones_like(p.f)) for p in patients]
    prior = prior_without_model(patients)
    assert prior == prior_without_model(blind)
    found = [
        intervals(without_calls(p), 100, 50, prior, np.random.default_rng(1), ("M7",))["M7"]
        for p in (patients[0], blind[0])
    ]
    np.testing.assert_array_equal(found[0], found[1])


def test_saving() -> None:
    without = np.array([1.0, 2.0, 3.0, 4.0])
    assert saving(without * 0.7, without) == pytest.approx((0.3, 0.3, 0.3))
    assert saving(without * 1.2, without)[0] == pytest.approx(-0.2)


def test_comparison_refuses_different_patients() -> None:
    table = pl.DataFrame(
        {
            "budget": [50, 50],
            "burden": [0.0, 0.1],
            "group": ["a", "b"],
            "coverage": [1.0, 0.8],
            "width": [1, 2],
        }
    )
    assert compare(table, table)[0]["narrower_with"] == 0
    with pytest.raises(ValueError, match="same patients"):
        compare(table, table.reverse())
