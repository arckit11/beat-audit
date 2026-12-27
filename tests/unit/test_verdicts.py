"""The decision rules, on made-up tables that should give each answer."""

import polars as pl
import pytest

from beataudit.evals import verdicts


def coverage(**changes: tuple[float, float, float]) -> pl.DataFrame:
    """changes: method_set = (coverage, upper end, width). Same values for both budgets."""
    usual = {"M1": (0.7, 0.8, 1.0), "M2": (0.75, 0.8, 0.7), "M4": (0.98, 0.99, 4.0), "M7": (0.97, 0.98, 1.5)}
    rows = []
    for name in ("A", "B"):
        for method, values in usual.items():
            middle, high, width = changes.get(f"{method}_{name}", values)
            for budget in (100, 200):
                rows.append(
                    {
                        "set": name,
                        "model": "lightgbm",
                        "group": "all",
                        "method": method,
                        "budget": budget,
                        "coverage": middle,
                        "coverage_high": high,
                        "width_mean": width,
                        "patients": 100,
                        "patients_below_90": 5,
                    }
                )
    return pl.DataFrame(rows)


def test_h1() -> None:
    judge = verdicts.usual_intervals_are_too_optimistic
    assert judge(coverage()) == "supported"
    assert judge(coverage(M1_A=(0.93, 0.96, 1.0))) == "unclear"
    assert judge(coverage(M2_A=(0.96, 0.97, 1.0))) == "not supported"


def test_h2() -> None:
    judge = verdicts.combined_is_honest_and_narrower
    assert judge(coverage()) == "supported"
    assert judge(coverage(M7_A=(0.94, 0.96, 1.5))) == "unclear"
    assert judge(coverage(M7_A=(0.90, 0.93, 1.5))) == "not supported"
    assert judge(coverage(M7_A=(0.99, 0.99, 4.5))) == "not supported"


def test_h4_needs_both_sets() -> None:
    judge = verdicts.settings_carry_over
    assert judge(coverage()) == "supported"
    assert judge(coverage(M7_B=(0.90, 0.93, 1.5))) == "not supported"
    assert judge(coverage(M7_B=(0.94, 0.96, 1.5))) == "unclear"


@pytest.mark.parametrize(
    ("lightgbm_error", "low", "high", "answer"),
    [
        (0.01, 0.001, 0.004, "supported"),  # LightGBM is better, and the CNN is wider
        (0.01, -0.004, -0.001, "not supported"),
        (0.03, -0.004, -0.001, "supported"),  # the CNN is better, and it is narrower
        (0.03, -0.001, 0.001, "unclear"),
    ],
)
def test_h3_follows_the_better_model(lightgbm_error: float, low: float, high: float, answer: str) -> None:
    alone = pl.DataFrame(
        {"set": ["B", "B"], "model": ["lightgbm", "cnn"], "mean_error": [lightgbm_error, 0.02]}
    )
    widths = pl.DataFrame(
        {
            "set": ["B"],
            "method": ["M7"],
            "budget": [200],
            "difference_low": [low],
            "difference_high": [high],
        }
    )
    assert verdicts.better_classifier_is_narrower(alone, widths) == answer


def test_targets() -> None:
    found = verdicts.targets(coverage(M7_B=(0.93, 0.95, 3.5)))
    assert found["S1 coverage at least 95%, set A, 200 strips"]
    assert not found["S1 coverage at least 95%, set B, 200 strips"]
    assert not found["S3 at least 25% narrower than M4, set B, 100 strips"]
