"""The timing stand-in must match the size limits in the plan."""

import torch

from scripts.time_epoch import BEAT_SAMPLES, CLASSES, CONTEXT_SAMPLES, RR_RATIOS, StandInCnn


def test_stand_in_shape_and_size() -> None:
    model = StandInCnn()
    logits = model(
        torch.zeros(2, 1, BEAT_SAMPLES),
        torch.zeros(2, 1, CONTEXT_SAMPLES),
        torch.zeros(2, RR_RATIOS),
    )
    assert logits.shape == (2, CLASSES)
    assert sum(p.numel() for p in model.parameters()) < 1_000_000
