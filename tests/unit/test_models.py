"""Features, weights, thresholds and the network, without a GPU or real data."""

import numpy as np
import pytest
import torch

from beataudit.data.labels import DROPPED, V
from beataudit.data.windows import Prepared
from beataudit.evals import classify
from beataudit.models import cnn, features


def recording(name: str, count: int = 60, seed: int = 0) -> Prepared:
    rng = np.random.default_rng(seed)
    position = np.cumsum(rng.integers(90, 120, count))
    signal = rng.normal(size=position[-1] + 50).astype(np.float16)
    label = rng.integers(-1, 4, count).astype(np.int8)
    return Prepared(name, name, signal, position, label)


def test_windows_never_reach_into_another_recording() -> None:
    first, second = recording("a"), recording("b", seed=1)
    loud = Prepared("b", "b", np.full_like(second.signal, 9), second.position, second.label)
    alone, joined = features.gather([first]), features.gather([first, loud])
    reach = features.CONTEXT_OFFSETS
    count = len(alone)
    a = alone.signal[alone.position[:, None] + reach]
    b = joined.signal[joined.position[:count, None] + reach]
    assert np.array_equal(a, b)
    assert np.array_equal(features.table(alone), features.table(joined)[:count])
    assert (joined.label != DROPPED).all()


def test_nearby_average_does_not_mix_recordings() -> None:
    first, second = recording("a"), recording("b", seed=1)
    joined = features.nearby_shapes(features.gather([first, second]))
    alone = [features.nearby_shapes(features.gather([one])) for one in (first, second)]
    assert np.array_equal(joined, np.vstack(alone))


def test_rr_ratios_show_an_early_beat_and_its_pause() -> None:
    position = np.cumsum([100] * 20)
    position[10] -= 40
    ratios = features.rr_ratios(position)
    assert ratios[10, 0] == pytest.approx(np.log(0.6)) and ratios[10, 1] == pytest.approx(np.log(1.4))
    assert np.allclose(ratios[5], 0)


def test_every_patient_has_the_same_weight_within_a_class_mix() -> None:
    label = np.zeros(110, dtype=int)
    patient = np.array(["long"] * 100 + ["short"] * 10)
    weight = features.training_weights(label, patient)
    assert weight[:100].sum() == pytest.approx(weight[100:].sum(), rel=1e-5)


def test_threshold_and_scores() -> None:
    probability = np.array([[0.2, 0, 0.8, 0], [0.7, 0, 0.3, 0], [0.4, 0, 0.6, 0], [0.9, 0.1, 0, 0]])
    label = np.array([V, 0, V, 0])
    patient = np.array(["a", "a", "b", "b"])
    threshold = classify.best_threshold(probability, label, patient)
    assert 0.3 < threshold <= 0.6
    called = classify.decide(probability, threshold)
    assert called.tolist() == [V, 0, V, 0]
    # A V probability below the threshold gives the best other class, never V.
    assert classify.decide(probability, 0.9).tolist() == [0, 0, 0, 0]
    result = classify.report(called, label, patient)
    assert result["classes"]["V"]["recall"] == result["classes"]["V"]["precision"] == 1
    assert sum(map(sum, result["confusion"])) == 4


def test_network_size_and_shape() -> None:
    network = cnn.BeatNet().eval()
    nearby = torch.zeros(2, len(features.BEAT_OFFSETS))
    logits = network(torch.zeros(2, features.CONTEXT), nearby, torch.zeros(2, len(features.RR_NAMES)))
    assert logits.shape == (2, 4)
    assert sum(p.numel() for p in network.parameters()) < 1_000_000


def test_held_out_patients_are_whole_patients() -> None:
    patient = np.repeat([f"p{i}" for i in range(50)], 7)
    held = cnn.hold_out_patients(patient, 0.12, 0).reshape(50, 7)
    assert (held.all(axis=1) | ~held.any(axis=1)).all() and held.all(axis=1).sum() == 6


def test_running_average_moves_towards_the_model() -> None:
    model = torch.nn.Linear(2, 2)
    average = cnn.RunningAverage(model, 0.9)
    torch.nn.init.ones_(model.weight)
    for _ in range(200):
        average.update(model)
    assert torch.allclose(average.model.weight, model.weight, atol=1e-3)
