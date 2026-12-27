"""Train the classifiers and measure them on patients they have not seen (experiment E1)."""

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from beataudit.config import ROOT, load
from beataudit.data.splits import DS1, DS2, assign_folds, records_for
from beataudit.data.windows import load_prepared
from beataudit.evals.classify import best_threshold, decide, report
from beataudit.models import lgbm
from beataudit.models.features import Beats, gather, table

MODELS = ROOT / "artifacts" / "models"
REPORTS = ROOT / "reports" / "e1"

# Trains on the first set of beat indices and returns probabilities for the second.
FitPredict = Callable[[np.ndarray, np.ndarray, int], np.ndarray]


def write_report(path: Path, content: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=1) + "\n")


def out_of_fold(beats: Beats, chosen: np.ndarray, fit_predict: FitPredict, seed: int) -> np.ndarray:
    """Probabilities for the chosen beats, each from a model that never saw that patient."""
    config = load("data")
    fold_of = assign_folds(list(beats.patient[chosen]), config["folds"], config["fold_seed"])
    fold = np.array([fold_of[name] for name in beats.patient[chosen]])
    result = np.empty((len(chosen), 4), dtype=np.float32)
    for number in range(config["folds"]):
        held_out = fold == number
        result[held_out] = fit_predict(chosen[~held_out], chosen[held_out], seed)
    return result


def in_records(beats: Beats, recordings: list[str], names: list[str]) -> np.ndarray:
    """Indices of the beats that come from the named MIT-BIH records."""
    wanted = [i for i, name in enumerate(recordings) if name in {f"mitdb/{n}" for n in names}]
    return np.flatnonzero(np.isin(beats.recording, wanted))


@dataclass(frozen=True)
class Benchmark:
    """The beat indices of every E1 comparison. They are the same for all models and seeds."""

    everything: np.ndarray
    ds1: np.ndarray
    ds2: np.ndarray
    without_202: np.ndarray  # which DS2 beats do not come from record 202
    leaked_train: np.ndarray
    leaked_test: np.ndarray


def benchmark(beats: Beats, recordings: list[str]) -> Benchmark:
    first, second = in_records(beats, recordings, DS1), in_records(beats, recordings, DS2)
    # Wrong on purpose: beats of one patient land on both sides.
    both = np.random.default_rng(0).permutation(np.concatenate([first, second]))
    return Benchmark(
        np.arange(len(beats)),
        first,
        second,
        ~np.isin(second, in_records(beats, recordings, ["202"])),
        np.sort(both[: len(first)]),
        np.sort(both[len(first) :]),
    )


def probabilities(beats: Beats, sets: Benchmark, fit_predict: FitPredict, seed: int) -> dict[str, np.ndarray]:
    """Train one model and seed for every comparison, always testing on beats it has not seen."""
    return {
        "cross_validation": out_of_fold(beats, sets.everything, fit_predict, seed),
        "inside_ds1": out_of_fold(beats, sets.ds1, fit_predict, seed),
        "ds2": fit_predict(sets.ds1, sets.ds2, seed),
        "leaked": fit_predict(sets.leaked_train, sets.leaked_test, seed),
    }


def score(beats: Beats, sets: Benchmark, found: dict[str, np.ndarray]) -> dict[str, Any]:
    """Tables for every comparison. Each V threshold comes from training patients only."""

    def table_for(probability: np.ndarray, index: np.ndarray, threshold: float) -> dict[str, Any]:
        return report(decide(probability, threshold), beats.label[index], beats.patient[index])

    def threshold_for(probability: np.ndarray, index: np.ndarray) -> float:
        return best_threshold(probability, beats.label[index], beats.patient[index])

    threshold = threshold_for(found["cross_validation"], sets.everything)
    ds1 = threshold_for(found["inside_ds1"], sets.ds1)
    keep = sets.without_202
    return {
        "threshold": threshold,
        "ds1_threshold": ds1,
        "cross_validation": table_for(found["cross_validation"], sets.everything, threshold),
        "ds2": table_for(found["ds2"], sets.ds2, ds1),
        "ds2_without_202": table_for(found["ds2"][keep], sets.ds2[keep], ds1),
        "LEAKED_random_beat_split": table_for(found["leaked"], sets.leaked_test, ds1),
    }


def training_beats() -> tuple[Beats, list[str]]:
    pairs = records_for("train")
    return gather([load_prepared(*pair) for pair in pairs]), ["/".join(pair) for pair in pairs]


def train_lightgbm() -> None:
    started = time.time()
    seed = int(load("model")["seed"])
    beats, recordings = training_beats()
    features = table(beats)

    def fit_predict(train: np.ndarray, test: np.ndarray, seed: int) -> np.ndarray:
        model = lgbm.fit(features[train], beats.label[train], beats.patient[train], seed)
        return np.asarray(model.predict(features[test], num_threads=6), dtype=np.float32)

    sets = benchmark(beats, recordings)
    result = score(beats, sets, probabilities(beats, sets, fit_predict, seed))
    MODELS.mkdir(parents=True, exist_ok=True)
    lgbm.fit(features, beats.label, beats.patient, seed).save_model(MODELS / "lightgbm.txt")
    write_report(MODELS / "lightgbm.json", {"threshold": result["threshold"]})
    result["training_seconds"] = round(time.time() - started, 1)
    write_report(REPORTS / "lightgbm.json", result)


def train_cnn() -> None:
    """Three seeds, each reported alone, then their average, which is the model we deploy.

    Finished seeds are kept, so a stopped run continues with the next one.
    """
    import torch

    from beataudit.models import cnn

    beats, recordings = training_beats()
    data = cnn.OnGpu.load(beats)
    sets = benchmark(beats, recordings)
    MODELS.mkdir(parents=True, exist_ok=True)

    def fit_predict(train: np.ndarray, test: np.ndarray, seed: int) -> np.ndarray:
        model, _ = cnn.fit(beats, data, train, seed)
        out: np.ndarray = cnn.predict(model, data, torch.from_numpy(test).cuda()).cpu().numpy()
        return out

    seeds = load("model")["cnn"]["seeds"]
    for seed in seeds:
        path = MODELS / f"cnn_seed{seed}.npz"
        if path.exists():
            continue
        started = time.time()
        found = probabilities(beats, sets, fit_predict, seed)
        final, history = cnn.fit(beats, data, sets.everything, seed)
        torch.save(final.state_dict(), MODELS / f"cnn_seed{seed}.pt")
        result = score(beats, sets, found)
        result["final_validation_loss"] = history
        result["training_seconds"] = round(time.time() - started, 1)
        write_report(REPORTS / f"cnn_seed{seed}.json", result)
        np.savez(path, allow_pickle=False, **found)  # last, because it marks the seed as done
        print(f"seed {seed}: {result['training_seconds']} s", flush=True)

    stored = [dict(np.load(MODELS / f"cnn_seed{seed}.npz")) for seed in seeds]
    average = {name: np.mean([one[name] for one in stored], axis=0) for name in stored[0]}
    result = score(beats, sets, average)
    write_report(MODELS / "cnn.json", {"threshold": result["threshold"]})
    write_report(REPORTS / "cnn.json", result)
