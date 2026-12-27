"""Step 2 of the confirmation run: download each patient, predict, and delete the signal."""

import json
import time
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import wfdb

from beataudit.data import confirm
from beataudit.data.labels import to_classes
from beataudit.data.windows import Prepared, clean, read_beats
from beataudit.models.predict import PREDICTIONS, Predictor, save_prediction

MODEL_NAMES = ("lightgbm", "cnn")
AHEAD = 3  # patients downloaded before they are needed


def prediction_path(model: str, patient: str) -> Path:
    return PREDICTIONS / model / "icentia11k" / f"{patient}.npz"


def prepare_segment(stem: Path, patient: str) -> Prepared:
    recording = wfdb.rdrecord(str(stem))
    sample, symbols = read_beats(stem.with_suffix(".atr"))
    signal, position = clean(recording.p_signal[:, 0], sample, int(recording.fs))
    return Prepared(stem.name, patient, signal, position, to_classes(symbols))


def prepare_patient(entry: dict[str, Any], sums: dict[str, str]) -> list[Prepared]:
    """Download and prepare all segments of one patient, then delete the raw signal files."""
    stems = confirm.fetch_signals(entry, sums)
    items = [prepare_segment(stem, entry["patient"]) for stem in stems]
    for stem in stems:
        stem.with_suffix(".dat").unlink()
    return [item for item in items if len(item.position)]


def prepared_ahead(entries: list[dict[str, Any]], sums: dict[str, str]) -> Iterator[list[Prepared]]:
    """Prepare patients in the background, a few ahead, so the models never wait long."""
    with ThreadPoolExecutor(max_workers=AHEAD) as pool:
        waiting: list[Future[list[Prepared]]] = []
        for entry in entries:
            waiting.append(pool.submit(prepare_patient, entry, sums))
            if len(waiting) > AHEAD:
                yield waiting.pop(0).result()
        for job in waiting:
            yield job.result()


def stream() -> None:
    """Predict every patient of sets A, B and C with both models. Continues where it stopped."""
    confirm.check_preregistered()
    lists = json.loads(confirm.LISTS.read_text())
    entries = [entry for name in ("A", "B", "C") for entry in lists[name]]
    todo = [
        entry
        for entry in entries
        if not all(prediction_path(model, entry["patient"]).exists() for model in MODEL_NAMES)
    ]
    print(f"{len(entries) - len(todo)} of {len(entries)} patients already done", flush=True)
    predictors = [Predictor(name) for name in MODEL_NAMES]
    sums = confirm.published_sums()
    started = time.time()
    for number, items in enumerate(prepared_ahead(todo, sums), start=1):
        for predictor in predictors:
            probability = predictor(items)
            if not np.isfinite(probability).all():
                raise ValueError(f"{items[0].patient}: prediction is not a number")
            path = prediction_path(predictor.name, items[0].patient)
            save_prediction(path, items, probability, predictor.threshold)
        if number % 10 == 0:
            print(f"{number} of {len(todo)} after {time.time() - started:.0f} s", flush=True)
