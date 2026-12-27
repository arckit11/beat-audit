"""Experiment E6: find the beats automatically instead of trusting the reference positions."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy import signal as sps
from scipy.ndimage import median_filter, uniform_filter1d

from beataudit.audit.strips import cut_strips
from beataudit.data.labels import DROPPED, V
from beataudit.data.splits import records_for
from beataudit.data.windows import Prepared, load_prepared
from beataudit.evals.coverage import Patient
from beataudit.models.features import RATE
from beataudit.models.predict import Predictor

TOLERANCE = round(0.150 * RATE)


def detect_beats(signal: np.ndarray) -> np.ndarray:
    """Positions of heartbeats in a prepared signal.

    In words: keep the frequencies of the sharp part of a beat (5 to 18 Hz), square the slope,
    smooth over 0.12 s, and take peaks at least 0.25 s apart that reach a fifth of the usual
    peak height nearby. Then move each to the largest swing within 0.08 s.
    Source: the idea of Pan and Tompkins, IEEE Trans. Biomed. Eng. 1985, simplified.
    """
    x = signal.astype(np.float32)
    band = sps.butter(2, [5, 18], btype="bandpass", fs=RATE, output="sos")
    energy = uniform_filter1d(np.gradient(sps.sosfiltfilt(band, x)) ** 2, round(0.12 * RATE))
    block = 2 * RATE
    whole = len(energy) // block
    if whole == 0:
        return np.empty(0, dtype=np.int64)
    highest = energy[: whole * block].reshape(whole, block).max(axis=1)
    usual = median_filter(highest, size=15, mode="nearest")
    height = 0.2 * np.interp(np.arange(len(energy)), (np.arange(whole) + 0.5) * block, usual)
    peaks, _ = sps.find_peaks(energy, height=np.maximum(height, 1e-9), distance=round(0.25 * RATE))
    reach = round(0.08 * RATE)
    peaks = peaks[(peaks >= reach) & (peaks < len(x) - reach)]
    swing = np.abs(x[peaks[:, None] + np.arange(-reach, reach + 1)])
    return np.unique(peaks + swing.argmax(axis=1) - reach)


def match(found: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """For each found beat, the index of its reference beat within 150 ms, or -1.

    A pair counts only if each is the other's nearest, so no reference beat is used twice.
    """

    def nearest(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        right = np.clip(np.searchsorted(b, a), 1, len(b) - 1)
        return np.where(np.abs(b[right] - a) < np.abs(b[right - 1] - a), right, right - 1)

    if len(found) < 2 or len(reference) < 2:
        return np.full(len(found), -1)
    to_reference, to_found = nearest(found, reference), nearest(reference, found)
    mutual = to_found[to_reference] == np.arange(len(found))
    close = np.abs(reference[to_reference] - found) <= TOLERANCE
    return np.where(mutual & close, to_reference, -1)


@dataclass(frozen=True)
class Detected:
    """One recording with automatic beats: its strips, its real burden and detector scores."""

    patient: Patient
    true_burden: float
    scores: dict[str, float | str]


def _find(job: tuple[str, str]) -> tuple[Prepared, np.ndarray]:
    item = load_prepared(*job)
    return item, detect_beats(item.signal)


def detected_patients(model: str) -> list[Detected]:
    """Classify automatically found beats. The reviewer sees the reference label of each.

    A beat that matches no reference beat is an extra: the reviewer calls it "not a PVC", and it
    makes the burden too low. A PVC that was not found can never be checked. Both are real
    errors of the whole system, so the interval is compared with the reference burden.
    """
    predictor = Predictor(model)
    out = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for item, found in pool.map(_find, records_for("development")):
            matched = match(found, item.position)
            label = np.where(matched >= 0, item.label[matched], 0)
            blank = Prepared(item.record, item.patient, item.signal, found, np.zeros(len(found), np.int8))
            called = predictor([blank])[:, V] >= predictor.threshold
            usable = label != DROPPED
            strips = cut_strips(found[usable] / RATE)
            real = item.label[item.label != DROPPED]
            patient = Patient(
                item.patient,
                (label[usable] == V)[strips].mean(axis=1),
                called[usable][strips].mean(axis=1),
            )
            hits = int((matched >= 0).sum())
            scores: dict[str, float | str] = {
                "patient": item.patient,
                "found_share": hits / max(len(item.position), 1),
                "right_share": hits / max(len(found), 1),
                "true_burden": float((real == V).mean()),
                "burden_of_found_beats": patient.burden,
            }
            out.append(Detected(patient, float((real == V).mean()), scores))
    return out
