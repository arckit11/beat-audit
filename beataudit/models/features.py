"""Inputs shared by both classifiers: cut windows, beat timing and training weights."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter

from beataudit.config import load
from beataudit.data.labels import CLASSES, DROPPED
from beataudit.data.windows import BEAT_AFTER, BEAT_BEFORE, Prepared

RATE = int(load("data")["rate_hz"])
CONTEXT = 6 * RATE  # samples in the context window, centred on the beat
BEAT_OFFSETS = np.arange(-round(BEAT_BEFORE * RATE), round(BEAT_AFTER * RATE))
CONTEXT_OFFSETS = np.arange(-CONTEXT // 2, CONTEXT // 2)
PAD = CONTEXT // 2 + 1
NEIGHBOURS = 10  # beats on each side that define the "nearby average"
RR_NAMES = (
    "before/local",
    "after/local",
    "before/after",
    "two before/local",
    "two after/local",
    "local/recording",
    "before/recording",
    "after/recording",
)


def rr_ratios(position: np.ndarray) -> np.ndarray:
    """Eight log ratios that say how early or late each beat is.

    'before' and 'after' are the times to the neighbouring beats, 'local' is the median of the
    21 nearest intervals, and 'recording' is the median of all of them. Every beat annotation
    counts for timing, also those whose class is dropped. Logs make early and late symmetric.
    """
    count = len(position)
    if count < 3:
        return np.zeros((count, len(RR_NAMES)), dtype=np.float32)
    gaps = np.maximum(np.diff(position), 1).astype(np.float64)
    typical = float(np.median(gaps))
    local = median_filter(np.append(typical, gaps), size=2 * NEIGHBOURS + 1, mode="nearest")
    padded = np.concatenate([[typical, typical], gaps, [typical, typical]])
    before, after = padded[1 : count + 1], padded[2 : count + 2]
    two_before, two_after = padded[:count], padded[3 : count + 3]
    ratios = [
        before / local,
        after / local,
        before / after,
        two_before / local,
        two_after / local,
        local / typical,
        before / typical,
        after / typical,
    ]
    return np.clip(np.log(np.stack(ratios, axis=1)), -2, 2).astype(np.float32)


@dataclass(frozen=True)
class Beats:
    """Usable beats of one or more recordings, with one long padded signal behind them."""

    signal: np.ndarray  # float16
    position: np.ndarray  # sample in signal
    rr: np.ndarray  # float32, eight columns
    label: np.ndarray  # int8
    recording: np.ndarray  # number of the recording each beat came from
    patient: np.ndarray  # patient name of each beat

    def __len__(self) -> int:
        return len(self.position)


def gather(recordings: list[Prepared]) -> Beats:
    """Join recordings, with zeros between them so that no window reaches into the next one."""
    signals, positions, ratios, labels, numbers, patients = [], [], [], [], [], []
    start = 0
    for number, item in enumerate(recordings):
        padded = np.pad(item.signal, PAD)
        usable = item.label != DROPPED
        signals.append(padded)
        positions.append(item.position[usable] + PAD + start)
        ratios.append(rr_ratios(item.position)[usable])
        labels.append(item.label[usable])
        numbers.append(np.full(usable.sum(), number))
        patients.append(np.full(usable.sum(), item.patient))
        start += len(padded)
    return Beats(
        np.concatenate(signals),
        np.concatenate(positions),
        np.concatenate(ratios),
        np.concatenate(labels),
        np.concatenate(numbers),
        np.concatenate(patients),
    )


def nearby_average(shapes: np.ndarray) -> np.ndarray:
    """Average shape of each beat's neighbours: up to ten on each side, and the beat itself."""
    count = len(shapes)
    total = np.cumsum(np.vstack([np.zeros((1, shapes.shape[1])), shapes]), axis=0)
    low = np.maximum(np.arange(count) - NEIGHBOURS, 0)
    high = np.minimum(np.arange(count) + NEIGHBOURS + 1, count)
    average: np.ndarray = (total[high] - total[low]) / (high - low)[:, None]
    return average


def nearby_shapes(beats: Beats, step: int = 1) -> np.ndarray:
    """The nearby average for every beat, never mixing recordings. step skips samples."""
    offsets = BEAT_OFFSETS[::step]
    out = np.empty((len(beats), len(offsets)), dtype=np.float16)
    borders = np.flatnonzero(np.diff(beats.recording, prepend=-1, append=-1))
    for low, high in zip(borders[:-1], borders[1:], strict=True):
        shapes = beats.signal[beats.position[low:high, None] + offsets].astype(np.float32)
        out[low:high] = nearby_average(shapes)
    return out


def table(beats: Beats) -> np.ndarray:
    """Feature table for LightGBM: shape, difference from nearby beats, and timing."""
    shapes = beats.signal[beats.position[:, None] + BEAT_OFFSETS[::2]].astype(np.float32)
    difference = shapes - nearby_shapes(beats, step=2)
    unusual = np.abs(difference).mean(axis=1, keepdims=True)
    return np.hstack([shapes, difference, unusual, beats.rr])


def training_weights(label: np.ndarray, patient: np.ndarray) -> np.ndarray:
    """Weight per beat that balances patients first, then classes.

    Every patient gets the same total weight, so a few long or unusual recordings do not
    dominate. Classes are then lifted by one over the square root of their share: full
    balancing would make the model call far too many rare beats.
    """
    _, who, sizes = np.unique(patient, return_inverse=True, return_counts=True)
    weight = 1.0 / sizes[who]
    share = np.bincount(label, weights=weight, minlength=len(CLASSES)) / weight.sum()
    weight = weight / np.sqrt(np.maximum(share, 1e-6))[label]
    scaled: np.ndarray = (weight / weight.mean()).astype(np.float32)
    return scaled
