"""Turn raw recordings into 128 Hz signals with beat positions, classes and patient names.

Windows are not written to disk. The prepared signal is small enough to keep whole, and the
models cut windows from it when they need them.
"""

import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import wfdb
from scipy import signal as sps

from beataudit.config import load, raw_dir
from beataudit.data.download import record_names
from beataudit.data.labels import DROPPED, is_beat, to_classes
from beataudit.data.splits import prepared_path, read_patient, records_for

BEAT_BEFORE, BEAT_AFTER = 0.25, 0.45  # seconds around the marked peak: 0.7 s in total


@dataclass(frozen=True)
class Prepared:
    """One recording, ready for the models."""

    record: str
    patient: str
    signal: np.ndarray  # float16, 128 Hz, scaled so the median beat is 1 high
    position: np.ndarray  # int64 sample of every beat, usable or not
    label: np.ndarray  # int8 class of every beat, DROPPED if not usable


def resample(raw: np.ndarray, rate_in: int, rate_out: int) -> np.ndarray:
    """Change the sampling rate by the exact ratio, with an anti-aliasing filter.

    The ratio is only reduced by its common divisor. Rounding it (for example 128/257 to 1/2)
    would make beat positions drift by seconds over a recording.
    """
    if rate_in == rate_out:
        return raw
    divisor = math.gcd(rate_in, rate_out)
    out: np.ndarray = sps.resample_poly(raw, rate_out // divisor, rate_in // divisor)
    return out


def move_positions(position: np.ndarray, rate_in: int, rate_out: int) -> np.ndarray:
    """Beat positions at the new sampling rate, rounded to the nearest sample."""
    return (2 * position.astype(np.int64) * rate_out + rate_in) // (2 * rate_in)


def beat_heights(signal: np.ndarray, position: np.ndarray, rate: int) -> np.ndarray:
    """Highest minus lowest value within 0.1 s of each beat."""
    reach = round(0.1 * rate)
    inside = position[(position >= reach) & (position < len(signal) - reach)]
    windows = signal[inside[:, None] + np.arange(-reach, reach + 1)]
    heights: np.ndarray = np.ptp(windows, axis=1)
    return heights


def clean(raw: np.ndarray, position: np.ndarray, rate_in: int) -> tuple[np.ndarray, np.ndarray]:
    """Fill missing samples, resample, band-pass and scale. Returns (signal, beat positions)."""
    config = load("data")
    rate = int(config["rate_hz"])
    missing = ~np.isfinite(raw)
    if missing.any():
        fill = np.median(raw[~missing]) if (~missing).any() else 0.0
        raw = np.where(missing, fill, raw)
    signal = resample(raw, rate_in, rate)
    band = sps.butter(2, config["band_hz"], btype="bandpass", fs=rate, output="sos")
    signal = sps.sosfiltfilt(band, signal)
    moved = move_positions(position, rate_in, rate)
    heights = beat_heights(signal, moved, rate)
    scale = float(np.median(heights)) if len(heights) else 1.0
    if not scale > 0:
        scale = 1.0
    scaled = np.clip(signal / scale, -20, 20).astype(np.float16)  # clip artefact spikes
    return scaled, moved


def read_beats(annotation_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(sample, symbol) of every beat annotation, in time order."""
    annotation = wfdb.read_annotations(annotation_path)
    symbols = np.asarray(annotation.symbol)
    beats = is_beat(symbols)
    return np.asarray(annotation.sample)[beats], symbols[beats]


def prepare_record(database: str, record: str) -> Prepared:
    folder = raw_dir(database)
    channel = int(load("data")["databases"][database]["channel"])
    recording = wfdb.rdrecord(str(folder / record), channels=[channel])
    if float(recording.fs) != int(recording.fs):
        raise ValueError(f"{record}: sampling rate {recording.fs} is not a whole number")
    sample, symbols = read_beats(folder / f"{record}.atr")
    signal, position = clean(recording.p_signal[:, 0], sample, int(recording.fs))
    return Prepared(record, read_patient(database, record), signal, position, to_classes(symbols))


def save(prepared: Prepared, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part.npz")
    np.savez(part, **vars(prepared))
    part.replace(path)


def load_prepared(database: str, record: str) -> Prepared:
    with np.load(prepared_path(database, record)) as stored:
        return Prepared(
            str(stored["record"]),
            str(stored["patient"]),
            stored["signal"],
            stored["position"],
            stored["label"],
        )


def _prepare_and_save(job: tuple[str, str]) -> tuple[str, int, int]:
    database, record = job
    path = prepared_path(database, record)
    if not path.exists():
        save(prepare_record(database, record), path)
    prepared = load_prepared(database, record)
    return database, len(prepared.label), int((prepared.label != DROPPED).sum())


def check_counts(roles: tuple[str, ...]) -> dict[str, dict[str, int]]:
    """Count every beat annotation and compare with the numbers in config/data.yaml."""
    counts = {}
    for database, entry in load("data")["databases"].items():
        if entry["role"] not in roles:
            continue
        names = record_names(raw_dir(database))
        with ProcessPoolExecutor(max_workers=6) as pool:
            found = pool.map(_count_beats, [raw_dir(database) / f"{name}.atr" for name in names])
            beats = sum(found)
        if (len(names), beats) != (entry["records"], entry["beats"]):
            raise ValueError(f"{database}: {len(names)} records and {beats} beats, not as expected")
        counts[database] = {"records": len(names), "beats": beats}
    return counts


def _count_beats(path: Path) -> int:
    return len(read_beats(path)[0])


def prepare_all(roles: tuple[str, ...], workers: int = 4) -> dict[str, dict[str, int]]:
    """Prepare every record with one of these roles that is not prepared yet."""
    counts = check_counts(roles)
    jobs = [job for role in roles for job in records_for(role)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for database, beats, usable in pool.map(_prepare_and_save, jobs):
            entry = counts[database]
            entry["prepared_records"] = entry.get("prepared_records", 0) + 1
            entry["prepared_beats"] = entry.get("prepared_beats", 0) + beats
            entry["usable_beats"] = entry.get("usable_beats", 0) + usable
    return counts
