"""Cut a recording into strips of consecutive usable beats, the unit a person checks."""

import numpy as np

from beataudit.config import load


def cut_strips(seconds: np.ndarray, segment: np.ndarray | None = None) -> np.ndarray:
    """Group usable beats into strips of ten.

    seconds: time of each usable beat, rising within a segment.
    segment: segment number of each beat, if the recording comes in pieces.

    A strip never crosses a gap (a pause longer than gap_seconds) or a segment boundary. Beats
    left over at the end of an unbroken run, fewer than ten, belong to no strip.

    Returns beat indices with one row per strip.
    """
    config = load("data")
    size = int(config["strip_beats"])
    count = len(seconds)
    if count == 0:
        return np.empty((0, size), dtype=np.int64)
    new_run = np.ones(count, dtype=bool)
    new_run[1:] = np.diff(seconds) > float(config["gap_seconds"])
    if segment is not None:
        new_run[1:] |= segment[1:] != segment[:-1]
    starts = np.flatnonzero(new_run)
    lengths = np.diff(np.append(starts, count))
    strips = lengths // size
    # First beat of every strip: the start of its run plus ten for each earlier strip in the run.
    run = np.repeat(np.arange(len(starts)), strips)
    place = np.arange(strips.sum()) - np.repeat(np.cumsum(strips) - strips, strips)
    first = starts[run] + place * size
    index: np.ndarray = first[:, None] + np.arange(size)
    return index
