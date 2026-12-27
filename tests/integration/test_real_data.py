"""Checks on the downloaded recordings. Skipped where the data is absent, for example in CI."""

import numpy as np
import pytest

from beataudit.audit.strips import cut_strips
from beataudit.config import load
from beataudit.data import splits
from beataudit.data.labels import DROPPED
from beataudit.data.windows import load_prepared
from beataudit.models.features import RATE

try:
    RECORDS = splits.records_for("train") + splits.records_for("development")
    ready = all(splits.prepared_path(*record).exists() for record in RECORDS)
except FileNotFoundError:
    RECORDS, ready = [], False
pytestmark = pytest.mark.skipif(not ready, reason="recordings not downloaded")

PARTS = 4
# The published label file of this record marks one beat at the very end, one sample too late.
PUBLISHED_PAST_END = ("svdb", "860")


def peak_offset(signal: np.ndarray, position: np.ndarray) -> float:
    """Typical distance in samples from a marked beat to the largest swing near it."""
    reach = round(0.15 * RATE)
    inside = position[(position >= reach) & (position < len(signal) - reach)]
    windows = np.abs(signal[inside[:, None] + np.arange(-reach, reach + 1)].astype(np.float32))
    return float(np.median(windows.argmax(axis=1) - reach))


@pytest.mark.parametrize("part", range(PARTS))
def test_last_beats_sit_on_their_peaks(part: int) -> None:
    """A wrong resampling ratio shows up as a distance that grows during the recording.

    The last beats are compared with the whole recording, because some recordings start in noise.
    """
    drifted = []
    for database, record in RECORDS[part::PARTS]:
        item = load_prepared(database, record)
        past_end = int((item.position >= len(item.signal)).sum())
        assert past_end == (1 if (database, record) == PUBLISHED_PAST_END else 0)
        usual, last = (peak_offset(item.signal, p) for p in (item.position, item.position[-300:]))
        if abs(usual - last) > 0.05 * RATE:
            drifted.append((database, record, usual, last))
    assert not drifted


def test_no_patient_is_in_two_splits() -> None:
    train = {splits.read_patient(*record) for record in splits.records_for("train")}
    development = {splits.read_patient(*record) for record in splits.records_for("development")}
    assert len(train) == 43 + 78 + 32 and len(development) == 84 + 7
    assert not train & development
    # Icentia11k is a separate database. Its first patients were seen in planning and are left out.
    assert load("data")["confirmation"]["exclude_first"] == 60


@pytest.mark.parametrize("part", range(PARTS))
def test_no_real_strip_crosses_a_gap(part: int) -> None:
    kept = total = 0
    for database, record in splits.records_for("development")[part::PARTS]:
        item = load_prepared(database, record)
        seconds = item.position[item.label != DROPPED] / RATE
        strips = cut_strips(seconds)
        assert np.diff(seconds[strips], axis=1).max() <= load("data")["gap_seconds"]
        kept, total = kept + strips.size, total + len(seconds)
    assert kept / total > 0.98  # leftovers are rare


def test_the_alignment_check_would_catch_a_rounded_ratio() -> None:
    """The pilot rounded 128/257 to 1/2. The check above must notice that."""
    item = load_prepared("incartdb", "I01")
    rounded = np.rint(item.position * (257 / 128) / 2).astype(int)
    usual, last = peak_offset(item.signal, item.position), peak_offset(item.signal, rounded[-300:])
    spread = np.ptp([peak_offset(item.signal, rounded[k : k + 40]) for k in range(0, len(rounded) - 40, 40)])
    assert abs(usual - last) > 0.05 * RATE or spread > 0.1 * RATE
