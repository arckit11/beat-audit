"""Labels, splits, resampling and strips."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from beataudit.audit.strips import cut_strips
from beataudit.data import download, labels, splits, windows


def test_label_map_matches_the_plan() -> None:
    symbols = np.array(list("NLRejnBAaJSVEF/fQ?"))
    expected = [labels.N] * 7 + [labels.S] * 4 + [labels.V] * 2 + [labels.F] + [labels.DROPPED] * 4
    assert labels.to_classes(symbols).tolist() == expected
    assert not labels.is_beat(np.array(["+", "~", "|", "!", "x"])).any()


def test_standard_benchmark_split() -> None:
    assert len(splits.DS1) == len(splits.DS2) == 22
    assert not set(splits.DS1) & set(splits.DS2)
    # The one known leak in this split: 201 and 202 are the same person.
    shared = {splits.patient_of("mitdb", r) for r in splits.DS1} & {
        splits.patient_of("mitdb", r) for r in splits.DS2
    }
    assert shared == {"mitdb-201"}


def test_incart_patient_comes_from_the_header() -> None:
    assert splits.patient_of("incartdb", "I07", "#<age>: 65\n# patient 3\n") == "incartdb-03"
    with pytest.raises(ValueError, match="no patient number"):
        splits.patient_of("incartdb", "I07", "nothing here")


def test_folds_split_by_patient_and_cover_every_database() -> None:
    patients = [f"{db}-{i}" for db, n in (("a", 47), ("b", 78), ("c", 32)) for i in range(n)]
    folds = splits.assign_folds(patients * 2, 5, 1)  # repeats: several records per patient
    assert folds == splits.assign_folds(patients, 5, 1)
    sizes = np.bincount(list(folds.values()))
    assert set(folds) == set(patients) and sizes.max() - sizes.min() <= 1
    for database in "abc":
        assert {fold for p, fold in folds.items() if p.startswith(database)} == set(range(5))


@pytest.mark.parametrize("rate", [250, 257, 360])
def test_last_beat_stays_on_its_peak_after_resampling(rate: int) -> None:
    """A day of beats: a rounded ratio would put the last ones seconds away from the peak."""
    count = 3 * 3600 * rate
    position = np.arange(rate, count - rate, round(0.9 * rate))
    raw = np.zeros(count)
    for shift, height in ((-1, 0.5), (0, 1.0), (1, 0.5)):
        raw[position + shift] = height
    signal, moved = windows.clean(raw, position, rate)
    around = signal[moved[:, None] + np.arange(-6, 7)].argmax(axis=1) - 6
    assert np.abs(around[-20:]).max() <= 1
    assert np.abs(around).max() <= 1


def test_missing_samples_do_not_spread() -> None:
    raw = np.sin(np.arange(5000) / 20)
    raw[1000:1100] = np.nan
    signal, _ = windows.clean(raw, np.arange(200, 4800, 100), 128)
    assert np.isfinite(signal).all()


@given(
    st.lists(st.floats(0.3, 8.0), min_size=0, max_size=300),
    st.lists(st.booleans(), min_size=300, max_size=300),
)
def test_no_strip_crosses_a_gap_or_a_segment(pauses: list[float], switches: list[bool]) -> None:
    seconds = np.cumsum(pauses)
    segment = np.cumsum(switches[: len(pauses)])
    strips = cut_strips(seconds, segment)
    assert strips.shape[1:] == (10,)
    assert len(np.unique(strips)) == strips.size  # no beat is used twice
    assert (np.diff(strips, axis=1) == 1).all()
    if len(strips):
        assert np.diff(seconds[strips], axis=1).max() <= 4.0 + 1e-9
        assert (segment[strips] == segment[strips][:, :1]).all()
    # Nothing is wasted: fewer than ten beats are left over per unbroken run.
    runs = 1 + int(((np.diff(seconds) > 4.0) | (np.diff(segment) != 0)).sum()) if pauses else 0
    assert len(pauses) - strips.size <= 9 * runs


def test_killed_or_corrupt_download_is_not_trusted(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    source, target = tmp_path / "source", tmp_path / "out" / "file"
    source.write_bytes(b"signal")
    digest = download.file_sha256(source)
    target.parent.mkdir()
    target.write_bytes(b"sig")  # half a file
    assert download.fetch(source.as_uri(), target, digest) == 6
    assert download.fetch(source.as_uri(), target, digest) == 0  # verified copy is reused
    monkeypatch.setattr(download.time, "sleep", lambda _: None)
    with pytest.raises(OSError, match="checksum"):
        download.fetch(source.as_uri(), target, "0" * 64)
    assert target.read_bytes() == b"signal"
