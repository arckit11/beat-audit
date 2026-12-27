"""Choosing confirmation patients, and keeping the set closed."""

import hashlib
import subprocess
from pathlib import Path

import numpy as np
import pytest

from beataudit.data import confirm
from beataudit.data.confirm import Scan


def make_scans(count: int = 1500) -> list[Scan]:
    rng = np.random.default_rng(0)
    return [
        Scan(f"p{i:05d}", [], int(rng.integers(5_000, 90_000)), rng.random() * 0.7, rng.beta(0.3, 6))
        for i in range(60, 60 + count)
    ]


def test_sets_do_not_overlap_and_follow_the_rules() -> None:
    scans = make_scans()
    sets, counts = confirm.choose_sets(scans)
    members = sets["A"] + sets["B"] + sets["C"]
    assert len(set(members)) == len(members)
    assert (len(sets["A"]), len(sets["B"]), len(sets["C"])) == (200, 100, 50)
    by_name = {s.patient: s for s in scans}
    assert all(by_name[p].usable >= 20_000 and by_name[p].q_share <= 0.5 for p in members)
    assert all(0.02 <= by_name[p].burden <= 0.20 for p in sets["B"])
    dropped = counts["dropped_too_few_usable_beats"] + counts["dropped_too_many_q_beats"]
    assert dropped + counts["qualified"] == counts["scanned"]


def test_candidates_skip_patients_seen_in_planning_and_incomplete_segments() -> None:
    files = [
        f"p{i // 1000:02d}/p{i:05d}/p{i:05d}_s{s:02d}.{kind}"
        for i in range(300)
        for s in range(25)
        for kind in ("atr", "dat", "hea")
        if (s, kind) != (3, "dat")
    ]
    chosen = confirm.candidates([*files, "RECORDS"])
    assert len(chosen) == 240 and min(chosen) == "p00060"
    assert list(chosen) != sorted(chosen)
    for stems in chosen.values():
        assert len(stems) == 20 and not any(stem.endswith("_s03") for stem in stems)


def test_set_stays_closed_without_a_matching_committed_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def git(*command: str) -> None:
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
        subprocess.run(["git", "-C", str(tmp_path), *identity, *command], check=True, capture_output=True)

    plan, mark = tmp_path / "plan.md", tmp_path / "plan.sha256"
    monkeypatch.setattr(confirm, "ROOT", tmp_path)
    monkeypatch.setattr(confirm, "PREREGISTRATION", plan)
    monkeypatch.setattr(confirm, "FINGERPRINT", mark)
    git("init")
    plan.write_text("methods")
    mark.write_text(confirm.hashlib.sha256(b"methods").hexdigest() + "\n")
    git("commit", "--allow-empty", "-m", "start")
    with pytest.raises(SystemExit, match="not committed"):
        confirm.check_preregistered()
    git("add", "plan.sha256")
    git("commit", "-m", "fix the plan")
    confirm.check_preregistered()
    plan.write_text("other methods")
    with pytest.raises(SystemExit, match="changed"):
        confirm.check_preregistered()


def test_published_plan_is_the_one_that_was_fingerprinted() -> None:
    fingerprint = confirm.FINGERPRINT.read_text().split()[0]
    assert hashlib.sha256(confirm.PREREGISTRATION.read_bytes()).hexdigest() == fingerprint
