"""Choose the Icentia11k confirmation patients, and later stream their recordings.

Choosing looks only at the small label files. Signals are downloaded by `stream`, which refuses
to run until the preregistration fingerprint is committed.
"""

import hashlib
import json
import subprocess
import urllib.request
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from beataudit.config import ROOT, load
from beataudit.data.download import fetch, fetch_all, parse_sums
from beataudit.data.labels import DROPPED, V, to_classes
from beataudit.data.windows import read_beats

FOLDER = ROOT / "data" / "icentia"
LISTS = ROOT / "artifacts" / "confirmation" / "patients.json"
FINGERPRINT = ROOT / "reports" / "confirmation" / "preregistration.sha256"
PREREGISTRATION = ROOT / "docs" / "PREREGISTRATION.md"


@dataclass(frozen=True)
class Scan:
    """What the label files of one patient say, over the segments we would use."""

    patient: str
    segments: list[str]
    usable: int
    q_share: float
    burden: float


def address() -> str:
    config = load("data")
    return f"{config['base_url']}/{config['confirmation']['path']}"


def published_sums() -> dict[str, str]:
    """Published SHA-256 of every file. The list is 149 MB, so it is downloaded once."""
    path = FOLDER / "SHA256SUMS.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(f"{address()}/SHA256SUMS.txt", part)
        part.replace(path)
    return parse_sums(path.read_text())


def candidates(files: list[str]) -> dict[str, list[str]]:
    """Patients in shuffled order with their first segments, before any label is read."""
    rules = load("data")["confirmation"]
    kinds: dict[str, set[str]] = defaultdict(set)
    for file in files:
        stem, _, kind = file.rpartition(".")
        if stem.count("/") == 2:
            kinds[stem].add(kind)
    segments: dict[str, list[str]] = defaultdict(list)
    for stem in sorted(kinds):
        if {"atr", "dat", "hea"} <= kinds[stem]:
            segments[stem.split("/")[1]].append(stem)
    names = [name for name in sorted(segments) if int(name[1:]) >= rules["exclude_first"]]
    order = np.random.default_rng(rules["seed"]).permutation(len(names))[: rules["scan_patients"]]
    return {names[i]: segments[names[i]][: rules["segments"]] for i in order}


def scan(patient: str, segments: list[str]) -> Scan:
    """Count usable, unclassifiable and V beats from the label files."""
    labels = [to_classes(read_beats(FOLDER / f"{stem}.atr")[1]) for stem in segments]
    label = np.concatenate(labels)
    usable = int((label != DROPPED).sum())
    burden = float((label == V).sum() / usable) if usable else 0.0
    return Scan(patient, segments, usable, 1 - usable / max(len(label), 1), burden)


def choose_sets(scans: list[Scan]) -> tuple[dict[str, list[str]], dict[str, int]]:
    """Deal qualifying patients, in shuffled order, into sets A, C and B.

    C comes straight after A. If it came after B, the patients left over would lack the burdens
    that B picks, and the prior fitted to C would be skewed.
    """
    rules = load("data")["confirmation"]
    few = [s for s in scans if s.usable < rules["min_usable_beats"]]
    unclear = [s for s in scans if s.usable >= rules["min_usable_beats"] and s.q_share > rules["max_q_share"]]
    out = {s.patient for s in few + unclear}
    good = [s for s in scans if s.patient not in out]
    a, c = rules["set_a"], rules["set_a"] + rules["set_c"]
    low, high = rules["set_b_burden"]
    hard = [s for s in good[c:] if low <= s.burden <= high][: rules["set_b"]]
    sets = {
        "A": [s.patient for s in good[:a]],
        "B": [s.patient for s in hard],
        "C": [s.patient for s in good[a:c]],
    }
    dropped = {
        "scanned": len(scans),
        "dropped_too_few_usable_beats": len(few),
        "dropped_too_many_q_beats": len(unclear),
        "qualified": len(good),
    }
    return sets, dropped | {f"set_{name}": len(members) for name, members in sets.items()}


def digest(content: Any) -> str:
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def select() -> dict[str, Any]:
    """Step 1: download label files, apply the rules and store the patient lists."""
    sums = published_sums()
    chosen = candidates(list(sums))
    jobs = [
        (f"{address()}/{stem}.atr", FOLDER / f"{stem}.atr", sums[f"{stem}.atr"])
        for stems in chosen.values()
        for stem in stems
    ]
    fetch_all(jobs, connections=32)
    with ProcessPoolExecutor(max_workers=6) as pool:
        scans = list(pool.map(scan, chosen, chosen.values(), chunksize=10))
    sets, counts = choose_sets(scans)
    LISTS.parent.mkdir(parents=True, exist_ok=True)
    known = {s.patient: asdict(s) for s in scans}
    stored = {name: [known[p] for p in members] for name, members in sets.items()}
    LISTS.write_text(json.dumps(stored))
    return {**counts, "patient_list_sha256": digest(sets)}


def check_preregistered() -> None:
    """Stop unless the committed fingerprint matches the preregistration on this machine."""
    inside = FINGERPRINT.relative_to(ROOT)
    shown = subprocess.run(["git", "-C", str(ROOT), "show", f"HEAD:{inside}"], capture_output=True, text=True)
    if shown.returncode != 0:
        raise SystemExit("The preregistration fingerprint is not committed. The set stays closed.")
    actual = hashlib.sha256(PREREGISTRATION.read_bytes()).hexdigest()
    if shown.stdout.split()[0] != actual:
        raise SystemExit("docs/PREREGISTRATION.md changed after its fingerprint was committed.")


def fetch_signals(entry: dict[str, Any], sums: dict[str, str]) -> list[Path]:
    """Download the signal files of one patient, several at a time."""
    stems = entry["segments"]
    names = [f"{stem}{kind}" for stem in stems for kind in (".hea", ".dat")]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda name: fetch(f"{address()}/{name}", FOLDER / name, sums[name]), names))
    return [FOLDER / stem for stem in stems]
