"""Decide which patient belongs to which split. Patients never cross splits."""

import re
from pathlib import Path

import numpy as np

from beataudit.config import ROOT, load, raw_dir
from beataudit.data.download import record_names

DS1 = [
    "101",
    "106",
    "108",
    "109",
    "112",
    "114",
    "115",
    "116",
    "118",
    "119",
    "122",
    "124",
    "201",
    "203",
    "205",
    "207",
    "208",
    "209",
    "215",
    "220",
    "223",
    "230",
]
DS2 = [
    "100",
    "103",
    "105",
    "111",
    "113",
    "117",
    "121",
    "123",
    "200",
    "202",
    "210",
    "212",
    "213",
    "214",
    "219",
    "221",
    "222",
    "228",
    "231",
    "232",
    "233",
    "234",
]
SAME_PERSON = {("mitdb", "202"): "201"}  # records 201 and 202 come from one person


def patient_of(database: str, record: str, header: str = "") -> str:
    """Patient name, unique across databases.

    INCART holds several records per patient and gives the number in the header.
    In the other databases each record is one patient, apart from MIT-BIH 201 and 202.
    """
    if database == "incartdb":
        match = re.search(r"#\s*patient\s+(\d+)", header)
        if match is None:
            raise ValueError(f"{record}: no patient number in the header")
        return f"incartdb-{int(match.group(1)):02d}"
    return f"{database}-{SAME_PERSON.get((database, record), record)}"


def read_patient(database: str, record: str) -> str:
    header = (raw_dir(database) / f"{record}.hea").read_text()
    return patient_of(database, record, header)


def records_for(role: str) -> list[tuple[str, str]]:
    """(database, record) pairs with the given role, without the paced records."""
    config = load("data")
    return [
        (name, record)
        for name, entry in config["databases"].items()
        if entry["role"] == role
        for record in record_names(raw_dir(name))
        if record not in config["excluded_records"].get(name, [])
    ]


def assign_folds(patients: list[str], folds: int, seed: int) -> dict[str, int]:
    """Deal shuffled patients into folds, one database at a time so every fold has each."""
    rng = np.random.default_rng(seed)
    fold_of: dict[str, int] = {}
    for database in sorted({patient.split("-")[0] for patient in patients}):
        members = sorted({p for p in patients if p.split("-")[0] == database})
        for index in rng.permutation(len(members)):
            # Counting on across databases keeps the fold sizes even.
            fold_of[members[index]] = len(fold_of) % folds
    return fold_of


def prepared_path(database: str, record: str) -> Path:
    """Where the prepared signal and beats of one record are stored."""
    return ROOT / str(load("data")["prepared_dir"]) / database / f"{record}.npz"
