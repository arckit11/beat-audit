"""Download the public databases and verify every file against its published SHA-256."""

import hashlib
import time
import urllib.request
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from beataudit.config import load, raw_dir

WANTED = (".hea", ".dat", ".atr")
ATTEMPTS = 4


def parse_sums(text: str) -> dict[str, str]:
    """Read 'hash name' lines into {name: hash}."""
    pairs = (line.split(maxsplit=1) for line in text.splitlines() if line.strip())
    return {name.strip().lstrip("*"): digest for digest, name in pairs}


def record_names(folder: Path) -> list[str]:
    """Names of the records in a downloaded database, from its RECORDS file."""
    return (folder / "RECORDS").read_text().split()


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fetch(url: str, target: Path, sha256: str) -> int:
    """Download one file unless a verified copy is already there. Returns bytes downloaded.

    Data goes to a .part file first, so a killed run never leaves a half file that looks whole.
    """
    if target.exists() and file_sha256(target) == sha256:
        return 0
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    for attempt in range(1, ATTEMPTS + 1):
        try:
            digest, size = hashlib.sha256(), 0
            with urllib.request.urlopen(url, timeout=60) as response, part.open("wb") as out:
                while block := response.read(1 << 20):
                    out.write(block)
                    digest.update(block)
                    size += len(block)
            if digest.hexdigest() != sha256:
                raise OSError(f"checksum mismatch: {url}")
            part.replace(target)
            return size
        except OSError:
            if attempt == ATTEMPTS:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def fetch_all(jobs: Iterable[tuple[str, Path, str]], connections: int) -> int:
    """Run many downloads at once. Returns the total bytes downloaded."""
    with ThreadPoolExecutor(max_workers=connections) as pool:
        return sum(pool.map(lambda job: fetch(*job), jobs))


def download(databases: list[str] | None = None) -> None:
    """Download and verify the named databases, or all training and development ones."""
    config = load("data")
    for name in databases or list(config["databases"]):
        address = f"{config['base_url']}/{config['databases'][name]['path']}"
        with urllib.request.urlopen(f"{address}/SHA256SUMS.txt", timeout=60) as response:
            sums = parse_sums(response.read().decode())
        folder = raw_dir(name)
        # Only files of listed records: mitdb also ships excerpts and an alternate 102-0.atr.
        fetch(f"{address}/RECORDS", folder / "RECORDS", sums["RECORDS"])
        files = [record + suffix for record in record_names(folder) for suffix in WANTED]
        jobs = [(f"{address}/{file}", folder / file, sums[file]) for file in files]
        started = time.time()
        size = fetch_all(jobs, config["connections"])
        print(
            f"{name}: {len(jobs)} files verified, {size / 1e6:.0f} MB in {time.time() - started:.0f} s",
            flush=True,
        )
