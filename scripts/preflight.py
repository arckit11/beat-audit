"""Check that this machine can build and run the project.

Prints one row per check with OK, MISSING or WARN, and a fix where one is needed.
Exits 1 if anything required is MISSING.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MIN_FREE_DISK_GB = 30.0
MIN_FREE_VRAM_GB = 4.5
MIN_AVAILABLE_RAM_GB = 4.0
PHYSIONET = "https://physionet-open.s3.amazonaws.com"
ADDRESSES = {
    "PyPI": "https://pypi.org/simple/wfdb/",
    "npm": "https://registry.npmjs.org/uplot",
    "GitHub": "https://github.com",
    "Data: mitdb": f"{PHYSIONET}/mitdb/1.0.0/SHA256SUMS.txt",
    "Data: svdb": f"{PHYSIONET}/svdb/1.0.0/SHA256SUMS.txt",
    "Data: incartdb": f"{PHYSIONET}/incartdb/1.0.0/SHA256SUMS.txt",
    "Data: ltafdb": f"{PHYSIONET}/ltafdb/1.0.0/SHA256SUMS.txt",
    "Data: ltdb": f"{PHYSIONET}/ltdb/1.0.0/SHA256SUMS.txt",
    "Data: icentia11k": f"{PHYSIONET}/icentia11k-continuous-ecg/1.0/SHA256SUMS.txt",
}


@dataclass(frozen=True)
class Row:
    """One line of the preflight table."""

    name: str
    status: str  # OK, WARN or MISSING
    detail: str
    fix: str = ""


def judge(name: str, value: float, minimum: float, unit: str, fix: str, required: bool) -> Row:
    """Compare a measured amount with the minimum the plan needs."""
    detail = f"{value:.1f} {unit} (need {minimum:g})"
    if value >= minimum:
        return Row(name, "OK", detail)
    return Row(name, "MISSING" if required else "WARN", detail, fix)


def run(*command: str) -> str | None:
    """Return a command's output, or None if it is absent or fails."""
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip()


def check_tool(tool: str, fix: str) -> Row:
    output = run(tool, "--version")
    if output is None:
        return Row(tool, "MISSING", "not found", fix)
    return Row(tool, "OK", output.splitlines()[0][:48])


def check_python() -> Row:
    version = ".".join(str(part) for part in sys.version_info[:3])
    if sys.version_info[:2] == (3, 12):
        return Row("Python 3.12", "OK", version)
    return Row("Python 3.12", "MISSING", version, "uv python install 3.12 && uv sync")


def check_disk() -> Row:
    free = shutil.disk_usage(ROOT).free / 1e9
    return judge("Free disk", free, MIN_FREE_DISK_GB, "GB", "free some disk space", True)


def check_ram() -> Row:
    fields = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    available = int(fields["MemAvailable"].split()[0]) / 1e6
    fix = "close browsers and other large programs"
    return judge("Available RAM", available, MIN_AVAILABLE_RAM_GB, "GB", fix, False)


def check_gpu() -> Row:
    output = run("nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader,nounits")
    if not output:
        return Row("GPU", "MISSING", "nvidia-smi found no GPU", "install the NVIDIA driver")
    name, free_mib = output.splitlines()[0].rsplit(",", 1)
    free = int(free_mib) * 1024**2 / 1e9
    row = judge("GPU", free, MIN_FREE_VRAM_GB, "GB", "close programs that use the GPU", True)
    return Row(row.name, row.status, f"{name.strip()}, free {row.detail}", row.fix)


def check_torch() -> Row:
    try:
        import torch
    except ImportError:
        return Row("PyTorch on GPU", "MISSING", "torch not installed", "uv sync")
    if not torch.cuda.is_available():
        return Row("PyTorch on GPU", "MISSING", f"{torch.__version__}, no CUDA", "check the driver")
    total = float((torch.ones(8, device="cuda") * 2).sum().item())
    status = "OK" if total == 16.0 else "MISSING"
    return Row("PyTorch on GPU", status, f"{torch.__version__}, test sum {total:g}")


def check_api_key() -> Row:
    """The project must cost nothing, so no paid service key should be in reach."""
    keys = sorted(name for name, value in os.environ.items() if name.endswith("_API_KEY") and value)
    if keys:
        return Row("No paid API key", "WARN", ", ".join(keys)[:48], f"unset {' '.join(keys)}")
    return Row("No paid API key", "OK", "no *_API_KEY variable is set")


def check_push_access() -> Row:
    """A dry-run push proves access without changing the remote."""
    fix = "gh auth login"
    if run("git", "-C", str(ROOT), "ls-remote", "origin") is None:
        return Row("Git remote", "MISSING", "cannot reach origin", fix)
    if run("git", "-C", str(ROOT), "rev-parse", "HEAD") is None:
        return Row("Git remote", "OK", "origin reachable, no commit to test a push with")
    if run("git", "-C", str(ROOT), "push", "--dry-run", "origin", "HEAD") is None:
        return Row("Git remote", "MISSING", "push refused", f"{fix}, or git pull")
    return Row("Git remote", "OK", "origin reachable, push allowed")


def check_address(name: str, url: str) -> Row:
    request = urllib.request.Request(url, headers={"Range": "bytes=0-1023"})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return Row(name, "OK", f"HTTP {response.status}")
    except (urllib.error.URLError, OSError) as error:
        return Row(name, "MISSING", str(error)[:48], "check the internet connection")


def collect() -> list[Row]:
    """Run every check at once and keep the listed order."""
    checks: list[Callable[[], Row]] = [
        lambda: check_tool("git", "sudo apt install git"),
        lambda: check_tool("make", "sudo apt install make"),
        lambda: check_tool("curl", "sudo apt install curl"),
        lambda: check_tool("uv", "see https://docs.astral.sh/uv"),
        lambda: check_tool("node", "sudo apt install nodejs"),
        lambda: check_tool("npm", "sudo apt install npm"),
        check_python,
        check_gpu,
        check_torch,
        check_ram,
        check_disk,
        check_api_key,
        check_push_access,
    ]
    with ThreadPoolExecutor(max_workers=8) as pool:
        local = [pool.submit(check) for check in checks]
        remote = [pool.submit(check_address, name, url) for name, url in ADDRESSES.items()]
        return [job.result() for job in local + remote]


def render(rows: list[Row]) -> str:
    """Lay the rows out as a plain text table."""
    table = [("CHECK", "STATUS", "DETAIL", "FIX")]
    table += [(row.name, row.status, row.detail, row.fix or "-") for row in rows]
    widths = [max(len(line[column]) for line in table) for column in range(4)]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(line, widths, strict=True)).rstrip()
        for line in table
    )


def main() -> int:
    rows = collect()
    print(render(rows))
    missing = sum(row.status == "MISSING" for row in rows)
    warned = sum(row.status == "WARN" for row in rows)
    print(f"\n{len(rows)} checks: {missing} missing, {warned} warnings")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
