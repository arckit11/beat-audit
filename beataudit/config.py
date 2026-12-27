"""Load the YAML files in config/."""

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent


@lru_cache
def load(name: str) -> dict[str, Any]:
    """Return config/<name>.yaml as a dictionary."""
    loaded: dict[str, Any] = yaml.safe_load((ROOT / "config" / f"{name}.yaml").read_text())
    return loaded


def raw_dir(database: str) -> Path:
    """Folder that holds the downloaded files of one database."""
    return ROOT / str(load("data")["raw_dir"]) / database
