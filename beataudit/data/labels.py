"""Map annotation symbols to the four beat classes."""

import numpy as np

CLASSES = ("N", "S", "V", "F")
N, S, V, F = range(4)
DROPPED = -1

SYMBOLS = {
    "N": N, "L": N, "R": N, "e": N, "j": N, "n": N, "B": N,
    "A": S, "a": S, "J": S, "S": S,
    "V": V, "E": V,
    "F": F,
    "/": DROPPED, "f": DROPPED, "Q": DROPPED, "?": DROPPED,
}  # fmt: skip


def is_beat(symbols: np.ndarray) -> np.ndarray:
    """True for annotations that mark a beat, usable or not. Rhythm and noise marks are False."""
    return np.isin(symbols, list(SYMBOLS))


def to_classes(symbols: np.ndarray) -> np.ndarray:
    """Class number per beat symbol, with DROPPED for paced and unclassifiable beats."""
    names, position = np.unique(symbols, return_inverse=True)
    codes = np.array([SYMBOLS[name] for name in names], dtype=np.int8)
    return codes[position]
