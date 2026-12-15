"""
Checkerboard dataset
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hubregtsen.checkerboard import checkerboard

N = 2              # qubit count (2D dataset)
_SEED = 42
_N_TRAIN = 100     # m train 
_N_TEST = 300      # M test 
_N_SAMPLES = _N_TRAIN + _N_TEST

# Module-level cache for the generated data.
_PREPROCESSED: np.ndarray | None = None
_rng = np.random.default_rng(_SEED)


def name() -> str:
    return "checkerboard"


def load_raw() -> np.ndarray:
    """Generate the Checkerboard dataset (4x4 grid, 40 pts/cell).
    """
    np.random.seed(_SEED)
    X_train, _y_train, X_test, _y_test = checkerboard(_N_TRAIN, _N_TEST)
    return np.vstack([X_train, X_test])


def preprocess(raw: np.ndarray, n: int = N) -> np.ndarray:
    """No preprocessing (natively 2D). Returns the raw array as-is."""
    return raw


def _get_preprocessed() -> np.ndarray:
    """Lazily generate, cache the result."""
    global _PREPROCESSED
    if _PREPROCESSED is None:
        raw = load_raw()
        _PREPROCESSED = preprocess(raw, N)
    return _PREPROCESSED


def get_sample() -> np.ndarray:
    """One 2D sample from the Checkerboard dataset."""
    data = _get_preprocessed()
    idx = _rng.integers(0, len(data))
    return data[idx].copy()
