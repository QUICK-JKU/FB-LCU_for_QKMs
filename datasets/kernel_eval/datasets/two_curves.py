"""
Two-curves dataset
"""

from __future__ import annotations

import numpy as np

"""checkout/install qml_benchmarks libary from: https://github.com/XanaduAI/qml-benchmarks"""
from qml_benchmarks.data.two_curves import generate_two_curves

N = 20          # qubit count / feature dimension
_SEED = 42
_D = 5          # Fourier degree
_OFFSET = 0.1   # class-2 offset
_EPS = 0.01     # noise std
_N_PTS = 300    # number of generated points

# Module-level cache for the preprocessed data.
_PREPROCESSED: np.ndarray | None = None
_rng = np.random.default_rng(_SEED)


def name() -> str:
    return "two_curves"


def _scale_to_pi(X: np.ndarray) -> np.ndarray:
    """Per-feature min-max scale to [-pi/2, pi/2] ."""
    lo = X.min(axis=0)
    hi = X.max(axis=0)
    rng = hi - lo
    rng[rng == 0] = 1.0
    return (X - lo) / rng * np.pi - np.pi / 2


def load_raw() -> np.ndarray:
    """Generate the two-curves dataset at dimension N (D=5, 300 pts)."""
    np.random.seed(_SEED)
    X, _y = generate_two_curves(_N_PTS, N, _D, _OFFSET, _EPS)
    return X


def preprocess(raw: np.ndarray, n: int = N) -> np.ndarray:
    """Scale to [-pi/2, pi/2]. Returns ``(300, n)``."""
    return _scale_to_pi(raw)


def _get_preprocessed() -> np.ndarray:
    """Lazily generate + scale, cache the result."""
    global _PREPROCESSED
    if _PREPROCESSED is None:
        raw = load_raw()
        _PREPROCESSED = preprocess(raw, N)
    return _PREPROCESSED


def get_sample() -> np.ndarray:
    """One preprocessed sample of length N."""
    data = _get_preprocessed()
    idx = _rng.integers(0, len(data))
    return data[idx].copy()
