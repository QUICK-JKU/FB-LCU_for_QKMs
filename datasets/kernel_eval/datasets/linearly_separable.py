"""
Linearly-separable dataset 
"""

from __future__ import annotations

import numpy as np

"""checkout/install qml_benchmarks libary from: https://github.com/XanaduAI/qml-benchmarks"""
from qml_benchmarks.data.linearly_separable import generate_linearly_separable

N = 20          # qubit count / feature dimension
_SEED = 42
_MARGIN_FRAC = 0.02   # keep |w.x| > 0.02 * d
_N_PTS = 300    # number of generated points

# Module-level cache for the preprocessed data.
_PREPROCESSED: np.ndarray | None = None
_rng = np.random.default_rng(_SEED)


def name() -> str:
    return "linearly_separable"


def _scale_to_pi(X: np.ndarray) -> np.ndarray:
    """Per-feature min-max scale to [-pi/2, pi/2] (paper's angle-embedding range)."""
    lo = X.min(axis=0)
    hi = X.max(axis=0)
    rng = hi - lo
    rng[rng == 0] = 1.0
    return (X - lo) / rng * np.pi - np.pi / 2


def load_raw() -> np.ndarray:
    """Generate the linearly-separable dataset at dimension N (300 pts).
    """
    np.random.seed(_SEED)
    X, _y = generate_linearly_separable(_N_PTS, N, _MARGIN_FRAC * N)
    return np.asarray(X)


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
