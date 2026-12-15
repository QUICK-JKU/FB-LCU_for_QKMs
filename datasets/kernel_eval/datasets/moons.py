"""
Moons dataset 
"""

from __future__ import annotations

import numpy as np

N = 2              # qubit count (2D dataset)
_SEED = 42
_N_SAMPLES = 400   # 50 train + 350 test (per ShofaR)

# Module-level cache for the generated data.
_PREPROCESSED: np.ndarray | None = None
_rng = np.random.default_rng(_SEED)


def name() -> str:
    return "moons"


def load_raw() -> np.ndarray:
    """Generate the Moons dataset via ``sklearn.datasets.make_moons``.
    """
    from sklearn.datasets import make_moons
    X, _ = make_moons(n_samples=_N_SAMPLES, noise=0.0,
                      random_state=_SEED)
    return X.astype(np.float64)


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
    """One 2D sample from the Moons dataset."""
    data = _get_preprocessed()
    idx = _rng.integers(0, len(data))
    return data[idx].copy()
