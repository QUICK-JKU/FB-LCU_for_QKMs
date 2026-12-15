"""
PLAsTiCC dataset
"""

from __future__ import annotations

import os

import numpy as np

N = 8          # qubit count / PCA dimensions (paper uses up to 26)
_SEED = 42

# Path to the preprocessed 67-dim PLAsTiCC dataset (per Peters et al. 2021).
# Expected format: a single .npy array of shape (3506, 68) = 67 features +
# 1 label column (label last).
"""Preprocessed dataset can be found at https://github.com/rsln-s/Importance-of-Kernel-Bandwidth-in-Quantum-Machine-Learning/"""
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "..", "plasticc_SN_67floats_preprocessed.npy")

# Module-level cache for the preprocessed data.
_PREPROCESSED: np.ndarray | None = None
_rng = np.random.default_rng(_SEED)


def name() -> str:
    return "plasticc"


def load_raw() -> np.ndarray:
    """Load the preprocessed 67-dim PLAsTiCC features.
    """
    path = os.path.abspath(DATA_PATH)
    if not os.path.exists(path):
        raise FileNotFoundError("Preprocessed dataset not found")
    data = np.load(path)
    return data[:, :67].astype(np.float64)


def preprocess(raw: np.ndarray, n: int = N) -> np.ndarray:
    """PCA to ``n`` dims 
    """
    from sklearn.decomposition import PCA
    pca = PCA(n_components=n, random_state=_SEED).fit(raw)
    return pca.transform(raw)


def _get_preprocessed() -> np.ndarray:
    """Lazily load + preprocess, cache the result."""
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
