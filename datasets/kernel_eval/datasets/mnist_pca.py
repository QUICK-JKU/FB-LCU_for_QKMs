"""
MNIST + PCA dataset (digits 3 & 5)
"""

from __future__ import annotations

import numpy as np

N = 20          # qubit count / PCA dimensions
_SEED = 42

# Module-level cache for the preprocessed data.
_PREPROCESSED: np.ndarray | None = None
_rng = np.random.default_rng(_SEED)


def name() -> str:
    return "mnist_pca"


def load_raw() -> np.ndarray:
    """Fetch MNIST digits 3 & 5, flatten
    """
    from sklearn.datasets import fetch_openml
    mnist = fetch_openml("mnist_784", version=1, as_frame=False,
                         parser="liac-arff")
    X, y = mnist.data.astype(np.float64), mnist.target.astype(int)
    mask = np.isin(y, [3, 5])
    return X[mask]


def preprocess(raw: np.ndarray, n: int = N) -> np.ndarray:
    """Standardize (mean 0, std 1) + PCA to ``n`` dims. Returns ``(N, n)``."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(raw)
    x = scaler.transform(raw)
    pca = PCA(n_components=n, random_state=_SEED).fit(x)
    return pca.transform(x)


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
