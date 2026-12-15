"""
Fashion-MNIST dataset for the dresses v shirts
"""

from __future__ import annotations

import numpy as np

N = 8          # qubit count / PCA dimensions (paper uses up to 26)
_SEED = 42

# Module-level cache for the preprocessed data.
_PREPROCESSED: np.ndarray | None = None
_rng = np.random.default_rng(_SEED)


def name() -> str:
    return "fashion_mnist"


def load_raw() -> np.ndarray:
    """Load Fashion-MNIST, select classes 3 (dress) and 6 (shirt), flatten."""
    from tensorflow.keras.datasets import fashion_mnist
    (x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
    x_all = np.concatenate([x_train, x_test], axis=0).astype(np.float64)
    y_all = np.concatenate([y_train, y_test], axis=0)
    mask = np.isin(y_all, [3, 6])
    x_sel = x_all[mask]
    return x_sel.reshape(x_sel.shape[0], -1)  # (N, 784)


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
