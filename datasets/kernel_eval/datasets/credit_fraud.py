"""
ULB Credit Card Fraud Detection dataset.

"""

from __future__ import annotations

import numpy as np

N = 20         # qubit count 
_SEED = 42

# Module-level cache for the preprocessed data.
_PREPROCESSED: np.ndarray | None = None
_rng = np.random.default_rng(_SEED)


def name() -> str:
    return "credit_fraud"


def load_raw() -> np.ndarray:
    """Load the ULB Credit Card Fraud dataset, select nominal (class 1) only.

    Returns a ``(N_nominal, 28)`` float64 array.
    One-time download (cached by sklearn in ``~/scikit_learn_data``).
    """
    from sklearn.datasets import fetch_openml
    cc = fetch_openml("creditcard", version=1, as_frame=False,
                      parser="liac-arff")
    X, y = cc.data.astype(np.float64), cc.target.astype(str)
    # One-class setup: keep only nominal (non-fraud) samples.
    mask = y == "1"
    X = X[mask]
    return X.reshape(X.shape[0], -1)  # (N_nominal, 28)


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
