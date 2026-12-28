"""Weighted Gaussian kernel density in numpy, and SciPy's prominence-based peak finding.

The density follows SciPy's ``gaussian_kde`` (a scalar ``bw_method`` and ``aweights``-style
covariance); the unit tests are differential against it. The peaks come from SciPy's
``find_peaks``, as in the original study: a loop of our own gave the same peaks 25 times slower.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from alpha_core import DataError
from alpha_patterns.series import FloatArray, IntArray


def weighted_gaussian_kde(
    samples: FloatArray, grid: FloatArray, *, bandwidth_factor: float, weights: FloatArray
) -> FloatArray:
    """Density of ``samples`` on ``grid`` with SciPy's scalar-``bw_method`` semantics.

    The kernel width is ``bandwidth_factor * sqrt(weighted variance)`` where the variance uses the
    ``numpy.cov(aweights=...)`` unbiased correction ``1 / (1 - sum(w^2))`` on normalised weights.
    """
    x = np.asarray(samples, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    g = np.asarray(grid, dtype=np.float64)
    if x.ndim != 1 or x.size < 2:
        raise DataError(f"kde needs >= 2 samples, got shape {x.shape}")
    if w.shape != x.shape:
        raise DataError(f"kde weights must match samples, got {w.shape} vs {x.shape}")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(w)) and np.all(np.isfinite(g))):
        raise DataError("kde inputs contain non-finite values")
    if bool(np.any(w < 0.0)) or float(w.sum()) <= 0.0:
        raise DataError("kde weights must be non-negative with a positive sum")
    if not bandwidth_factor > 0.0:
        raise DataError(f"kde bandwidth_factor must be > 0, got {bandwidth_factor}")
    w = w / w.sum()
    mean = float(np.sum(w * x))
    denom = 1.0 - float(np.sum(w * w))
    if denom <= 0.0:
        raise DataError("kde weights are concentrated on one sample; variance is undefined")
    var = float(np.sum(w * (x - mean) ** 2)) / denom
    if var <= 0.0:
        raise DataError("kde samples have zero weighted variance")
    h2 = var * bandwidth_factor**2
    z = (g[:, None] - x[None, :]) ** 2 / h2
    density = (w[None, :] * np.exp(-0.5 * z)).sum(axis=1) / np.sqrt(2.0 * np.pi * h2)
    return np.asarray(density, dtype=np.float64)


def prominent_peaks(y: FloatArray, *, min_prominence: float) -> IntArray:
    """Indices of local maxima whose prominence is at least ``min_prominence``."""
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 3:
        raise DataError(f"peak finding needs a 1-D array of >= 3 values, got shape {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise DataError("peak finding input contains non-finite values")
    return np.asarray(find_peaks(arr, prominence=min_prominence)[0], dtype=np.intp)
