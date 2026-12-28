"""Groups of price shapes: windows cut down to their turning points, and k-means over them.

Provenance: the method and `silhouette_score` are those of Project-ALPHA `pip_miner.py`, which came
from github.com/neurotrader888/TechnicalAnalysisAutomation `pip_pattern_miner.py` @da99c20 (MIT).
K-means is `scipy.cluster.vq` with its k-means++ start (Arthur and Vassilvitskii, 2007), the
silhouette is Rousseeuw (1987). The turning points are the carried `alpha_patterns.pips`.

Changed on purpose: the original picks the best and the worst group by what they earned in training
and trades those two. Here a group is chosen by nothing. Every group is shown, and the number of
groups comes from the shapes alone, never from a return, so choosing it is not a try.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.cluster.vq import ClusterError, kmeans2, vq
from scipy.spatial.distance import cdist

SILHOUETTE_ROWS = 1000  # the silhouette needs every pair of rows


@dataclass(frozen=True)
class Groups:
    centers: np.ndarray  # one row a group: the rescaled prices at its turning points
    silhouette: float  # -1 to 1: how clearly the groups stand apart


def nearest(rows: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """The number of the closest centre for each row."""
    return vq(rows, centers)[0]


def kmeans_pp(
    rows: np.ndarray, k: int, *, seed: int, max_iter: int = 300
) -> tuple[np.ndarray, np.ndarray]:
    """Centres and labels: SciPy's k-means from a k-means++ start; same seed, same answer."""
    if not 2 <= k < len(rows):
        raise ValueError(f"k must be from 2 to {len(rows) - 1}, not {k}")
    try:
        return kmeans2(rows, k, iter=max_iter, minit="++", rng=seed, missing="raise")
    except ClusterError as error:
        raise ValueError("the windows hold fewer different shapes than groups asked for") from error


def silhouette_score(rows: np.ndarray, labels: np.ndarray) -> float:
    """Mean of (b - a) / max(a, b): a is the distance inside the group, b to the next group."""
    tags = np.unique(labels)
    if len(tags) < 2:
        return 0.0
    dist = cdist(rows, rows)
    counts = np.array([(labels == c).sum() for c in tags])
    sums = np.stack([dist[:, labels == c].sum(axis=1) for c in tags], axis=1)
    own = np.searchsorted(tags, labels)
    at = np.arange(len(rows))
    inside = sums[at, own] / np.maximum(counts[own] - 1, 1)
    means = sums / counts
    means[at, own] = np.inf
    outside = means.min(axis=1)
    widest = np.maximum(inside, outside)
    scores = np.divide(outside - inside, widest, out=np.zeros(len(rows)), where=widest > 0)
    return float(np.where(counts[own] > 1, scores, 0.0).mean())


def make_groups(rows: np.ndarray, *, low: int = 5, high: int = 20, seed: int = 7) -> Groups:
    """The groups of the training windows: from `low` to `high` of them, the clearest count."""
    rng = np.random.default_rng(seed)
    some = rng.choice(len(rows), min(SILHOUETTE_ROWS, len(rows)), replace=False)
    best: Groups | None = None
    for k in range(low, min(high, len(rows) - 1) + 1):
        centers, labels = kmeans_pp(rows, k, seed=seed)
        score = silhouette_score(rows[some], labels[some])
        if best is None or score > best.silhouette:
            best = Groups(centers, score)
    if best is None:
        raise ValueError(f"{len(rows)} windows are too few for {low} groups")
    return best


def begins(labels: np.ndarray, group: int) -> np.ndarray:
    """Positions where a run of windows of `group` begins.

    Neighbouring windows share all bars but one, so a shape that stays for a week is one event. The
    first day of the run is used, because the best day of it is known only later.
    """
    inside = labels == group
    before = np.concatenate([[False], inside[:-1]])
    return np.flatnonzero(inside & ~before)
