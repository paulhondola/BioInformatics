"""Hierarchical, K-means and DBSCAN sweeps scored by Silhouette."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score


@dataclass(frozen=True)
class Partition:
    method: str  # "hierarchical" | "kmeans" | "dbscan"
    param: str  # "K=3" or "eps=0.04190,min_samples=2"
    assign: tuple[int, ...]  # aligned with Dataset.labels, noise = -1
    silhouette: float | None
    eps: float | None = None
    min_samples: int | None = None

    @property
    def k(self) -> int | None:
        """K parsed from a "K=3" param; None for DBSCAN."""
        return int(self.param[2:]) if self.param.startswith("K=") else None

    @property
    def n_clusters(self) -> int:
        return len({a for a in self.assign if a >= 0})

    @property
    def n_noise(self) -> int:
        return sum(1 for a in self.assign if a < 0)


def relabel(assign: Sequence[int]) -> tuple[int, ...]:
    """Renumber cluster ids 0,1,2... by first appearance; -1 (noise) is kept."""
    ids: dict[int, int] = {}
    return tuple(a if a < 0 else ids.setdefault(a, len(ids)) for a in assign)


def silhouette(X: np.ndarray, assign: Sequence[int]) -> float | None:
    """Euclidean Silhouette on non-noise rows; None if fewer than 2 clusters (or all singletons)."""
    a = np.asarray(assign)
    keep = a >= 0
    n = int(keep.sum())
    n_clusters = len(set(a[keep].tolist()))
    if n_clusters < 2 or n_clusters >= n:  # sklearn needs 2 <= clusters <= n - 1
        return None
    return float(silhouette_score(X[keep], a[keep], metric="euclidean"))


def _partition(X: np.ndarray, method: str, k: int, raw: Sequence[int]) -> Partition:
    assign = relabel(raw)
    return Partition(method, f"K={k}", assign, silhouette(X, assign))


def hierarchical_linkage(X: np.ndarray) -> np.ndarray:
    return linkage(X, "average", metric="euclidean")


def hierarchical_sweep(X: np.ndarray, ks=range(2, 7)) -> list[Partition]:
    L = hierarchical_linkage(X)
    return [
        _partition(X, "hierarchical", k, fcluster(L, k, "maxclust").tolist())
        for k in ks
    ]


def kmeans_sweep(X: np.ndarray, ks=range(2, 7)) -> list[Partition]:
    return [
        _partition(
            X,
            "kmeans",
            k,
            KMeans(n_clusters=k, n_init=50, random_state=0).fit_predict(X).tolist(),
        )
        for k in ks
    ]


def eps_candidates(X: np.ndarray) -> list[float]:
    """Sorted distinct upper-triangle pairwise Euclidean distances."""
    return np.unique(pdist(X)).tolist()


def dbscan_sweep(X: np.ndarray, min_samples=(2, 3)) -> list[Partition]:
    # precomputed distances are the very floats eps_candidates returns, so dist <= eps is exact
    D = squareform(pdist(X))
    parts = []
    for m in min_samples:
        for eps in eps_candidates(X):
            raw = DBSCAN(eps=eps, min_samples=m, metric="precomputed").fit_predict(D)
            assign = relabel(raw.tolist())
            parts.append(
                Partition(
                    "dbscan",
                    f"eps={eps:.5f},min_samples={m}",
                    assign,
                    silhouette(X, assign),
                    eps=eps,
                    min_samples=m,
                )
            )
    return parts


def best(parts: list[Partition]) -> Partition | None:
    """Max Silhouette; ties go to smaller K, then smaller eps, then smaller min_samples."""
    scored = [p for p in parts if p.silhouette is not None]
    inf = float("inf")
    return min(
        scored,
        key=lambda p: (
            -p.silhouette,
            inf if p.k is None else p.k,
            inf if p.eps is None else p.eps,
            inf if p.min_samples is None else p.min_samples,
        ),
        default=None,
    )


def eps_window(p: Partition, X: np.ndarray) -> tuple[float, float | None]:
    """[eps, hi): hi = first larger candidate eps whose partition differs (None if none does)."""
    cands = eps_candidates(X)
    D = squareform(pdist(X))
    for eps in cands[bisect_right(cands, p.eps) :]:
        raw = DBSCAN(eps=eps, min_samples=p.min_samples, metric="precomputed")
        if relabel(raw.fit_predict(D).tolist()) != p.assign:
            return p.eps, eps
    return p.eps, None


def by_k(parts: list[Partition], k: int) -> Partition:
    return next(p for p in parts if p.k == k)
