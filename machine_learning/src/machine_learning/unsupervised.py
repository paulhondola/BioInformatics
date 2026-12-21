"""PCA and KMeans on z-scored genes; the tissue labels are used only to judge the result."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from machine_learning.data import RANDOM_STATE


@dataclass(frozen=True)
class Projection:
    """PC1/PC2 coordinates; ``tissue_silhouette`` scores the true tissues in that plane."""

    coords: np.ndarray
    explained: tuple[float, float]
    tissue_silhouette: float


def project(X: np.ndarray, y: np.ndarray) -> Projection:
    pca = PCA(2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(StandardScaler().fit_transform(X))
    pc1, pc2 = pca.explained_variance_ratio_.tolist()
    return Projection(coords, (pc1, pc2), float(silhouette_score(coords, y)))


@dataclass(frozen=True)
class Clustering:
    k: int
    assign: np.ndarray
    silhouette: float
    ari: float


def cluster(
    X: np.ndarray, y: np.ndarray, ks: Sequence[int] = (2, 3, 4)
) -> list[Clustering]:
    Z = StandardScaler().fit_transform(X)
    out = []
    for k in ks:
        assign = KMeans(k, n_init=10, random_state=RANDOM_STATE).fit_predict(Z)
        out.append(
            Clustering(
                k,
                assign,
                float(silhouette_score(Z, assign)),
                float(adjusted_rand_score(y, assign)),
            )
        )
    return out


def crosstab(
    labels: np.ndarray, clusterings: Sequence[Clustering]
) -> tuple[list[str], list[list]]:
    """Tissue x cluster sample counts, the K values side by side."""
    header = ["Label"] + [f"K{c.k}_C{i}" for c in clusterings for i in range(c.k)]
    rows = []
    for tissue in sorted(set(labels.tolist())):
        row: list = [tissue]
        for c in clusterings:
            row += np.bincount(c.assign[labels == tissue], minlength=c.k).tolist()
        rows.append(row)
    return header, rows


def drop_low_variance(
    X: np.ndarray, genes: tuple[str, ...], n: int = 10
) -> tuple[np.ndarray, tuple[str, ...], tuple[str, ...]]:
    """Remove the ``n`` least variable genes: (reduced X, kept genes, dropped genes)."""
    order = np.argsort(X.var(axis=0), kind="stable")
    kept = np.sort(order[n:])
    return X[:, kept], tuple(genes[i] for i in kept), tuple(genes[i] for i in order[:n])
