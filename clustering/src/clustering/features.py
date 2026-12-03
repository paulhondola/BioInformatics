"""3-mer frequency features."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from itertools import product
from pathlib import Path

import numpy as np

K_MER = 3
KMERS: tuple[str, ...] = tuple("".join(p) for p in product("ACGT", repeat=K_MER))


def kmer_frequencies(seqs: Sequence[str], k: int = K_MER) -> np.ndarray:
    """Overlapping k-mer frequencies, shape (n, 4**k); k-mers with non-ACGT bases are skipped."""
    index = {"".join(p): i for i, p in enumerate(product("ACGT", repeat=k))}
    X = np.zeros((len(seqs), 4**k))
    for row, seq in enumerate(seqs):
        for i in range(len(seq) - k + 1):
            j = index.get(seq[i : i + k])
            if (
                j is not None
            ):  # None must never reach numpy: it would index every column
                X[row, j] += 1
        X[row] /= X[row].sum()
    return X


def write_features_csv(labels: Sequence[str], X: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", *KMERS])
        for label, row in zip(labels, X):
            w.writerow([label, *(f"{v:.6f}" for v in row)])
