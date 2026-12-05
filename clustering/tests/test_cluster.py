import numpy as np
import pytest

from clustering.cluster import (
    Partition,
    best,
    dbscan_sweep,
    eps_candidates,
    eps_window,
    hierarchical_sweep,
    kmeans_sweep,
    relabel,
)
from clustering.features import kmer_frequencies

BLOBS = np.array([[0, 0], [0, 0.1], [0.1, 0], [5, 5], [5, 5.1], [5.1, 5]])


def test_relabel_first_appearance():
    assert relabel([2, 2, 0, -1, 1]) == (0, 0, 1, -1, 2)


def test_two_blobs_best_k2_both_methods():
    for sweep in (hierarchical_sweep, kmeans_sweep):
        b = best(sweep(BLOBS, ks=range(2, 5)))
        assert b.param == "K=2" and b.assign == (0, 0, 0, 1, 1, 1)


def test_dbscan_single_cluster_has_no_silhouette():
    parts = dbscan_sweep(BLOBS)
    big = [p for p in parts if p.n_clusters == 1]
    assert big and all(p.silhouette is None for p in big)


def test_best_none_when_nothing_scored():
    assert best([Partition("dbscan", "x", (0, 0, -1), None)]) is None


def test_best_tie_prefers_smaller_k():
    a = Partition("kmeans", "K=3", (0, 1, 2), 0.5)
    b = Partition("kmeans", "K=2", (0, 0, 1), 0.5)
    assert best([a, b]) is b


def test_eps_candidates_distinct_sorted():
    c = eps_candidates(BLOBS)
    assert c == sorted(set(c)) and len(c) <= 15


def test_real_silhouettes_match_probe(dataset):
    X = kmer_frequencies(dataset.seqs)
    h = {p.param: p.silhouette for p in hierarchical_sweep(X)}
    assert h["K=2"] == pytest.approx(0.50, abs=0.01)
    assert h["K=3"] == pytest.approx(0.37, abs=0.01)
    hb = best(hierarchical_sweep(X))
    chicken = hb.assign[dataset.labels.index("Gallus_gallus")]
    assert hb.param == "K=2" and sum(1 for a in hb.assign if a == chicken) == 1


def test_real_dbscan_best(dataset):
    X = kmer_frequencies(dataset.seqs)
    b = best(dbscan_sweep(X))
    lo, hi = eps_window(b, X)
    assert b.n_clusters == 2 and b.silhouette == pytest.approx(0.41, abs=0.01)
    assert b.assign[dataset.labels.index("Gallus_gallus")] == -1
    assert hi == pytest.approx(0.0440, abs=1e-4)
    assert hi - lo < 0.005  # narrow window, discussed in notes


def test_eps_window_skips_candidates_with_same_partition():
    X = np.array([[0.0], [1.0], [3.0], [10.0], [11.0]])  # candidates 1,2,3,7,8,...
    p = next(q for q in dbscan_sweep(X, (2,)) if q.eps == 2.0)
    assert eps_window(p, X) == (2.0, 7.0)  # eps=3 gives the same partition
