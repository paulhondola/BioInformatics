import numpy as np
import pytest

from machine_learning.data import TISSUES
from machine_learning.unsupervised import cluster, crosstab, drop_low_variance, project


@pytest.fixture(scope="module")
def clusterings(ds):
    return cluster(ds.X, ds.y)


def test_drop_low_variance(ds):
    X, kept, dropped = drop_low_variance(ds.X, ds.genes)
    var = dict(zip(ds.genes, ds.X.var(axis=0)))
    assert len(dropped) == 10 and X.shape == (480, 65)
    assert max(var[g] for g in dropped) <= min(var[g] for g in kept)
    assert kept == tuple(g for g in ds.genes if g not in dropped)
    assert np.array_equal(X, ds.X[:, [ds.genes.index(g) for g in kept]])


def test_crosstab_counts_every_sample_per_k(ds, clusterings):
    header, rows = crosstab(ds.labels, clusterings)
    assert header == ["Label"] + [f"K{k}_C{c}" for k in (2, 3, 4) for c in range(k)]
    assert [r[0] for r in rows] == sorted(TISSUES)
    for r in rows:
        assert (sum(r[1:3]), sum(r[3:6]), sum(r[6:10])) == (80, 80, 80)


def test_cluster_recovers_separated_blobs():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], 20)
    X = rng.normal(size=(60, 4)) + 50 * np.eye(3, 4)[y]
    assert cluster(X, y, ks=(3,))[0].ari == 1.0


def test_project_constant_gene_is_finite(ds):
    X = ds.X.copy()
    X[:, 0] = 0
    p = project(X, ds.y)
    assert p.coords.shape == (480, 2) and np.isfinite(p.coords).all()
    assert 0 < p.explained[1] <= p.explained[0] < 1
    assert -1 <= p.tissue_silhouette <= 1
