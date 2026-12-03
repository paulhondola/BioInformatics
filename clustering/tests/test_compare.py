import io

import pytest
from Bio import Phylo

from clustering.cluster import Partition
from clustering.compare import compare, cut_tree

TOY = "((A:1,B:1):1,((C:1,D:1):2,E:1):1);"


def _groups(d):
    out: dict[int, set[str]] = {}
    for leaf, i in d.items():
        out.setdefault(i, set()).add(leaf)
    return {frozenset(s) for s in out.values()}


def _toy():
    return Phylo.read(io.StringIO(TOY), "newick")


def test_cut_two_and_three():
    assert _groups(cut_tree(_toy(), 2)) == {frozenset("AB"), frozenset("CDE")}


def test_cut_one_and_too_many():
    assert _groups(cut_tree(_toy(), 1)) == {frozenset("ABCDE")}
    with pytest.raises(ValueError):
        cut_tree(_toy(), 6)


def test_cut_tie_splits_larger_clade():
    # AB and CDE nodes both at depth 1 -> CDE (3 leaves) is split first
    assert _groups(cut_tree(_toy(), 3)) == {
        frozenset("AB"),
        frozenset("CD"),
        frozenset("E"),
    }


def test_real_tree_cut_3(dataset):
    g = _groups(cut_tree(dataset.tree, 3))
    assert frozenset({"Danio_rerio", "Oryzias_latipes"}) in g
    assert frozenset({"Gallus_gallus", "Xenopus_tropicalis"}) in g


def test_ari_uses_labels_not_order():
    p = Partition("kmeans", "K=2", (0, 1, 1, 0, 1), 0.9)
    c = compare("x", ("A", "C", "D", "B", "E"), p, _toy())
    assert c.ari == pytest.approx(1.0)
    assert set(c.monophyletic) == {("A", "B"), ("C", "D", "E")}


def test_non_monophyletic_cluster_named():
    p = Partition("kmeans", "K=2", (0, 1, 0, 1, 1), 0.3)  # {A,C} is not a clade
    c = compare("x", tuple("ABCDE"), p, _toy())
    assert ("A", "C") in c.non_monophyletic and c.ari < 1.0


def test_noise_counts_as_singletons():
    p = Partition("dbscan", "eps", (0, 0, -1, -1, -1), 0.5)  # n_clusters == 1
    c = compare("x", tuple("ABCDE"), p, _toy())
    assert c.non_monophyletic == () and c.monophyletic == (("A", "B"),)
