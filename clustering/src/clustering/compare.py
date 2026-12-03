"""Compare a clustering with the rooted NJ tree: ARI vs a tree cut, and monophyly."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from Bio.Phylo.BaseTree import Tree
from sklearn.metrics import adjusted_rand_score

from clustering.cluster import Partition


@dataclass(frozen=True)
class Comparison:
    name: str
    n_clusters: int
    ari: float
    monophyletic: tuple[tuple[str, ...], ...]
    non_monophyletic: tuple[tuple[str, ...], ...]


def cut_tree(tree: Tree, n: int) -> dict[str, int]:
    """Split the root's clades into n groups: shallowest first, ties -> larger clade."""
    if n > tree.count_terminals():
        raise ValueError(f"cannot cut {tree.count_terminals()} leaves into {n} clades")
    clades = [tree.root] if n <= 1 else list(tree.root.clades)
    while len(clades) < n:
        pick = min(
            (c for c in clades if not c.is_terminal()),
            key=lambda c: (tree.distance(tree.root, c), -c.count_terminals()),
        )
        clades.remove(pick)
        clades.extend(pick.clades)
    return {t.name: i for i, c in enumerate(clades) for t in c.get_terminals()}


def compare(
    name: str, labels: Sequence[str], part: Partition, tree: Tree
) -> Comparison:
    cut = cut_tree(tree, part.n_clusters)
    # noise points become distinct singleton ids
    ids = [a if a >= 0 else -1 - i for i, a in enumerate(part.assign)]
    ari = float(adjusted_rand_score([cut[lab] for lab in labels], ids))

    by_id: dict[int, list[str]] = {}
    for lab, a in zip(labels, part.assign):
        if a >= 0:
            by_id.setdefault(a, []).append(lab)
    mono, non = [], []
    for members in by_id.values():
        if len(members) < 2:
            continue
        clade = tree.is_monophyletic(
            [t for t in tree.get_terminals() if t.name in members]
        )
        (mono if clade else non).append(tuple(sorted(members)))
    pos = {lab: i for i, lab in enumerate(labels)}

    def order(ts):
        return tuple(sorted(ts, key=lambda m: pos[m[0]]))

    return Comparison(name, part.n_clusters, ari, order(mono), order(non))
