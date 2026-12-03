from clustering.cluster import (
    best,
    by_k,
    dbscan_sweep,
    hierarchical_linkage,
    hierarchical_sweep,
    kmeans_sweep,
)
from clustering.features import kmer_frequencies
from clustering.plot import ABBR, draw_annotated_tree, draw_dendrogram, draw_pca


def test_all_three_pngs(tmp_path, dataset):
    X = kmer_frequencies(dataset.seqs)
    hier, km, db = hierarchical_sweep(X), kmeans_sweep(X), dbscan_sweep(X)
    panels = [
        ("Hierarchical best", best(hier)),
        ("K-means best", best(km)),
        ("DBSCAN best", best(db)),
        ("Hierarchical K=3", by_k(hier, 3)),
        ("K-means K=3", by_k(km, 3)),
    ]
    cols = [(h, p) for h, (_, p) in zip(["H*", "KM*", "DB*", "H3", "KM3"], panels)]
    paths = [
        draw_dendrogram(dataset, hierarchical_linkage(X), tmp_path / "a" / "d.png"),
        draw_pca(dataset, X, panels, tmp_path / "p.png"),
        draw_annotated_tree(dataset, cols, tmp_path / "t.png"),
    ]
    for p in paths:
        assert p.exists() and p.stat().st_size > 20_000
    panels[2] = ("DBSCAN best", None)
    draw_pca(dataset, X, panels, tmp_path / "p2.png")


def test_short_labels_unique(dataset):
    shorts = [ABBR[label] for label in dataset.labels]
    assert len(set(shorts)) == len(shorts) == 12
