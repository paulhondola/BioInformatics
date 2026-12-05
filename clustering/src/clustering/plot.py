"""Figures: dendrogram, PCA grid and the Lab 04 tree annotated with cluster columns."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from Bio import Phylo
from matplotlib.patches import Patch, Rectangle
from scipy.cluster.hierarchy import dendrogram
from sklearn.decomposition import PCA

from clustering.cluster import Partition
from clustering.data import GROUP_COLORS, Dataset

NOISE = "#bbbbbb"
# Cluster ids: hues kept away from GROUP_COLORS (red/orange/purple/green/blue/slate).
CLUSTER_COLORS = ("#111111", "#ff69b4", "#00ced1", "#bcbd22", "#8c564b", "#f5deb3")


ABBR: dict[str, str] = {
    "Homo_sapiens": "Hsa",
    "Pan_troglodytes": "Ptr",
    "Macaca_mulatta": "Mml",
    "Mus_musculus": "Mmu",
    "Rattus_norvegicus": "Rno",
    "Canis_lupus_familiaris": "Cfa",
    "Bos_taurus": "Bta",
    "Sus_scrofa": "Ssc",
    "Gallus_gallus": "Gga",
    "Xenopus_tropicalis": "Xtr",
    "Danio_rerio": "Dre",
    "Oryzias_latipes": "Ola",
}
# Label offsets in points for the dense mammal cluster; default is (3, 3).
NUDGE: dict[str, tuple[int, int]] = {
    "Mml": (-24, 6),
    "Ptr": (-24, -4),
    "Bta": (9, 6),
    "Hsa": (9, -3),
    "Cfa": (9, -12),
}


def _cluster_color(c: int) -> str:
    return NOISE if c < 0 else CLUSTER_COLORS[c % len(CLUSTER_COLORS)]


def _group_legend(ax, fontsize: float = 10, **kw) -> None:
    ax.legend(
        handles=[Patch(color=c, label=g) for g, c in GROUP_COLORS.items()],
        frameon=False,
        fontsize=fontsize,
        **kw,
    )


def _save(fig, out: Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def draw_dendrogram(ds: Dataset, linkage: np.ndarray, out: Path) -> Path:
    """Average-linkage dendrogram with group-coloured labels and dashed K=2 / K=3 cuts."""
    names = [label.replace("_", " ") for label in ds.labels]
    group_of = {n: g for n, g in zip(names, ds.groups)}
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    dendrogram(
        linkage, labels=names, ax=ax, color_threshold=0, above_threshold_color="black"
    )
    for t in ax.get_xticklabels():
        t.set_color(GROUP_COLORS[group_of[t.get_text()]])
        t.set_rotation(45)
        t.set_ha("right")
        t.set_fontsize(10)
    for k in (2, 3):
        h = (linkage[-k + 1, 2] + linkage[-k, 2]) / 2
        ax.axhline(h, ls="--", lw=1, color="#555555")
        ax.text(
            0.45,
            h,
            f"K={k}",
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="bottom",
            fontsize=10,
        )
    ax.set_title("Hierarchical clustering of 3-mer profiles (average linkage)")
    ax.set_ylabel("Euclidean distance")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_ylim(0, linkage[-1, 2] * 1.3)  # headroom so the legend clears the top merge
    _group_legend(ax, loc="upper right", ncol=3)
    fig.tight_layout()
    return _save(fig, out)


def draw_pca(
    ds: Dataset, X: np.ndarray, panels: list[tuple[str, Partition | None]], out: Path
) -> Path:
    """2x3 PCA grid: five partition panels plus one coloured by taxonomic group."""
    pca = PCA(2)
    P = pca.fit_transform(X)
    var = pca.explained_variance_ratio_
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 6.2))
    shorts = [ABBR[label] for label in ds.labels]
    group_colors = [GROUP_COLORS[g] for g in ds.groups]
    for ax, (title, part) in zip(axes.flat, [*panels, ("Taxonomic group", None)]):
        if title == "Taxonomic group":
            ax.scatter(P[:, 0], P[:, 1], c=group_colors, s=45)
        elif part is None:
            ax.text(
                0.5,
                0.5,
                "no DBSCAN setting\nwith ≥2 clusters",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=9,
            )
            title += " (none)"
        else:
            noise = np.array(part.assign) < 0
            cols = [_cluster_color(c) for c in part.assign]
            ax.scatter(
                P[~noise, 0],
                P[~noise, 1],
                c=[c for c, n in zip(cols, noise) if not n],
                s=45,
            )
            ax.scatter(P[noise, 0], P[noise, 1], c=NOISE, marker="x", s=45)
            sil = "n/a" if part.silhouette is None else f"{part.silhouette:.2f}"
            param = part.param.replace("min_samples", "ms")
            title = f"{title}\n{param}, Silhouette {sil}"
        if part is not None or title == "Taxonomic group":
            for (x, y), s in zip(P, shorts):
                ax.annotate(
                    s,
                    (x, y),
                    xytext=NUDGE.get(s, (3, 3)),
                    textcoords="offset points",
                    fontsize=8.5,
                )
        ax.set_title(title, fontsize=9)
        ax.margins(0.12)
        ax.set_xlabel(f"PC1 ({var[0]:.0%})", fontsize=9)
        ax.set_ylabel(f"PC2 ({var[1]:.0%})", fontsize=9)
        ax.tick_params(labelsize=8)
    fig.legend(
        handles=[Patch(color=c, label=g) for g, c in GROUP_COLORS.items()],
        loc="lower center",
        ncol=len(GROUP_COLORS),
        frameon=False,
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return _save(fig, out)


def draw_annotated_tree(
    ds: Dataset, columns: list[tuple[str, Partition]], out: Path
) -> Path:
    """Lab 04 tree with one column of coloured squares per partition right of the leaf labels."""
    color_of = {n: GROUP_COLORS[g] for n, g in zip(ds.labels, ds.groups)}
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    Phylo.draw(
        ds.tree,
        axes=ax,
        do_show=False,
        label_func=lambda c: c.name.replace("_", " ") if c.is_terminal() else None,
        label_colors=lambda name: color_of.get(name.replace(" ", "_"), "black"),
    )
    # Read leaf y and label extent from what Phylo actually drew.
    fig.canvas.draw()
    inv = ax.transData.inverted()
    y_of: dict[str, float] = {}
    right = 0.0
    for t in ax.texts:
        name = t.get_text().strip().replace(" ", "_")
        if name in color_of:
            y_of[name] = t.get_position()[1]
            right = max(right, inv.transform((t.get_window_extent().x1, 0))[0])
    x0 = ax.get_xlim()[0]
    step = (right - x0) * 0.095
    w = step * 0.8
    x = right + step * 1.8
    for header, part in columns:
        by_label = dict(zip(ds.labels, part.assign))
        for name, y in y_of.items():
            ax.add_patch(
                Rectangle(
                    (x, y - 0.35),
                    w,
                    0.7,
                    color=_cluster_color(by_label[name]),
                    clip_on=False,
                )
            )
        ax.text(
            x + w / 2,
            min(y_of.values()) - 0.9,
            header,
            ha="center",
            va="top",
            fontsize=10,
            clip_on=False,
        )
        x += step
    ax.set_xlim(x0, x)
    ax.set_title("Lab 04 NJ tree annotated with cluster assignments")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    _group_legend(ax, fontsize=9, loc="upper left")
    note = "H* / KM* / DB*: best hierarchical / K-means / DBSCAN; H3 / KM3: K=3.\nSquare colours = cluster ids per column (not taxa); grey = noise."
    fig.text(0.5, 0.01, note, ha="center", fontsize=10.5)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return _save(fig, out)
