"""Figures: confusion matrices, tissues vs clusters on the PCA plane, low-variance check."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from machine_learning.models import Evaluation
from machine_learning.unsupervised import Clustering, Projection

SHORT: dict[str, str] = {
    "Brain_Cortex": "Brain cortex",
    "Colon_Sigmoid": "Colon sigm.",
    "Colon_Transverse": "Colon transv.",
    "Liver": "Liver",
    "Small_Intestine_Terminal_Ileum": "Small int.",
    "Stomach": "Stomach",
}
# Okabe-Ito colours for tissues; clusters use other hues and other markers.
TISSUE_COLORS: dict[str, str] = {
    "Brain_Cortex": "#CC79A7",
    "Colon_Sigmoid": "#0072B2",
    "Colon_Transverse": "#56B4E9",
    "Liver": "#D55E00",
    "Small_Intestine_Terminal_Ileum": "#009E73",
    "Stomach": "#E69F00",
}
CLUSTER_STYLE = (("#111111", "s"), ("#b8b800", "^"), ("#8c564b", "D"), ("#999999", "v"))


def _save(fig, out: Path) -> None:
    fig.savefig(out, dpi=200)
    plt.close(fig)


def draw_confusions(
    rf: Evaluation, lr: Evaluation, classes: Sequence[str], out: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True, layout="constrained")
    names = [SHORT[c] for c in classes]
    for ax, ev, title in zip(axes, (rf, lr), ("Random Forest", "Logistic Regression")):
        ax.imshow(ev.confusion, cmap="Blues", vmin=0, vmax=ev.confusion.sum(1).max())
        for (i, j), n in np.ndenumerate(ev.confusion):
            if n:
                dark = n > ev.confusion.sum(1).max() / 2
                ax.text(j, i, n, ha="center", va="center", color="w" if dark else "k")
        ax.set_xticks(range(len(names)), names, rotation=35, ha="right")
        ax.set_yticks(range(len(names)), names)
        ax.set_xlabel("Predicted tissue")
        ax.set_title(f"{title} (macro-F1 {ev.macro_f1:.3f})")
    axes[0].set_ylabel("True tissue")
    _save(fig, out)


def _tissues(ax, p: Projection, labels: np.ndarray, title: str) -> None:
    for t, color in TISSUE_COLORS.items():
        ax.scatter(*p.coords[labels == t].T, s=16, c=color, label=SHORT[t], alpha=0.8)
    _axes(ax, p, title)


def _axes(ax, p: Projection, title: str) -> None:
    ax.set_xlabel(f"PC1 ({100 * p.explained[0]:.1f}%)")
    ax.set_ylabel(f"PC2 ({100 * p.explained[1]:.1f}%)")
    ax.set_title(title)


def draw_scatter(
    p: Projection, labels: np.ndarray, clusterings: Sequence[Clustering], out: Path
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), layout="constrained")
    _tissues(axes[0, 0], p, labels, "True tissue")
    for ax, c in zip(axes.flat[1:], clusterings):
        for i, (color, marker) in enumerate(CLUSTER_STYLE[: c.k]):
            pts = p.coords[c.assign == i].T
            ax.scatter(*pts, s=16, c=color, marker=marker, label=f"C{i}", alpha=0.8)
        _axes(ax, p, f"KMeans K={c.k} (ARI vs tissue {c.ari:.3f})")
    for ax in axes.flat:
        ax.legend(fontsize=8, framealpha=0.7)
    _save(fig, out)


def draw_low_variance(
    before: Projection, after: Projection, labels: np.ndarray, out: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for ax, p, title in zip(
        axes, (before, after), ("All 75 genes", "65 genes, least variable dropped")
    ):
        _tissues(
            ax, p, labels, f"{title} (tissue Silhouette {p.tissue_silhouette:.3f})"
        )
    axes[0].legend(fontsize=8, framealpha=0.7)
    _save(fig, out)
