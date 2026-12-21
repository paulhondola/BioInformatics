"""Network figure: one disc per module, genes coloured by module, hubs outlined, top hubs labelled."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from gene_coexpression_networks.network import (
    ISOLATED,
    MAIN_SIZE,
    THRESHOLD,
    members,
    ordered_subgraph,
)

# One colour per main module, distinct in hue and lightness.
MODULE_COLORS = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#17becf",
    "#bcbd22",
    "#1a1a6e",
    "#7fd6a4",
)
SMALL = "#c4c4c4"
ROW_WIDTH = 74  # layout units before a new row of modules starts


def module_layout(
    graph: nx.Graph, groups: dict[int, list[str]]
) -> tuple[dict[str, np.ndarray], dict[int, tuple[float, float, float]]]:
    """Kamada-Kawai layout inside each module, modules placed in rows by size; also return (x, y, radius) per module."""
    pos, discs = {}, {}
    x = y = row_height = 0.0
    for module, genes in groups.items():
        r = np.sqrt(len(genes))
        gap = 5.0 if len(genes) >= MAIN_SIZE else 1.5
        if x > 0 and x + 2 * r > ROW_WIDTH:
            x, y, row_height = 0.0, y - row_height, 0.0
        row_height = max(row_height, 2 * r + gap + 1)
        center = np.array([x + r, y - r])
        # unweighted path lengths spread dense modules evenly instead of collapsing them
        inner = nx.kamada_kawai_layout(ordered_subgraph(graph, genes), weight=None)
        pos |= {g: center + r * p for g, p in inner.items()}
        discs[module] = (*center, r)
        x += 2 * r + gap
    return pos, discs


def draw_network(
    graph: nx.Graph, modules: dict[str, int], hubs: pd.DataFrame, out: Path
) -> Path:
    """Draw the connected genes grouped by module and save the PNG."""
    main = members(modules, MAIN_SIZE)
    connected = ordered_subgraph(graph, (g for g in graph if modules[g] != ISOLATED))
    color = {
        g: MODULE_COLORS[m % len(MODULE_COLORS)]
        for m, genes in main.items()
        for g in genes
    }
    pos, discs = module_layout(connected, members(modules))
    fig, ax = plt.subplots(figsize=(11, 7.6))
    nx.draw_networkx_edges(
        connected, pos, ax=ax, alpha=0.13, width=0.6, edge_color="#555555"
    )
    hub_genes = set(hubs["Gene"])
    for group, size, edge in (
        ([g for g in connected if g not in hub_genes], 38, "white"),
        ([g for g in connected if g in hub_genes], 105, "black"),
    ):
        nx.draw_networkx_nodes(
            connected,
            pos,
            nodelist=group,
            ax=ax,
            node_size=size,
            node_color=[color.get(g, SMALL) for g in group],
            edgecolors=edge,
            linewidths=0.5 if edge == "white" else 1.1,
        )
    # the first two hubs of each module are named above and below its disc
    for rank, side in ((1, 1), (2, -1)):
        for row in hubs[hubs["Rank"] == rank].itertuples():
            cx, cy, r = discs[row.Module]
            ax.annotate(
                row.Gene,
                pos[row.Gene],
                xytext=(cx, cy + side * (r + 1.5)),
                ha="center",
                va="center",
                fontsize=9.5,
                fontweight="bold",
                arrowprops={"arrowstyle": "-", "color": "black", "lw": 0.9},
            )

    def dot(face: str, label: str, size: float = 7, edge: str = "white") -> Line2D:
        return Line2D(
            [], [], ls="", marker="o", ms=size, mfc=face, mec=edge, label=label
        )

    top = hubs[hubs["Rank"] == 1].set_index("Module")["Gene"]
    handles = [
        dot(color[genes[0]], f"M{m}: {len(genes)} genes ({top[m]})")
        for m, genes in main.items()
    ]
    n_small = sum(1 for g in connected if g not in color)
    handles += [
        dot(SMALL, f"modules under {MAIN_SIZE} genes: {n_small} genes"),
        dot("white", "hub (top 5 in its module)", 10, "black"),
    ]
    ax.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
        frameon=False,
        fontsize=9.5,
        title="Louvain module (top hub)",
    )
    ax.set_title(
        f"TCGA AML co-expression network: Spearman ρ ≥ {THRESHOLD}, {len(connected)} genes, "
        f"{connected.number_of_edges()} edges ({len(graph) - len(connected)} isolated genes not drawn)",
        fontsize=11,
    )
    ax.set_aspect("equal")
    ax.axis("off")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out
