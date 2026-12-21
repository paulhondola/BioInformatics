"""Figure for Task 4: bipartite drug-gene network (drugs blue, genes red, size = degree)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx

BLUE, RED = "#1f77b4", "#d62728"


def draw_network(
    g: nx.Graph,
    out: Path,
    disease_genes: list[str],
    label_drugs: list[str],
    seed: int = 42,
) -> None:
    """Node size = number of neighbours (drugs: target count; genes: number of drugs hitting them).

    Disease genes get a black outline and a label; only ``label_drugs`` (top-ranked) are labelled.
    """
    drugs = [n for n, d in g.nodes(data=True) if d["bipartite"] == "drug"]
    genes = [n for n in g if n not in set(drugs)]
    pos = nx.spring_layout(g, k=0.5, iterations=300, seed=seed)
    fig, ax = plt.subplots(figsize=(13, 10))
    nx.draw_networkx_edges(g, pos, ax=ax, width=0.5, edge_color="#999999", alpha=0.6)
    for nodes, color in ((genes, RED), (drugs, BLUE)):
        nx.draw_networkx_nodes(
            g, pos, nodelist=nodes, ax=ax, node_color=color,
            node_size=[60 + 70 * g.degree(n) for n in nodes], alpha=0.85,
            edgecolors=["black" if n in disease_genes else "white" for n in nodes],
            linewidths=[2.2 if n in disease_genes else 0.5 for n in nodes],
        )  # fmt: skip
    for n in [*disease_genes, *label_drugs]:
        if n in g:
            x, y = pos[n]
            ax.annotate(
                n, (x, y), xytext=(0, 14), textcoords="offset points", ha="center", fontsize=10,
                fontweight="bold", bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.85},
            )  # fmt: skip
    ax.scatter([], [], c=BLUE, label="Medicamente (dimensiune = nr. gene țintă)")
    ax.scatter(
        [], [], c=RED, label="Gene (dimensiune = nr. medicamente care le țintesc)"
    )
    ax.scatter(
        [], [], c=RED, edgecolors="black", linewidths=2, label="Gene ale bolii (D03)"
    )
    ax.legend(loc="lower left", fontsize=10, frameon=True, labelspacing=1.2)
    ax.set_title(
        f"Rețea bipartită drug–gene: {len(drugs)} medicamente, {len(genes)} gene",
        fontsize=14,
    )
    ax.axis("off")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
