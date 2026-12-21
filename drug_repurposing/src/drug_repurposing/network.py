"""Bipartite drug-gene graph, drug summary, Jaccard similarity layer, drug-gene + PPI graph."""

from __future__ import annotations

import itertools

import networkx as nx


def build_bipartite(drug2genes: dict[str, set[str]]) -> nx.Graph:
    """Drug nodes (``bipartite="drug"``) and gene nodes (``bipartite="gene"``), one edge per target."""
    g = nx.Graph()
    for drug, genes in drug2genes.items():
        g.add_node(drug, bipartite="drug")
        # sorted: set order changes per process and would move the figure's layout
        for gene in sorted(genes):
            g.add_node(gene, bipartite="gene")
            g.add_edge(drug, gene)
    return g


def summarize_drugs(drug2genes: dict[str, set[str]]) -> list[tuple[str, int]]:
    """(drug, num_targets), most targets first, then drug id."""
    return sorted(
        ((d, len(s)) for d, s in drug2genes.items()), key=lambda x: (-x[1], x[0])
    )


def jaccard(a: set[str], b: set[str]) -> float:
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def similarity_edges(drug2genes: dict[str, set[str]]) -> list[tuple[str, str, float]]:
    """Jaccard weight for every drug pair with a non-empty intersection, strongest first."""
    edges = [
        (a, b, jaccard(drug2genes[a], drug2genes[b]))
        for a, b in itertools.combinations(sorted(drug2genes), 2)
    ]
    return sorted((e for e in edges if e[2] > 0), key=lambda e: (-e[2], e[0], e[1]))


def similarity_graph(drugs: list[str], edges: list[tuple[str, str, float]]) -> nx.Graph:
    g = nx.Graph()
    g.add_nodes_from(drugs)
    g.add_weighted_edges_from(edges)
    return g


def add_ppi(bipartite: nx.Graph, ppi: list[tuple[str, str]]) -> nx.Graph:
    """Copy of the drug-gene graph plus gene-gene PPI edges (new proteins become gene nodes)."""
    g = bipartite.copy()
    for a, b in ppi:
        for n in (a, b):
            if n not in g:
                g.add_node(n, bipartite="gene")
            elif g.nodes[n]["bipartite"] == "drug":
                raise ValueError(f"PPI protein {n!r} has the same id as a drug")
        g.add_edge(a, b)
    return g
