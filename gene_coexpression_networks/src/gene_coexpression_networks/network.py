"""Preprocessing, co-expression graph, Louvain modules, hubs and the TP53 mutation comparison."""

from __future__ import annotations

from collections.abc import Iterable

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, mannwhitneyu

MIN_VALUE, MIN_FRACTION = 10, 0.2  # "expressed": value >= 10 in >= 20% of patients
TOP_GENES = 500
THRESHOLD = 0.6
THRESHOLDS = (0.5, 0.6, 0.7, 0.8)
SEED = 42
MAIN_SIZE = 5  # modules this large are interpreted, drawn in colour and tested
HUBS = 5
ISOLATED = -1


def preprocess(expr: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Return log2(x+1) of the most variable expressed genes, plus the names of all expressed genes."""
    log = np.log2(expr + 1)
    log = log[(expr >= MIN_VALUE).mean(axis=1) >= MIN_FRACTION]
    order = log.var(axis=1).sort_values(ascending=False, kind="stable").index
    return log.loc[order[:TOP_GENES]], list(log.index)


def correlate(log: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation between genes (rows)."""
    return log.T.corr(method="spearman")


def build_graph(
    corr: pd.DataFrame, threshold: float = THRESHOLD, use_abs: bool = False
) -> nx.Graph:
    """Weighted graph with an edge where r >= threshold (|r| if ``use_abs``); isolated genes are kept."""
    strength = corr.abs() if use_abs else corr
    adjacency = strength.where(strength >= threshold, 0.0).to_numpy(copy=True)
    np.fill_diagonal(adjacency, 0.0)
    return nx.from_pandas_adjacency(
        pd.DataFrame(adjacency, index=corr.index, columns=corr.columns)
    )


def ordered_subgraph(graph: nx.Graph, nodes: Iterable[str]) -> nx.Graph:
    """Induced subgraph in the graph's own node order; networkx views may follow the per-process hash order."""
    keep = set(nodes)
    sub = nx.Graph()
    sub.add_nodes_from(n for n in graph if n in keep)
    sub.add_edges_from(
        (a, b, d) for a, b, d in graph.edges(data=True) if a in keep and b in keep
    )
    return sub


def detect_modules(graph: nx.Graph, seed: int = SEED) -> dict[str, int]:
    """Weighted Louvain on connected genes: 0 is the largest module, isolated genes get -1."""
    modules = dict.fromkeys(graph, ISOLATED)
    connected = ordered_subgraph(graph, (g for g, d in graph.degree() if d > 0))
    if connected.number_of_nodes():
        found = nx.community.louvain_communities(connected, seed=seed)
        for i, genes in enumerate(sorted(found, key=lambda c: (-len(c), min(c)))):
            modules.update(dict.fromkeys(genes, i))
    return modules


def members(modules: dict[str, int], min_size: int = 1) -> dict[int, list[str]]:
    """Module id -> sorted genes, without isolated genes, for modules of at least ``min_size``."""
    groups: dict[int, list[str]] = {}
    for gene, module in sorted(modules.items()):
        if module != ISOLATED:
            groups.setdefault(module, []).append(gene)
    return {m: g for m, g in sorted(groups.items()) if len(g) >= min_size}


def threshold_table(corr: pd.DataFrame) -> pd.DataFrame:
    """Network size and modularity for positive and absolute correlation at every threshold."""
    rows = []
    for use_abs in (False, True):
        for threshold in THRESHOLDS:
            graph = build_graph(corr, threshold, use_abs)
            modules = detect_modules(graph)
            groups = members(modules)
            connected = graph.subgraph(g for genes in groups.values() for g in genes)
            rows.append(
                {
                    "Network": "absolute" if use_abs else "positive",
                    "Threshold": threshold,
                    "Edges": graph.number_of_edges(),
                    "Density": nx.density(graph),
                    "Isolated": len(graph) - len(connected),
                    "Modules": len(groups),
                    "MainModules": len(members(modules, MAIN_SIZE)),
                    "LargestModule": max(map(len, groups.values()), default=0),
                    "Modularity": nx.community.modularity(connected, groups.values())
                    if groups
                    else np.nan,
                }
            )
    return pd.DataFrame(rows)


def hub_table(graph: nx.Graph, modules: dict[str, int]) -> pd.DataFrame:
    """The ``HUBS`` genes with the highest intramodular strength in every main module."""
    rows = []
    for module, genes in members(modules, MAIN_SIZE).items():
        inside = graph.subgraph(genes)
        ranked = sorted(
            genes,
            # rounded so that float noise in the sums cannot decide a tie
            key=lambda g: (
                -round(inside.degree(g, weight="weight"), 9),
                -graph.degree(g),
                g,
            ),
        )
        rows += [
            [
                gene,
                module,
                rank,
                inside.degree(gene, weight="weight"),
                graph.degree(gene, weight="weight"),
                graph.degree(gene),
            ]
            for rank, gene in enumerate(ranked[:HUBS], start=1)
        ]
    columns = ["Gene", "Module", "Rank", "IntramodularStrength", "Strength", "Degree"]
    return pd.DataFrame(rows, columns=columns)


def eigengene(log: pd.DataFrame, genes: list[str]) -> tuple[np.ndarray, float]:
    """First principal component of the z-scored genes (unit variance, oriented to their mean) and its share."""
    block = log.loc[genes]
    z = block.sub(block.mean(axis=1), axis=0).div(block.std(axis=1), axis=0).to_numpy()
    _, singular, vt = np.linalg.svd(z, full_matrices=False)
    score = vt[0] if vt[0] @ z.mean(axis=0) >= 0 else -vt[0]
    # rounded so that patients with equal expression stay tied on every platform
    return (score / score.std(ddof=1)).round(9), float(
        singular[0] ** 2 / (singular**2).sum()
    )


def association(
    log: pd.DataFrame,
    modules: dict[str, int],
    mutated: pd.Series,
    hubs: pd.DataFrame,
) -> pd.DataFrame:
    """Compare every main module's eigengene between TP53-mutated and wild-type patients (BH-corrected)."""
    is_mutated = mutated.loc[log.columns].to_numpy()
    top = hubs[hubs["Rank"] == 1].set_index("Module")["Gene"]
    rows = []
    for module, genes in members(modules, MAIN_SIZE).items():
        score, explained = eigengene(log, genes)
        a, b = score[is_mutated], score[~is_mutated]
        rows.append(
            [
                module,
                len(genes),
                top[module],
                explained,
                np.median(a) - np.median(b),
                mannwhitneyu(a, b, alternative="two-sided").pvalue,
            ]
        )
    columns = ["Module", "Genes", "TopHub", "PC1Variance", "MedianDifference", "P"]
    table = pd.DataFrame(rows, columns=columns)
    table["AdjustedP"] = false_discovery_control(table["P"]) if rows else []
    return table


def difference_within(
    log: pd.DataFrame, genes: list[str], mutated: pd.Series, keep: pd.Series
) -> tuple[int, int, float]:
    """Repeat the module comparison on the kept patients only: (mutated, wild-type, Mann-Whitney p)."""
    score = pd.Series(eigengene(log, genes)[0], index=log.columns)
    a, b = score[mutated & keep], score[~mutated & keep]
    return len(a), len(b), float(mannwhitneyu(a, b, alternative="two-sided").pvalue)


def louvain_stability(
    graph: nx.Graph, module_genes: list[str], seeds: Iterable[int] = range(10)
) -> list[float]:
    """Best Jaccard overlap of ``module_genes`` with a module found under each other seed."""
    target = set(module_genes)
    return [
        max(
            (
                len(target & set(g)) / len(target | set(g))
                for g in members(detect_modules(graph, seed)).values()
            ),
            default=0.0,
        )
        for seed in seeds
    ]
