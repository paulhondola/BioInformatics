"""Disease proximity (mean shortest path) and Random Walk with Restart on the drug-gene + PPI graph."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
from scipy.stats import spearmanr

Status = str  # "ok" or "unreachable_penalty"


@dataclass(frozen=True)
class Proximity:
    drug: str
    mean_distance: float
    n_targets: int
    n_unreachable: int
    status: Status
    rank: int


def _drugs(g: nx.Graph) -> list[str]:
    return sorted(n for n, d in g.nodes(data=True) if d.get("bipartite") == "drug")


def proximity_ranking(g: nx.Graph, disease_genes: list[str]) -> list[Proximity]:
    """Mean shortest-path length drug -> each disease gene, ascending.

    A disease gene with no path to the drug counts as ``1 + max finite distance`` over all drugs.
    Ties share the same (competition) rank; rows are ordered by distance, then drug id.
    """
    missing = [x for x in disease_genes if x not in g]
    if missing:
        raise ValueError(f"disease genes not in the graph: {missing}")
    drugs = _drugs(g)
    dist = {x: nx.single_source_shortest_path_length(g, x) for x in disease_genes}
    finite = [dist[x][d] for x in disease_genes for d in drugs if d in dist[x]]
    if not finite:
        raise ValueError(f"no drug reaches any disease gene: {disease_genes}")
    penalty = max(finite) + 1
    raw = []
    for d in drugs:
        ds = [dist[x].get(d, penalty) for x in disease_genes]
        miss = sum(d not in dist[x] for x in disease_genes)
        raw.append((d, float(np.mean(ds)), g.degree(d), miss))
    raw.sort(key=lambda r: (r[1], r[0]))
    out, prev, prev_rank = [], None, 0
    for i, (d, m, deg, miss) in enumerate(raw, 1):
        prev_rank = prev_rank if m == prev else i
        prev = m
        out.append(
            Proximity(
                d, m, deg, miss, "unreachable_penalty" if miss else "ok", prev_rank
            )
        )
    return out


def rwr_scores(
    g: nx.Graph, restart_nodes: list[str], restart: float = 0.15, tol: float = 1e-12
) -> dict[str, float]:
    """Stationary visiting probability of a random walk that jumps back to ``restart_nodes`` w.p. ``restart``."""
    nodes = list(g.nodes)
    idx = {n: i for i, n in enumerate(nodes)}
    a = nx.to_numpy_array(g, nodelist=nodes)
    deg = a.sum(axis=1)
    if (deg == 0).any():
        raise ValueError("RWR needs a graph without isolated nodes")
    w = a / deg[:, None]  # row-stochastic; p_{t+1} = (1-r) W^T p_t + r p0
    p0 = np.zeros(len(nodes))
    restart_nodes = list(dict.fromkeys(restart_nodes))
    if not restart_nodes or any(n not in idx for n in restart_nodes):
        raise ValueError(f"restart nodes empty or not in the graph: {restart_nodes}")
    for n in restart_nodes:
        p0[idx[n]] = 1.0 / len(restart_nodes)
    p = p0.copy()
    for _ in range(10_000):
        nxt = (1 - restart) * w.T @ p + restart * p0
        if np.abs(nxt - p).sum() < tol:
            p = nxt
            break
        p = nxt
    else:
        raise RuntimeError("RWR did not converge in 10000 iterations")
    return {n: float(p[idx[n]]) for n in nodes}


def rwr_ranking(
    g: nx.Graph, disease_genes: list[str], restart: float = 0.15
) -> list[tuple[str, float, int]]:
    """(drug, score, rank), highest score first; equal scores (to 1e-12) share a rank."""
    s = rwr_scores(g, disease_genes, restart)
    rows = sorted(((d, s[d]) for d in _drugs(g)), key=lambda r: (-r[1], r[0]))
    out, prev, prev_rank = [], None, 0
    for i, (d, v) in enumerate(rows, 1):
        same = prev is not None and abs(v - prev) < 1e-12
        prev_rank = prev_rank if same else i
        prev = v
        out.append((d, v, prev_rank))
    return out


def compare_rankings(
    prox: list[Proximity], rwr: list[tuple[str, float, int]], k: int = 5
) -> dict[str, float]:
    """Spearman correlation of proximity distance vs. RWR score (negated, so +1 = same order) and top-k overlap.

    Top-k is by rank, so drugs tied at the cut are all included.
    """
    p = {r.drug: r.mean_distance for r in prox}
    w = {d: s for d, s, _ in rwr}
    drugs = sorted(p)
    rho = float(spearmanr([-p[d] for d in drugs], [w[d] for d in drugs]).statistic)
    top_p = {r.drug for r in prox if r.rank <= k}
    top_w = {d for d, _, rank in rwr if rank <= k}
    return {"spearman": rho, "top_k_overlap": len(top_p & top_w)}
