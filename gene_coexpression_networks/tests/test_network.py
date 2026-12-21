import numpy as np
import pandas as pd
import pytest

from gene_coexpression_networks import network as nw


def corr_of(edges, genes="ABCDEFGHIJKL"):
    c = pd.DataFrame(np.eye(len(genes)), index=list(genes), columns=list(genes))
    for a, b, r in edges:
        c.loc[a, b] = c.loc[b, a] = r
    return c


def clique(genes, r=0.8):
    return [(a, b, r) for i, a in enumerate(genes) for b in genes[i + 1 :]]


def test_preprocess_filters_expression_then_variance(monkeypatch):
    monkeypatch.setattr(nw, "TOP_GENES", 2)
    expr = pd.DataFrame(
        [[0, 0, 0, 0, 9], [0, 0, 0, 0, 10], [100] * 5, [1, 1000, 1, 1000, 1]],
        index=["low", "edge", "flat", "variable"],
        columns=list("12345"),
    )
    log, expressed = nw.preprocess(expr)
    assert expressed == ["edge", "flat", "variable"]  # 10 in exactly 20% passes
    assert list(log.index) == ["variable", "edge"]
    assert log.loc["edge", "5"] == pytest.approx(np.log2(11))


def test_graph_threshold_sign_and_self_loops():
    corr = corr_of([("A", "B", 0.6), ("A", "C", 0.59), ("A", "D", -0.9)])
    graph = nw.build_graph(corr)
    assert set(graph.edges) == {("A", "B")} and graph["A"]["B"]["weight"] == 0.6
    assert len(graph) == 12  # isolated genes are kept
    unsigned = nw.build_graph(corr, use_abs=True)
    assert set(unsigned.edges) == {("A", "B"), ("A", "D")}
    assert unsigned["A"]["D"]["weight"] == 0.9


def test_modules_numbered_by_size_and_isolated():
    modules = nw.detect_modules(
        nw.build_graph(corr_of(clique("ABC") + clique("DEFGH")))
    )
    assert {modules[g] for g in "DEFGH"} == {0} and {modules[g] for g in "ABC"} == {1}
    assert modules["L"] == nw.ISOLATED
    assert nw.members(modules, 5) == {0: list("DEFGH")}


def test_hubs_use_strength_inside_the_module():
    edges = clique("DEFGH", 0.7) + [("H", "D", 0.95)] + [("A", "B", 0.9)]
    graph = nw.build_graph(corr_of([*edges, ("E", "A", 0.6)]))
    modules = {**dict.fromkeys("DEFGH", 0), "A": 1, "B": 1}
    hubs = nw.hub_table(graph, modules)
    # D and H share the 0.95 edge; E has the most links but one leaves the module
    assert hubs["Gene"].tolist() == ["D", "H", "E", "F", "G"]
    row = hubs.set_index("Gene").loc["E"]
    assert row["IntramodularStrength"] == pytest.approx(2.8)
    assert row["Strength"] == pytest.approx(3.4) and row["Degree"] == 5


def test_association_finds_the_planted_module():
    rng = np.random.default_rng(0)
    mutated = pd.Series([True] * 12 + [False] * 28, index=[f"P{i}" for i in range(40)])
    signal, other = 3 * mutated.to_numpy() + rng.normal(size=40), rng.normal(size=40)
    rows = [s + rng.normal(scale=0.2, size=40) for s in [signal] * 5 + [other] * 5]
    log = pd.DataFrame(rows, index=list("ABCDEFGHIJ"), columns=mutated.index)
    modules = {g: int(g > "E") for g in log.index}
    hubs = pd.DataFrame({"Gene": ["A", "F"], "Module": [0, 1], "Rank": [1, 1]})
    # shuffled patient order must not matter
    table = nw.association(log, modules, mutated.sample(frac=1, random_state=1), hubs)
    planted, noise = table.iloc[0], table.iloc[1]
    assert planted["MedianDifference"] > 0 and planted["AdjustedP"] < 0.001
    assert planted["PC1Variance"] > 0.9
    assert noise["AdjustedP"] > 0.05
    assert planted["AdjustedP"] == pytest.approx(2 * planted["P"])


def test_network_without_edges():
    corr = corr_of([])
    graph = nw.build_graph(corr)
    modules = nw.detect_modules(graph)
    hubs = nw.hub_table(graph, modules)
    log = pd.DataFrame(np.eye(12), index=corr.index)
    assert set(modules.values()) == {nw.ISOLATED} and hubs.empty
    assert nw.association(log, modules, pd.Series(False, log.columns), hubs).empty
    assert nw.threshold_table(corr)["LargestModule"].eq(0).all()


def test_difference_within_drops_the_excluded_patients():
    ids = [f"P{i}" for i in range(9)]
    log = pd.DataFrame([range(9), range(1, 10)], index=["A", "B"], columns=ids)
    mutated = pd.Series([i >= 5 for i in range(9)], index=ids)
    keep = pd.Series([i != 8 for i in range(9)], index=ids)
    n_mutated, n_wild, p = nw.difference_within(log, ["A", "B"], mutated, keep)
    assert (n_mutated, n_wild) == (3, 5) and p == pytest.approx(2 / 56)
