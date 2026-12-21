import os
import subprocess
import sys

import pytest

from drug_repurposing.network import (
    add_ppi,
    build_bipartite,
    jaccard,
    similarity_edges,
    summarize_drugs,
)

TOY = {"A": {"g1", "g2", "g3"}, "B": {"g2", "g4"}, "C": {"g9"}}


def test_bipartite_attributes_and_edges():
    g = build_bipartite(TOY)
    assert g.nodes["A"]["bipartite"] == "drug" and g.nodes["g2"]["bipartite"] == "gene"
    assert g.number_of_edges() == 6 and g.has_edge("B", "g4")


def test_summary_sorted_by_targets():
    assert summarize_drugs(TOY) == [("A", 3), ("B", 2), ("C", 1)]


def test_jaccard_values():
    assert jaccard(TOY["A"], TOY["B"]) == 1 / 4
    assert jaccard(set(), set()) == 0.0


def test_similarity_edges_skip_zero_overlap():
    assert similarity_edges(TOY) == [("A", "B", 0.25)]


def test_real_similarity_symmetric_unique(drug2genes):
    edges = similarity_edges(drug2genes)
    assert len({(a, b) for a, b, _ in edges}) == len(edges) and all(
        a < b for a, b, _ in edges
    )
    assert all(0 < w <= 1 for *_, w in edges)


def test_add_ppi_leaves_input_untouched():
    b = build_bipartite(TOY)
    h = add_ppi(b, [("g1", "g4"), ("g4", "gX")])
    assert h.has_edge("g1", "g4") and h.nodes["gX"]["bipartite"] == "gene"
    assert not b.has_edge("g1", "g4")


def test_node_order_independent_of_hash_seed():
    # node order seeds spring_layout, so it decides what the figure looks like
    code = (
        "from drug_repurposing.data import DATA, load_drug_gene\n"
        "from drug_repurposing.network import build_bipartite\n"
        "d = load_drug_gene(DATA / 'drug_gene_paulhondola.csv')\n"
        "print(list(build_bipartite(d)))\n"
    )
    outputs = {
        subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in ("1", "2")
    }
    assert len(outputs) == 1


def test_add_ppi_rejects_protein_named_like_a_drug():
    with pytest.raises(ValueError, match="drug"):
        add_ppi(build_bipartite(TOY), [("g1", "A")])
