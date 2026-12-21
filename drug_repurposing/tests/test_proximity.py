import pytest

from drug_repurposing.network import add_ppi, build_bipartite
from drug_repurposing.proximity import (
    compare_rankings,
    proximity_ranking,
    rwr_ranking,
    rwr_scores,
)

# D1 -g1 ; D2 -g2 ; g1-g3 ; g2-g3-g4 ; D3 -g5 (g5 isolated from disease genes)
TOY = {"D1": {"g1"}, "D2": {"g2"}, "D3": {"g5"}}
PPI = [("g1", "g3"), ("g2", "g3"), ("g3", "g4")]


@pytest.fixture
def toy():
    return add_ppi(build_bipartite(TOY), PPI)


def test_mean_distance_over_disease_genes(toy):
    r = {p.drug: p for p in proximity_ranking(toy, ["g1", "g4"])}
    assert r["D1"].mean_distance == (1 + 3) / 2 and r["D2"].mean_distance == (3 + 3) / 2
    assert r["D1"].rank == 1 and r["D1"].status == "ok"


def test_unreachable_gets_penalty_and_flag(toy):
    r = {p.drug: p for p in proximity_ranking(toy, ["g1", "g4"])}
    # max finite distance is 3 -> penalty 4 for both disease genes
    assert r["D3"].mean_distance == 4.0 and r["D3"].n_unreachable == 2
    assert r["D3"].status == "unreachable_penalty" and r["D3"].rank == 3


def test_ties_share_rank(toy):
    ranks = [p.rank for p in proximity_ranking(toy, ["g3"])]
    assert ranks[0] == ranks[1] == 1  # D1 and D2 are both 2 steps from g3


def test_unknown_disease_gene_raises(toy):
    with pytest.raises(ValueError, match="not in the graph"):
        proximity_ranking(toy, ["nope"])


def test_rwr_is_probability_and_prefers_close(toy):
    s = rwr_scores(toy, ["g1"])
    assert abs(sum(s.values()) - 1) < 1e-9
    assert s["D1"] > s["D2"] > 0


def test_rwr_ignores_disconnected_component(toy):
    assert rwr_scores(toy, ["g1"])["D3"] == 0.0


def test_rwr_rejects_isolated_node():
    g = build_bipartite({"D": {"g"}})
    g.add_node("x", bipartite="gene")
    with pytest.raises(ValueError):
        rwr_scores(g, ["g"])


def test_compare_rankings_identical_order(toy):
    prox = proximity_ranking(toy, ["g1"])
    cmp = compare_rankings(prox, rwr_ranking(toy, ["g1"]), k=2)
    assert cmp["top_k_overlap"] == 2 and cmp["spearman"] > 0


def test_real_data_all_reachable(hetero, disease_genes):
    r = proximity_ranking(hetero, disease_genes)
    assert len(r) == 72 and all(p.status == "ok" for p in r)
    assert [p.mean_distance for p in r] == sorted(p.mean_distance for p in r)
