import json

import pytest

from gene_coexpression_networks.enrichment import load_enrichment


def term(native, p):
    return {
        "source": "GO:BP",
        "native": native,
        "name": "n",
        "p_value": p,
        "intersection_size": 1,
        "term_size": 2,
    }


def test_terms_sorted_per_background(tmp_path):
    path = tmp_path / "g.json"
    result = {"size": 9, "terms": [term("late", 0.04), term("early", 0.01)]}
    path.write_text(json.dumps({"genes": ["A", "B"], "backgrounds": {"x": result}}))
    assert load_enrichment(["B", "A"], path)["Term"].tolist() == ["early", "late"]


def test_enrichment_of_another_module_is_rejected(tmp_path):
    path = tmp_path / "g.json"
    path.write_text(json.dumps({"genes": ["A"], "backgrounds": {}}))
    with pytest.raises(ValueError, match="--refresh"):
        load_enrichment(["A", "B"], path)
