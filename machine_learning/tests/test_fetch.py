import pytest

from machine_learning import fetch
from machine_learning.fetch import Tissue, parse_gct, pick_donors


@pytest.fixture(autouse=True)
def two_genes(monkeypatch):
    monkeypatch.setattr(fetch, "GENES", ("COP1", "TP53"))


def gct(*rows):
    head = ["#1.2", "3\t2", "id\tName\tDescription\tGTEX-AAA-1-SM-1\tGTEX-BBB-2-SM-2"]
    return [line + "\n" for line in [*head, *rows]]


COP1 = "0\tENSG1.1\tRFWD2\t1.5\t2"
TP53 = "1\tENSG2.1\tTP53\t3\t4"


def test_parse_gct():
    t = parse_gct(gct(COP1, "9\tENSG9\tACTB\t7\t8", TP53))
    assert t.donors == ["GTEX-AAA", "GTEX-BBB"]
    assert t.tpm == {"COP1": [1.5, 2.0], "TP53": [3.0, 4.0]}


def test_parse_gct_missing_gene():
    with pytest.raises(ValueError, match="COP1"):
        parse_gct(gct(TP53))


def test_parse_gct_duplicate_gene():
    with pytest.raises(ValueError, match="TP53"):
        parse_gct(gct(COP1, TP53, TP53))


def test_pick_donors_unique():
    ids = [f"D{i}" for i in range(12)]
    tissues = {"big": Tissue(ids, {}), "small": Tissue(ids[:5], {})}
    picks = pick_donors(tissues, n=5)
    chosen = [tissues[t].donors[i] for t, idx in picks.items() for i in idx]
    assert [len(v) for v in picks.values()] == [5, 5]
    assert len(set(chosen)) == 10
    assert picks == pick_donors(tissues, n=5)


def test_pick_donors_too_few():
    with pytest.raises(ValueError, match="liver"):
        pick_donors({"liver": Tissue(["a", "b"], {})}, n=3)
