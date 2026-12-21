import pytest

from drug_repurposing.data import (
    DATA,
    load_disease_genes,
    load_drug_gene,
    load_known,
    load_pathways,
    load_ppi,
)


def test_real_inputs(drug2genes, disease_genes):
    assert len(drug2genes) == 72 and sum(map(len, drug2genes.values())) == 164
    assert disease_genes == ["P03_02", "P03_04", "P03_06"]
    assert len(load_ppi(DATA / "interactions.csv")) == 181
    assert load_known(DATA / "associations.csv", "D03") == {"R013", "R014", "R015"}
    assert load_pathways(DATA / "diseases.csv", "disease_id")["D03"] == {"C03", "M03"}
    assert len(load_pathways(DATA / "drugs.csv", "drug_id")) == 72


def test_bad_header_rejected(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("drug,protein\nA,G1\n")
    with pytest.raises(ValueError, match="expected columns"):
        load_drug_gene(p)


def test_empty_field_rejected(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("drug,gene\nA,\n")
    with pytest.raises(ValueError):
        load_drug_gene(p)


def test_duplicate_disease_gene_rejected(tmp_path):
    p = tmp_path / "g.txt"
    p.write_text("G1\nG1\n")
    with pytest.raises(ValueError):
        load_disease_genes(p)


def test_ppi_self_loop_rejected(tmp_path):
    p = tmp_path / "p.csv"
    p.write_text("protein_a,protein_b\nA,A\n")
    with pytest.raises(ValueError):
        load_ppi(p)


def test_extra_column_rejected(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("drug,gene\nA,G1,G2\n")
    with pytest.raises(ValueError, match="extra field"):
        load_drug_gene(p)
