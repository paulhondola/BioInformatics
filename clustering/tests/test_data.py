import pytest

from clustering.data import PROJECT_ROOT, load_dataset

FASTA = PROJECT_ROOT / "data/tp53_cds.fasta"
TREE = PROJECT_ROOT / "data/tree_paulhondola.nwk"


def test_real_dataset_loads():
    ds = load_dataset(FASTA, TREE)
    assert len(ds.labels) == 12 and ds.labels[0] == "Homo_sapiens"
    assert ds.groups[ds.labels.index("Gallus_gallus")] == "Bird"
    assert {t.name for t in ds.tree.get_terminals()} == set(ds.labels)


def test_data_is_byte_identical_to_lab04():
    lab04 = PROJECT_ROOT.parent / "phylogenetics"
    if not lab04.is_dir():
        pytest.skip("Lab 04 not present (ZIP context)")
    assert FASTA.read_bytes() == (lab04 / "data/tp53_cds.fasta").read_bytes()
    assert TREE.read_bytes() == (lab04 / "results/tree_paulhondola.nwk").read_bytes()


def test_label_mismatch_raises(tmp_path):
    bad = tmp_path / "bad.nwk"
    bad.write_text(TREE.read_text().replace("Homo_sapiens", "Homo_x"))
    with pytest.raises(ValueError, match="Homo"):
        load_dataset(FASTA, bad)
