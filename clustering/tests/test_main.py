import csv
import zipfile

import pytest

from clustering.__main__ import build_submission_zip, main
from clustering.data import PROJECT_ROOT

EXPECTED = ["kmer_freqs", "silhouette", "clusters", "comparison"]
PNGS = ["dendrogram", "pca", "tree_clusters"]


def test_main_writes_all_outputs(tmp_path, capsys):
    assert main(["--results-dir", str(tmp_path)]) == 0
    for n in EXPECTED:
        assert (tmp_path / f"{n}_paulhondola.csv").is_file()
    for n in PNGS:
        assert (tmp_path / f"{n}_paulhondola.png").is_file()
    out = capsys.readouterr().out
    assert "Silhouette" in out and "ARI" in out


def test_clusters_csv_shape(tmp_path):
    main(["--results-dir", str(tmp_path)])
    with open(tmp_path / "clusters_paulhondola.csv") as f:
        rows = list(csv.reader(f))
    assert rows[0] == [
        "label",
        "group",
        "hier_best",
        "kmeans_best",
        "dbscan_best",
        "hier_k3",
        "kmeans_k3",
    ]
    assert len(rows) == 13


def test_zip_contents(tmp_path):
    if not (PROJECT_ROOT / "notes.pdf").is_file():
        pytest.skip("notes.pdf not built yet")
    with zipfile.ZipFile(build_submission_zip(PROJECT_ROOT, tmp_path / "x.zip")) as z:
        names = set(z.namelist())
    assert {
        "README.txt",
        "notes.pdf",
        "pyproject.toml",
        "data/tp53_cds.fasta",
        "data/tree_paulhondola.nwk",
        "results/pca_paulhondola.png",
        "src/clustering/__main__.py",
    } <= names
    assert not any("__pycache__" in n or n.endswith(".DS_Store") for n in names)
