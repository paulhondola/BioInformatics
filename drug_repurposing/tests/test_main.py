import csv
import zipfile

import pytest

from drug_repurposing.__main__ import build_submission_zip, main
from drug_repurposing.data import PROJECT_ROOT


def _rows(p):
    with open(p) as f:
        return list(csv.reader(f))


def test_main_writes_all_deliverables(tmp_path, capsys):
    assert main(["--results-dir", str(tmp_path)]) == 0
    for n in ("drug_summary", "drug_similarity", "drug_priority", "rwr_vs_proximity"):
        assert (tmp_path / f"{n}_paulhondola.csv").is_file()
    assert (tmp_path / "network_drug_gene_paulhondola.png").stat().st_size > 10_000
    assert "Spearman" in capsys.readouterr().out


def test_csv_shapes(tmp_path):
    main(["--results-dir", str(tmp_path)])
    summary = _rows(tmp_path / "drug_summary_paulhondola.csv")
    assert summary[0] == ["drug", "num_targets"] and len(summary) == 73
    assert sum(int(r[1]) for r in summary[1:]) == 164
    sim = _rows(tmp_path / "drug_similarity_paulhondola.csv")
    assert sim[0] == ["drug1", "drug2", "similarity"] and len(sim) == 90
    prio = _rows(tmp_path / "drug_priority_paulhondola.csv")
    assert prio[0][:2] == ["drug", "mean_distance"] and len(prio) == 73
    assert prio[1][0] == "R014" and prio[1][-1] == "1"
    d = [float(r[1]) for r in prio[1:]]
    assert d == sorted(d)


def test_zip_contents(tmp_path):
    if not (PROJECT_ROOT / "report_repurposing_paulhondola.pdf").is_file():
        pytest.skip("report not built yet")
    with zipfile.ZipFile(build_submission_zip(PROJECT_ROOT, tmp_path / "x.zip")) as z:
        names = set(z.namelist())
    assert {
        "README.txt",
        "report_repurposing_paulhondola.pdf",
        "pyproject.toml",
        "data/drug_gene_paulhondola.csv",
        "data/disease_genes_paulhondola.txt",
        "results/drug_priority_paulhondola.csv",
        "results/network_drug_gene_paulhondola.png",
        "src/drug_repurposing/__main__.py",
    } <= names
    assert not any("__pycache__" in n or n.endswith(".DS_Store") for n in names)


@pytest.mark.parametrize("flag", ["--pdf", "--zip"])
def test_custom_results_dir_rejected_with_pdf_or_zip(tmp_path, flag):
    # both read the default results/, so they would ship stale files
    with pytest.raises(SystemExit):
        main(["--results-dir", str(tmp_path), flag])
    assert not list(tmp_path.iterdir())
