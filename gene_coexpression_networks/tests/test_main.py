import csv
import zipfile

import pytest

from gene_coexpression_networks.__main__ import REPORT, build_submission_zip, main
from gene_coexpression_networks.data import PROJECT_ROOT

OUTPUTS = {
    "modules_tp53_paulhondola.csv",
    "hubs_tp53_paulhondola.csv",
    "network_tp53_paulhondola.png",
    "thresholds_paulhondola.csv",
    "tp53_association_paulhondola.csv",
    "enrichment_tp53_paulhondola.csv",
}


def test_main_reproduces_the_committed_tables(tmp_path):
    assert main(["--results-dir", str(tmp_path)]) == 0
    assert {p.name for p in tmp_path.iterdir()} == OUTPUTS
    with open(tmp_path / "modules_tp53_paulhondola.csv") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["Gene", "Module"] and len(rows) == 501
    for name in ("modules_tp53_paulhondola.csv", "enrichment_tp53_paulhondola.csv"):
        committed = PROJECT_ROOT / "results" / name
        assert (tmp_path / name).read_text() == committed.read_text(), name


def test_interpreted_module_has_the_smallest_adjusted_p(analysis):
    table = analysis.tp53.set_index("Module")
    assert table.loc[analysis.chosen, "AdjustedP"] == table["AdjustedP"].min()


def test_zip_contents(tmp_path):
    if not (PROJECT_ROOT / REPORT).is_file():
        pytest.skip(f"{REPORT} not built yet")
    with zipfile.ZipFile(build_submission_zip(PROJECT_ROOT, tmp_path / "x.zip")) as z:
        names = set(z.namelist())
    assert {f"results/{n}" for n in OUTPUTS} <= names
    assert {
        "README.txt",
        REPORT,
        "uv.lock",
        "data/expression_laml.csv.gz",
        "src/gene_coexpression_networks/__main__.py",
    } <= names
    assert not any(
        "__pycache__" in n or n.endswith((".DS_Store", ".zip")) for n in names
    )
