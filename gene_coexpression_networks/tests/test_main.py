import csv
import zipfile

import pytest

from gene_coexpression_networks import __main__ as cli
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


@pytest.mark.parametrize("flag", ["--pdf", "--zip"])
def test_packaging_rejects_another_results_dir(tmp_path, flag):
    with pytest.raises(SystemExit):
        main(["--results-dir", str(tmp_path / "out"), flag])
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("fails", [True, False])
def test_refresh_replaces_all_inputs_or_none(tmp_path, monkeypatch, dataset, fails):
    names = ("EXPRESSION_CSV", "STATUS_CSV", "ENRICHMENT_JSON")
    targets = [tmp_path / name for name in names]
    for name, target in zip(names, targets):
        target.write_text("old")
        monkeypatch.setattr(cli, name, target)

    def fake_dataset(expression, status):
        expression.write_text("new")
        status.write_text("new")

    def fake_enrichment(genes, backgrounds, entrez, path):
        if fails:
            raise TimeoutError
        path.write_text("new")

    monkeypatch.setattr(cli, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(cli, "refresh_dataset", fake_dataset)
    monkeypatch.setattr(cli, "load_dataset", lambda *paths: dataset)
    monkeypatch.setattr(cli, "refresh_enrichment", fake_enrichment)
    if fails:
        with pytest.raises(TimeoutError):
            cli.refresh_all()
    else:
        cli.refresh_all()
    assert {t.read_text() for t in targets} == {"old" if fails else "new"}
    assert set(tmp_path.iterdir()) == set(targets)  # no temporary files left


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
