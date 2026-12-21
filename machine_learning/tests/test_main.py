import csv
import re
import zipfile

import pytest

from machine_learning.__main__ import REPORT, build_submission_zip, summary, wins
from machine_learning.data import PROJECT_ROOT, TISSUES

OUTPUTS = {
    "classification_report_paulhondola.txt",
    "confusion_rf_paulhondola.png",
    "feature_importance_paulhondola.csv",
    "cluster_crosstab_paulhondola.csv",
    "sup_vs_unsup_scatter_paulhondola.png",
    "pca_low_variance_paulhondola.png",
    "repeated_splits_paulhondola.csv",
    "pipeline_output_paulhondola.txt",
}


def numbers(text):
    return [float(n) for n in re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])", text)]


def test_writes_every_output(run):
    out, _ = run
    assert {p.name for p in out.iterdir()} == OUTPUTS
    assert all(p.stat().st_size > 0 for p in out.iterdir())


def test_report_has_both_models(run):
    text = (run[0] / "classification_report_paulhondola.txt").read_text()
    assert "Random Forest" in text and "Logistic Regression" in text
    assert all(text.count(t) == 2 for t in TISSUES)


def test_repeated_csv_has_20_splits(run):
    with open(run[0] / "repeated_splits_paulhondola.csv") as f:
        assert [int(r["seed"]) for r in csv.DictReader(f)] == list(range(20))


# Random Forest scores differ slightly between arm64 and x86 (probably ties between equally
# good splits), which can move one or two test samples. So a fresh run must be close to the committed files,
# not identical; the report quotes the committed ones.
@pytest.mark.parametrize(
    ("name", "tol"),
    [
        ("classification_report_paulhondola.txt", 0.06),
        ("cluster_crosstab_paulhondola.csv", 2),
        ("repeated_splits_paulhondola.csv", 0.04),
    ],
)
def test_committed_results_are_close(run, name, tol):
    committed = numbers((PROJECT_ROOT / "results" / name).read_text())
    assert len(committed) > 30
    assert numbers((run[0] / name).read_text()) == pytest.approx(committed, abs=tol)


def test_committed_importance_is_close(run):
    def importance(folder):
        with open(folder / "feature_importance_paulhondola.csv") as f:
            return {r["Gene"]: float(r["Importance"]) for r in csv.DictReader(f)}

    committed = importance(PROJECT_ROOT / "results")
    assert importance(run[0]) == pytest.approx(committed, abs=0.01)


def test_committed_means_are_close(run):
    def means(folder):
        with open(folder / "repeated_splits_paulhondola.csv") as f:
            rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
        return {k: summary(rows, k)[0] for k in rows[0]}

    assert means(run[0]) == pytest.approx(means(PROJECT_ROOT / "results"), abs=0.005)


def test_summary_and_wins():
    rows = [{"a": 1.0, "b": 0.5}, {"a": 3.0, "b": 3.0}]
    assert summary(rows, "a") == (2.0, pytest.approx(2**0.5), 1.0, 3.0)
    assert wins(rows, "a", "b") == 1  # a tie is not a win


def test_zip_requires_report(tmp_path):
    for name in ("README.txt", "pyproject.toml", ".python-version", "uv.lock"):
        (tmp_path / name).write_text("x")
    with pytest.raises(FileNotFoundError, match="report_lab08_paulhondola.pdf"):
        build_submission_zip(tmp_path, tmp_path / "x.zip")
    assert not (tmp_path / "x.zip").exists()


def test_zip_contents(tmp_path):
    if not (PROJECT_ROOT / REPORT).is_file():
        pytest.skip("report not built yet")
    with zipfile.ZipFile(build_submission_zip(PROJECT_ROOT, tmp_path / "x.zip")) as z:
        names = set(z.namelist())
    assert {
        "README.txt",
        "report_lab08_paulhondola.pdf",
        "pyproject.toml",
        "uv.lock",
        "data/expression_matrix_paulhondola.csv",
        "src/machine_learning/__main__.py",
        "tests/test_main.py",
    } <= names
    assert {f"results/{n}" for n in OUTPUTS} <= names
    assert not any("__pycache__" in n or n.endswith(".DS_Store") for n in names)
