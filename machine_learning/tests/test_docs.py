import re

import pytest

from machine_learning.__main__ import REPORT
from machine_learning.data import PROJECT_ROOT


@pytest.fixture(scope="module")
def output():
    """The committed pipeline output: the run whose numbers the report quotes."""
    path = PROJECT_ROOT / "results/pipeline_output_paulhondola.txt"
    return path.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def notes():
    return (PROJECT_ROOT / "src/machine_learning/notes.tex").read_text(encoding="utf-8")


def test_readme_short_and_names_cli():
    lines = (PROJECT_ROOT / "README.txt").read_text(encoding="utf-8").splitlines()
    assert len(lines) <= 10
    assert any("uv run machine-learning" in line for line in lines)


@pytest.mark.parametrize(
    ("prefix", "count"),
    [
        ("Macro-F1", 1),
        ("K=", 3),
        ("PCA ", 2),
        (r"\d+% hidden", 2),
        (r"(rf|logreg|(base|pseudo|acc)_\d+) +\d", 8),
        (r"\w+ vs \w+: better", 3),
        (r"\d+ stomach samples|Liver mean", 2),
        ("CCND2 |CASP8 |STEAP3 |ADGRB1 |RPRM |SFN ", 6),
    ],
)
def test_notes_quote_committed_output(output, notes, prefix, count):
    lines = [ln for ln in output.splitlines() if re.match(prefix, ln)]
    assert len(lines) == count
    for line in lines:
        for number in re.findall(r"\d+\.\d+|(?<=in )\d+", line):
            assert re.search(rf"(?<![\d.]){re.escape(number)}(?!\d)", notes), line


def test_notes_name_top_and_dropped_genes(output, notes):
    top = re.search(r"Top 10 genes: (.*)", output)[1].split(", ")[:5]
    dropped = re.search(r"Dropped low-variance genes: (.*)", output)[1].split(", ")
    assert len(dropped) == 10
    for gene in [t.split()[0] for t in top] + dropped:
        assert gene in notes
    for value in (t.split()[1] for t in top):
        assert value in notes


def test_report_page_count():
    pdf = PROJECT_ROOT / REPORT
    if not pdf.is_file():
        pytest.skip("report not built yet")
    assert 1 <= len(re.findall(rb"/Type\s*/Page[^s]", pdf.read_bytes())) <= 3
