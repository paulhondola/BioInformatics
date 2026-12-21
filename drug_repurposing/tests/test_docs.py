import re

import pytest

from drug_repurposing.data import PROJECT_ROOT
from drug_repurposing.network import similarity_edges
from drug_repurposing.proximity import compare_rankings, proximity_ranking, rwr_ranking

REPORT = (PROJECT_ROOT / "src/drug_repurposing/report.tex").read_text(encoding="utf-8")


def test_readme_short_and_names_cli():
    lines = (PROJECT_ROOT / "README.txt").read_text(encoding="utf-8").splitlines()
    assert len(lines) <= 10 and any("uv run drug-repurposing" in line for line in lines)


def test_report_numbers_match_pipeline(hetero, disease_genes, drug2genes):
    prox = proximity_ranking(hetero, disease_genes)
    rwr = rwr_ranking(hetero, disease_genes)
    cmp = compare_rankings(prox, rwr)
    assert f"{cmp['spearman']:.4f}" in REPORT
    assert f"\\textbf{{{cmp['top_k_overlap']}/5}}" in REPORT
    rwr_rank = {d: r for d, _, r in rwr}
    for p in prox[:10]:
        row = f"{p.rank} & {p.drug} & {p.mean_distance:.4f} & {p.n_targets} &"
        assert row in REPORT and f"{rwr_rank[p.drug]} \\\\" in REPORT, p.drug
    assert f"{len(similarity_edges(drug2genes))} de muchii" in REPORT
    r015 = next(p for p in prox if p.drug == "R015")
    assert (
        f"{r015.rank}/{rwr_rank['R015']}" in REPORT
        and f"{r015.mean_distance:.4f}" in REPORT
    )


def test_report_names_deliverables():
    for name in ("drug_summary", "drug_similarity", "network_drug_gene"):
        assert name.replace("_", r"\_") + r"\_paulhondola" in REPORT or name in REPORT


def test_report_pdf_at_most_three_pages():
    pdf = PROJECT_ROOT / "report_repurposing_paulhondola.pdf"
    if not pdf.is_file():
        pytest.skip("report not built yet")
    assert 1 <= len(re.findall(rb"/Type\s*/Page[^s]", pdf.read_bytes())) <= 3
