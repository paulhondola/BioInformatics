import math
import re

import pytest

from gene_coexpression_networks.__main__ import REPORT
from gene_coexpression_networks.data import PROJECT_ROOT
from gene_coexpression_networks.enrichment import load_enrichment
from gene_coexpression_networks.network import (
    difference_within,
    louvain_stability,
    members,
    threshold_table,
)

TEX = (PROJECT_ROOT / "src/gene_coexpression_networks/report.tex").read_text(
    encoding="utf-8"
)
PLAIN = re.sub(r"\\(?:textbf|emph)\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
PLAIN = re.sub(r"\\(?:textbf|emph)\{([^{}]*)\}", r"\1", PLAIN).replace("$", "")


def test_readme_is_short_and_names_the_cli():
    lines = (PROJECT_ROOT / "README.txt").read_text(encoding="utf-8").splitlines()
    assert len(lines) <= 10
    assert any("uv run gene-coexpression-networks" in line for line in lines)


def test_report_dataset_numbers(dataset, analysis):
    log_all = dataset.expr.loc[analysis.expressed].add(1).map(math.log2)
    rank = int(log_all.var(axis=1).rank(ascending=False)["TP53"])
    for n in (*dataset.counts.values(), len(analysis.expressed)):
        assert str(n) in PLAIN
    assert f"locul {rank}" in PLAIN and "TP53" not in analysis.modules
    assert dataset.expr.shape[1] == 173 and dataset.mutated.sum() == 14
    assert "173 de pacienți" in PLAIN and "14 cu mutație TP53" in PLAIN


def test_report_threshold_table(analysis):
    for r in threshold_table(analysis.corr).itertuples():
        name = r"|\rho|" if r.Network == "absolute" else r"\rho"
        row = (
            f"{name} & {r.Threshold} & {r.Edges} & {r.Isolated} & "
            f"{r.MainModules} & {r.LargestModule} & {r.Modularity:.3f}"
        )
        assert row in PLAIN, row
    assert f"{len(members(analysis.modules))} de module" in PLAIN
    negative = int((analysis.corr.to_numpy() <= -0.6).sum() / 2)
    assert f"{negative} de perechi negative" in PLAIN


def test_report_tp53_table(dataset, analysis):
    for r in analysis.tp53.itertuples():
        row = f"M{r.Module} & {r.Genes} & {r.TopHub} & {r.MedianDifference:.2f} & "
        line = next(x for x in PLAIN.splitlines() if x.startswith(row))
        p, adjusted = line.removesuffix(r" \\").split(" & ")[-2:]
        assert float(p) == float(f"{r.P:.2g}"), row
        assert float(adjusted) == float(f"{r.AdjustedP:.2g}"), row
    significant = int((analysis.tp53["AdjustedP"] < 0.05).sum())
    assert f"{significant} din {len(analysis.tp53)} module" in PLAIN
    n_mut, n_wt, p = difference_within(
        analysis.log,
        analysis.chosen_genes,
        dataset.mutated,
        ~dataset.fab.isin(["M6", "M7"]),
    )
    assert f"({n_mut} vs.\\ {n_wt} de pacienți)" in PLAIN and f"p ={p:.2g}" in PLAIN


def test_report_chosen_module(analysis):
    genes = analysis.chosen_genes
    assert f"M{analysis.chosen} ({len(genes)} de gene)" in PLAIN
    hubs = analysis.hubs[analysis.hubs["Module"] == analysis.chosen]
    for r in hubs.itertuples():
        assert r.Gene in PLAIN and f"{r.IntramodularStrength:.2f}" in PLAIN
    named = "HBA1 HBA2 HBB HBG1 HBG2 ALAS2 PF4 PPBP ITGB3 PKLR RHAG KCNH2 ANK1 SLC4A1"
    assert set(named.split()) <= set(genes)
    assert set(louvain_stability(analysis.graph, genes)) == {1.0}


def test_report_module_descriptions(analysis):
    named = {
        0: "CD14 LYZ S100A8 S100A9",
        1: "CD34 BAALC",
        2: "MEIS1 HOXA9 HOXB3",
        5: "MPO ELANE",
        8: "LTF MMP8",
        9: "HDC EPX",
    }
    for module, genes in named.items():
        assert {analysis.modules[g] for g in genes.split()} == {module}


def test_report_enrichment(analysis):
    table = load_enrichment(analysis.chosen_genes, analysis.backgrounds)
    counts = table["Background"].value_counts()
    assert f"rămân {counts['variable']} termeni" in PLAIN
    assert f"({counts['expressed']} termeni; exemple)" in PLAIN
    small, large = PLAIN.split(f"{len(analysis.expressed)} gene exprimate &")
    for text, background in ((small, "variable"), (large, "expressed")):
        terms = table[table["Background"] == background].set_index("Term")
        shown = [x for x in text.splitlines() if re.search(r"(GO|KEGG):\d+ &", x)]
        assert len(shown) >= 3
        for line in shown:
            term = terms.loc[re.search(r"(GO|KEGG):\d+", line)[0]]
            base, exponent = f"{term['AdjustedP']:.1e}".split("e")
            assert rf"{base}\cdot10^{{{int(exponent)}}}" in line
            assert f"{term['Overlap']} din {term['TermSize']}" in line


def test_report_is_at_most_two_pages():
    pdf = PROJECT_ROOT / REPORT
    if not pdf.is_file():
        pytest.skip(f"{REPORT} not built yet")
    assert 1 <= len(re.findall(rb"/Type\s*/Page[^s]", pdf.read_bytes())) <= 2
