import re

import pytest

from clustering.cluster import (
    best,
    by_k,
    dbscan_sweep,
    eps_window,
    hierarchical_sweep,
    kmeans_sweep,
)
from clustering.compare import compare
from clustering.data import PROJECT_ROOT
from clustering.features import kmer_frequencies

NOTES = (PROJECT_ROOT / "src/clustering/notes.tex").read_text(encoding="utf-8")


def test_readme_short_and_names_cli():
    lines = (PROJECT_ROOT / "README.txt").read_text(encoding="utf-8").splitlines()
    assert len(lines) <= 10 and any("uv run clustering" in line for line in lines)


def test_notes_numbers_match_pipeline(dataset):
    X = kmer_frequencies(dataset.seqs)
    hier, km, db = hierarchical_sweep(X), kmeans_sweep(X), dbscan_sweep(X)
    db_best = best(db)
    parts = [best(hier), best(km), db_best, by_k(hier, 3), by_k(km, 3)]
    # ponytail: 4 decimals (stricter than .2f) — the notes quote the pipeline's 4-decimal output
    for p in [*hier, *km, *parts]:
        assert f"{p.silhouette:.4f}" in NOTES, p.param
    for p in [*hier, *km, db_best]:
        assert f"{compare('x', dataset.labels, p, dataset.tree).ari:.4f}" in NOTES
    lo, hi = eps_window(db_best, X)
    assert f"{lo:.4f}" in NOTES and f"{hi:.4f}" in NOTES


def test_notes_name_reused_files():
    assert r"tree\_paulhondola.nwk" in NOTES and r"tp53\_cds.fasta" in NOTES


def test_notes_pdf_at_most_two_pages():
    pdf = PROJECT_ROOT / "notes.pdf"
    if not pdf.is_file():
        pytest.skip("notes.pdf not built yet")
    assert 1 <= len(re.findall(rb"/Type\s*/Page[^s]", pdf.read_bytes())) <= 2
