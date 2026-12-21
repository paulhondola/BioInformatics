"""Input loaders for the drug-gene table, disease genes, PPI edges and known associations."""

from __future__ import annotations

import csv
from pathlib import Path

HANDLE: str = "paulhondola"
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA: Path = PROJECT_ROOT / "data"


def _rows(path: Path, columns: list[str]) -> list[dict[str, str]]:
    """Read a CSV and require exactly ``columns`` as header and no empty fields."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != columns:
            raise ValueError(
                f"{path.name}: expected columns {columns}, got {reader.fieldnames}"
            )
        rows = list(reader)
    # DictReader puts surplus fields under the None key and fills missing ones with None
    if not rows or any(None in r or not all(r.values()) for r in rows):
        raise ValueError(f"{path.name}: empty table, empty field or extra field")
    return rows


def load_drug_gene(path: Path) -> dict[str, set[str]]:
    """drug -> set of target genes from ``drug,gene`` rows."""
    out: dict[str, set[str]] = {}
    for r in _rows(path, ["drug", "gene"]):
        out.setdefault(r["drug"], set()).add(r["gene"])
    return out


def load_disease_genes(path: Path) -> list[str]:
    """One gene per line, order kept, duplicates rejected."""
    genes = [ln.strip() for ln in Path(path).read_text().splitlines() if ln.strip()]
    if not genes or len(set(genes)) != len(genes):
        raise ValueError(f"{Path(path).name}: empty or duplicated disease genes")
    return genes


def load_ppi(path: Path) -> list[tuple[str, str]]:
    """Undirected protein-protein edges; self-loops and duplicates rejected."""
    edges = [
        (r["protein_a"], r["protein_b"])
        for r in _rows(path, ["protein_a", "protein_b"])
    ]
    keys = [tuple(sorted(e)) for e in edges]
    if any(a == b for a, b in edges) or len(set(keys)) != len(keys):
        raise ValueError(f"{Path(path).name}: self-loop or duplicated edge")
    return edges


def load_known(path: Path, disease: str) -> set[str]:
    """Drugs marked ``known`` for ``disease`` in the catalog (used only as a sanity check)."""
    rows = _rows(path, ["disease_id", "drug_id", "status"])
    return {
        r["drug_id"]
        for r in rows
        if r["disease_id"] == disease and r["status"] == "known"
    }


def load_pathways(path: Path, id_col: str) -> dict[str, set[str]]:
    """``id -> pathway set`` from drugs.csv (``drug_id``) or diseases.csv (``disease_id``)."""
    cols = (
        ["drug_id", "pathways"]
        if id_col == "drug_id"
        else ["disease_id", "pathways", "split"]
    )
    return {r[id_col]: set(r["pathways"].split(";")) for r in _rows(path, cols)}
