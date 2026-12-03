"""Lab 04 dataset: 12 TP53 CDS, their groups and the Lab 04 NJ tree."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from Bio import Phylo, SeqIO
from Bio.Phylo.BaseTree import Tree

HANDLE: str = "paulhondola"
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

SPECIES: tuple[tuple[str, str], ...] = (
    ("Homo_sapiens", "Primates"),
    ("Pan_troglodytes", "Primates"),
    ("Macaca_mulatta", "Primates"),
    ("Mus_musculus", "Rodents"),
    ("Rattus_norvegicus", "Rodents"),
    ("Canis_lupus_familiaris", "Laurasiatheria"),
    ("Bos_taurus", "Laurasiatheria"),
    ("Sus_scrofa", "Laurasiatheria"),
    ("Gallus_gallus", "Bird"),
    ("Xenopus_tropicalis", "Amphibian"),
    ("Danio_rerio", "Fish"),
    ("Oryzias_latipes", "Fish"),
)

GROUP_COLORS: dict[str, str] = {
    "Primates": "#c0392b",
    "Rodents": "#d68910",
    "Laurasiatheria": "#7d3c98",
    "Bird": "#1e8449",
    "Amphibian": "#2471a3",
    "Fish": "#566573",
}


@dataclass(frozen=True)
class Dataset:
    """Sequences, groups (FASTA order) and the Lab 04 tree."""

    labels: tuple[str, ...]
    seqs: tuple[str, ...]
    groups: tuple[str, ...]
    tree: Tree


def load_dataset(fasta: Path, tree: Path) -> Dataset:
    """Load FASTA + Newick; raise ``ValueError`` if labels differ between FASTA, tree and SPECIES."""
    with open(fasta) as fh:
        recs = list(SeqIO.parse(fh, "fasta"))
    labels = tuple(r.description.split()[0] for r in recs)
    seqs = tuple(str(r.seq).upper() for r in recs)
    t = Phylo.read(tree, "newick")
    sets = {
        "FASTA": set(labels),
        "tree": {c.name for c in t.get_terminals()},
        "SPECIES": {s for s, _ in SPECIES},
    }
    for a, b in (("FASTA", "tree"), ("FASTA", "SPECIES")):
        if sets[a] != sets[b]:
            raise ValueError(
                f"Label mismatch {a} vs {b}: only in {a} {sorted(sets[a] - sets[b])}, "
                f"only in {b} {sorted(sets[b] - sets[a])}"
            )
    group_of = dict(SPECIES)
    return Dataset(labels, seqs, tuple(group_of[x] for x in labels), t)
