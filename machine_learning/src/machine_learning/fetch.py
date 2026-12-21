"""Build data/expression_matrix_<handle>.csv from GTEx v8 (needs network; run once).

    uv run python -m machine_learning.fetch

GTEx donors often give several tissues, so 80 samples per tissue are drawn from 480
different donors: nobody can end up in both the training and the test set.
"""

from __future__ import annotations

import csv
import gzip
import io
import random
import urllib.request
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from machine_learning.data import GENES, MATRIX, RANDOM_STATE, TISSUES

URL = (
    "https://storage.googleapis.com/adult-gtex/bulk-gex/v8/rna-seq/tpms-by-tissue/"
    "gene_tpm_2017-06-05_v8_{}.gct.gz"
)
SAMPLES_PER_TISSUE = 80
GTEX_ALIASES = {"COP1": "RFWD2"}  # GTEx v8 still uses the old symbol


@dataclass(frozen=True)
class Tissue:
    """Donors in column order and, per gene, TPM values in the same order."""

    donors: list[str]
    tpm: dict[str, list[float]]


def parse_gct(lines: Iterable[str]) -> Tissue:
    wanted = {GTEX_ALIASES.get(g, g): g for g in GENES}
    it = iter(lines)
    next(it)  # version
    next(it)  # dimensions
    samples = next(it).rstrip("\n").split("\t")[3:]
    tpm: dict[str, list[float]] = {}
    for line in it:
        _, _, symbol, values = line.rstrip("\n").split("\t", 3)
        gene = wanted.get(symbol)
        if gene is None:
            continue
        if gene in tpm:
            raise ValueError(f"gene {gene} appears twice in the GTEx file")
        tpm[gene] = [float(v) for v in values.split("\t")]
    if missing := set(GENES) - set(tpm):
        raise ValueError(f"genes missing from the GTEx file: {sorted(missing)}")
    return Tissue(["-".join(s.split("-")[:2]) for s in samples], tpm)


def pick_donors(
    tissues: dict[str, Tissue], n: int = SAMPLES_PER_TISSUE, seed: int = RANDOM_STATE
) -> dict[str, list[int]]:
    """Pick ``n`` columns per tissue, scarcest tissue first, never reusing a donor."""
    rng = random.Random(seed)
    used: set[str] = set()
    picks = {}
    for name in sorted(tissues, key=lambda t: len(tissues[t].donors)):
        donors = tissues[name].donors
        free = [i for i, d in enumerate(donors) if d not in used]
        if len(free) < n:
            raise ValueError(f"{name}: only {len(free)} unused donors, need {n}")
        picks[name] = sorted(rng.sample(free, n))
        used.update(donors[i] for i in picks[name])
    return picks


def _download(tissue: str) -> Tissue:
    with (
        urllib.request.urlopen(URL.format(tissue.lower()), timeout=120) as r,
        io.TextIOWrapper(gzip.GzipFile(fileobj=r), encoding="utf-8") as lines,
    ):
        return parse_gct(lines)


def main() -> int:
    with ThreadPoolExecutor(len(TISSUES)) as pool:
        tissues = dict(zip(TISSUES, pool.map(_download, TISSUES)))
    picks = pick_donors(tissues)
    with MATRIX.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow([*GENES, "Label"])
        for t in TISSUES:
            w.writerows([*(tissues[t].tpm[g][i] for g in GENES), t] for i in picks[t])
    print(f"Wrote {MATRIX}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
