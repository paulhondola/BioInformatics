"""TCGA AML dataset: RNA-seq expression, TP53 mutation status, and the download that produced them."""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

HANDLE: str = "paulhondola"
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
EXPRESSION_CSV: Path = PROJECT_ROOT / "data/expression_laml.csv.gz"
STATUS_CSV: Path = PROJECT_ROOT / "data/tp53_status_laml.csv"

STUDY = "laml_tcga_pan_can_atlas_2018"
EXPRESSION_URL = (
    "https://media.githubusercontent.com/media/cBioPortal/datahub/master/public/"
    f"{STUDY}/data_mrna_seq_v2_rsem.txt"
)
MUTATIONS_URL = (
    f"https://www.cbioportal.org/api/molecular-profiles/{STUDY}_mutations/mutations"
    f"?sampleListId={STUDY}_all&entrezGeneId=7157"  # 7157 = TP53
)
# FAB subtype (M0-M7) is only published with the original TCGA study
FAB_URL = (
    "https://www.cbioportal.org/api/studies/laml_tcga_pub/clinical-data"
    "?clinicalDataType=PATIENT&attributeId=FAB&pageSize=100000"
)


@dataclass(frozen=True)
class Dataset:
    """Cleaned expression (symbol x patient), Entrez IDs, TP53 status, FAB subtype and the cleaning counts."""

    expr: pd.DataFrame
    entrez: pd.Series
    mutated: pd.Series
    fab: pd.Series
    counts: dict[str, int]


def clean_matrix(
    raw: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, dict[str, int]]:
    """Drop rows without symbol or with missing values, keep the highest-mean duplicate, clip negatives to 0."""
    named = raw.dropna(subset=["Hugo_Symbol"])
    complete = named.dropna()
    values = complete.drop(columns=["Hugo_Symbol", "Entrez_Gene_Id"])
    order = values.mean(axis=1).sort_values(ascending=False, kind="stable").index
    kept = complete.loc[order].drop_duplicates("Hugo_Symbol").sort_index()
    kept = kept.set_index("Hugo_Symbol")
    counts = {
        "with_symbol": len(named),
        "complete": len(complete),
        "unique": len(kept),
    }
    entrez = kept.pop("Entrez_Gene_Id").astype(int)
    return kept.astype(float).clip(lower=0), entrez, counts


def load_dataset(
    expression: Path = EXPRESSION_CSV, status: Path = STATUS_CSV
) -> Dataset:
    """Load the committed tables; raise ``ValueError`` if they describe different patients."""
    expr, entrez, counts = clean_matrix(pd.read_csv(expression))
    table = pd.read_csv(status, index_col="Patient")
    if set(table.index) != set(expr.columns) or table.index.has_duplicates:
        diff = sorted(set(table.index) ^ set(expr.columns))
        raise ValueError(
            f"Patients differ between {expression} and {status}: {diff[:5]}"
        )
    table = table.loc[expr.columns]
    return Dataset(
        expr, entrez, table["TP53"].eq("mutated"), table["FAB"].fillna(""), counts
    )


def _get_json(url: str) -> list[dict]:
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)


def refresh_dataset(
    expression: Path = EXPRESSION_CSV, status: Path = STATUS_CSV
) -> None:
    """Download the expression table, TP53 mutations and FAB subtypes from cBioPortal."""
    raw = pd.read_csv(EXPRESSION_URL, sep="\t")
    patients = raw.columns.drop(["Hugo_Symbol", "Entrez_Gene_Id"])
    # 3 significant digits keep the file small without changing the network materially
    raw[patients] = raw[patients].map(lambda x: float(f"{x:.3g}"))
    calls = _get_json(MUTATIONS_URL)
    fab = {row["patientId"]: row["value"] for row in _get_json(FAB_URL)}
    changes: dict[str, set[str]] = {}
    for call in calls:
        changes.setdefault(call["sampleId"], set()).add(call["proteinChange"])
    table = pd.DataFrame(
        {
            "Patient": patients,
            "TP53": ["mutated" if p in changes else "wild-type" for p in patients],
            "ProteinChanges": [";".join(sorted(changes.get(p, ()))) for p in patients],
            "FAB": [fab.get(p[:12], "") for p in patients],  # sample ID -> patient ID
        }
    )
    expression.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(expression, index=False, compression={"method": "gzip", "mtime": 0})
    table.to_csv(status, index=False)
