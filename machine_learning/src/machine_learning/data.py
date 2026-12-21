"""Expression matrix: 75 p53-pathway genes in 480 GTEx samples from six tissues."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

HANDLE: str = "paulhondola"
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
MATRIX: Path = PROJECT_ROOT / f"data/expression_matrix_{HANDLE}.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.25

TISSUES: tuple[str, ...] = (
    "Liver",
    "Colon_Transverse",
    "Colon_Sigmoid",
    "Small_Intestine_Terminal_Ileum",
    "Stomach",
    "Brain_Cortex",
)

# All genes of KEGG pathway hsa04115 (p53 signaling pathway), accessed 2026-12-21.
_KEGG_P53 = """
ADGRB1 AIFM2 APAF1 ATM ATR BAX BBC3 BCL2 BCL2L1 BID CASP3 CASP8 CASP9 CCNB1 CCNB2 CCND1
CCND2 CCND3 CCNE1 CCNE2 CCNG1 CCNG2 CD82 CDK1 CDK2 CDK4 CDK6 CDKN1A CDKN2A CHEK1 CHEK2
COP1 CYCS DDB2 EI24 FAS GADD45A GADD45B GADD45G GORAB GTSE1 IGF1 IGFBP3 MDM2 MDM4 PERP
PIDD1 PMAIP1 PPM1D PPP1R13L PTEN RCHY1 RPRM RRM2 RRM2B SERPINB5 SERPINE1 SESN1 SESN2
SESN3 SFN SHISA5 SIAH1 SIVA1 STEAP3 THBS1 TNFRSF10A TNFRSF10B TP53 TP53AIP1 TP53I3 TP73
TSC2 ZMAT3 ZNF385A
"""
GENES: tuple[str, ...] = tuple(_KEGG_P53.split())


@dataclass(frozen=True)
class Dataset:
    """``X`` is log2(TPM + 1), samples x genes; ``classes[y[i]] == labels[i]``."""

    genes: tuple[str, ...]
    X: np.ndarray
    labels: np.ndarray
    y: np.ndarray
    classes: tuple[str, ...]


def _tpm(text: str, line: int) -> float:
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"line {line}: {text!r} is not a non-negative TPM value")
    return value


def load_dataset(path: Path = MATRIX) -> Dataset:
    """Read the CSV (gene columns with raw TPM, last column ``Label``)."""
    with open(path, newline="", encoding="utf-8") as f:
        header, *rows = csv.reader(f)
    if header[-1] != "Label":
        raise ValueError(f"{path}: the last column must be 'Label', not {header[-1]!r}")
    for i, row in enumerate(rows, 2):
        if len(row) != len(header):
            raise ValueError(f"line {i}: {len(row)} columns, expected {len(header)}")
    tpm = [[_tpm(v, i) for v in row[:-1]] for i, row in enumerate(rows, 2)]
    labels = np.array([row[-1] for row in rows])
    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)
    return Dataset(
        genes=tuple(header[:-1]),
        X=np.log2(np.array(tpm) + 1),
        labels=labels,
        y=y,
        classes=tuple(encoder.classes_.tolist()),
    )


def split(y: np.ndarray, seed: int = RANDOM_STATE) -> tuple[np.ndarray, np.ndarray]:
    """Stratified train/test row indices."""
    train, test = train_test_split(
        np.arange(len(y)), test_size=TEST_SIZE, stratify=y, random_state=seed
    )
    return train, test
