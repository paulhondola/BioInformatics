import numpy as np
import pandas as pd
import pytest

from gene_coexpression_networks.data import clean_matrix, load_dataset

RAW = pd.DataFrame(
    {
        "Hugo_Symbol": ["A", "B", "B", None, "C"],
        "Entrez_Gene_Id": [1, 2, 3, 4, 5],
        "P1": [-0.5, 1.0, 9.0, 5.0, np.nan],
        "P2": [2.0, 1.0, 9.0, 5.0, 3.0],
    }
)


def test_clean_matrix_rules():
    expr, entrez, counts = clean_matrix(RAW)
    assert list(expr.index) == ["A", "B"]  # no symbol and missing values are dropped
    assert expr.loc["A", "P1"] == 0  # negative clipped
    assert expr.loc["B"].tolist() == [9, 9] and entrez["B"] == 3  # higher mean kept
    assert counts == {"with_symbol": 4, "complete": 3, "unique": 2}


def test_mismatched_patients_are_rejected(tmp_path):
    RAW.to_csv(tmp_path / "e.csv", index=False)
    (tmp_path / "s.csv").write_text(
        "Patient,TP53,FAB\nP1,mutated,M1\nP3,wild-type,M2\n"
    )
    with pytest.raises(ValueError, match="Patients differ"):
        load_dataset(tmp_path / "e.csv", tmp_path / "s.csv")


def test_status_follows_patient_order(tmp_path):
    RAW.to_csv(tmp_path / "e.csv", index=False)
    (tmp_path / "s.csv").write_text("Patient,TP53,FAB\nP2,mutated,M6\nP1,wild-type,\n")
    ds = load_dataset(tmp_path / "e.csv", tmp_path / "s.csv")
    assert ds.mutated.to_dict() == {"P1": False, "P2": True}
    assert ds.fab.to_dict() == {"P1": "", "P2": "M6"}


def test_real_dataset(dataset):
    assert dataset.expr.shape[1] == 173 and int(dataset.mutated.sum()) == 14
    assert np.isfinite(dataset.expr.to_numpy()).all()
    assert dataset.expr.index.is_unique
