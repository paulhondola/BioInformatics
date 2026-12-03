import csv

import numpy as np
import pytest

from clustering.features import KMERS, kmer_frequencies, write_features_csv


def test_overlapping_counts():
    X = kmer_frequencies(["ACGTA"])
    assert (
        X[0, KMERS.index("ACG")]
        == X[0, KMERS.index("CGT")]
        == X[0, KMERS.index("GTA")]
        == pytest.approx(1 / 3)
    )
    assert X.sum() == pytest.approx(1.0)


def test_non_acgt_kmers_skipped():
    X = kmer_frequencies(["AAAYAAA"])  # only AAA (positions 0 and 4) are valid
    assert X[0, KMERS.index("AAA")] == pytest.approx(1.0)
    assert np.count_nonzero(X) == 1


def test_real_rows_sum_to_one(dataset):
    X = kmer_frequencies(dataset.seqs)
    assert X.shape == (12, 64) and np.allclose(X.sum(axis=1), 1.0)


def test_csv_roundtrip(tmp_path, dataset):
    X = kmer_frequencies(dataset.seqs)
    path = tmp_path / "sub" / "f.csv"
    write_features_csv(dataset.labels, X, path)
    with path.open() as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["label", *KMERS]
    assert len(rows) == 13 and all(len(r) == 65 for r in rows)
    assert rows[1][0] == "Homo_sapiens"
    assert np.allclose([float(v) for v in rows[1][1:]], X[0], atol=1e-6)
