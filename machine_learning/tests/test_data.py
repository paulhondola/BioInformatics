from collections import Counter

import numpy as np
import pytest

from machine_learning.data import GENES, TISSUES, load_dataset, split


def write(tmp_path, text):
    p = tmp_path / "m.csv"
    p.write_text(text)
    return p


def test_dataset_shape(ds):
    assert ds.X.shape == (480, 75)
    assert ds.genes == GENES and len(set(GENES)) == 75
    assert Counter(ds.labels) == {t: 80 for t in TISSUES}
    assert ds.X.min() >= 0
    assert [ds.classes[i] for i in ds.y] == list(ds.labels)


def test_log_transform(tmp_path):
    d = load_dataset(write(tmp_path, "A,Label\n0,x\n3,y\n"))
    assert d.X.ravel().tolist() == [0.0, 2.0]


@pytest.mark.parametrize("value", ["", "abc", "nan", "inf", "-1"])
def test_loader_rejects_bad_value(tmp_path, value):
    with pytest.raises(ValueError, match="line 2"):
        load_dataset(write(tmp_path, f"A,Label\n{value},x\n1,y\n"))


def test_loader_rejects_ragged_row(tmp_path):
    with pytest.raises(ValueError, match="line 3"):
        load_dataset(write(tmp_path, "A,B,Label\n1,2,x\n1,y\n"))


def test_loader_needs_label_last(tmp_path):
    with pytest.raises(ValueError, match="Label"):
        load_dataset(write(tmp_path, "Label,A\nx,1\n"))


def test_loader_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "none.csv")


def test_split_is_stratified_and_disjoint(ds):
    train, test = split(ds.y)
    assert (len(train), len(test)) == (360, 120)
    assert not set(train) & set(test)
    assert np.bincount(ds.y[test]).tolist() == [20] * 6
    assert np.array_equal(test, split(ds.y)[1])
