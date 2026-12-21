from dataclasses import replace

import numpy as np
import pytest

from machine_learning import models
from machine_learning.data import split


@pytest.fixture(scope="module")
def parts(ds):
    return split(ds.y)


def test_hide_labels_partitions_train(ds, parts):
    train, _ = parts
    labelled, hidden = models.hide_labels(train, ds.y, 0.5, 0)
    assert sorted([*labelled, *hidden]) == sorted(train)
    assert np.bincount(ds.y[labelled]).tolist() == [30] * 6


def test_pseudo_label_ignores_hidden_truth(ds, parts, monkeypatch):
    train, test = parts
    labelled, hidden = models.hide_labels(train, ds.y, 0.5, 0)
    monkeypatch.setattr(models, "hide_labels", lambda *a: (labelled, hidden))
    wrong = ds.y.copy()
    wrong[hidden] = (wrong[hidden] + 1) % 6
    a = models.pseudo_label(ds, train, test, 0.5, 0)
    b = models.pseudo_label(replace(ds, y=wrong), train, test, 0.5, 0)
    assert (a.baseline_f1, a.pseudo_f1) == (b.baseline_f1, b.pseudo_f1)
    assert a.pseudo_accuracy > 0.5 > b.pseudo_accuracy
    assert (a.n_labelled, a.n_hidden) == (180, 180)


def test_pseudo_label_never_fits_test_samples(ds, parts, monkeypatch):
    train, test = parts
    fitted = []
    real = models.random_forest

    def recording(seed):
        rf = real(seed)
        fit = rf.fit
        rf.fit = lambda X, y: fitted.append(X) or fit(X, y)
        return rf

    monkeypatch.setattr(models, "random_forest", recording)
    models.pseudo_label(ds, train, test, 0.3, 0)
    assert [len(X) for X in fitted] == [252, 360]
    held_out = {row.tobytes() for row in ds.X[test]}
    assert not any(row.tobytes() in held_out for X in fitted for row in X)


def test_logreg_scaler_fitted_on_train_only(ds, parts):
    train, test = parts
    ev = models.evaluate(models.logistic_regression(), ds, train, test)
    assert np.allclose(ev.model[0].mean_, ds.X[train].mean(0))


def test_evaluate_scores_test_set(ds, parts):
    ev = models.evaluate(models.random_forest(42), ds, *parts)
    assert ev.confusion.sum(1).tolist() == [20] * 6
    assert np.trace(ev.confusion) == (ev.y_true == ev.y_pred).sum()
    assert 0.8 < ev.macro_f1 <= 1
    assert all(c in ev.report for c in ds.classes)


def test_constant_gene_is_finite(ds, parts):
    train, test = parts
    X = ds.X.copy()
    X[:, 0] = 0
    lr = models.logistic_regression().fit(X[train], ds.y[train])
    assert np.isfinite(lr.predict_proba(X[test])).all()


def test_importance_sorted_and_complete(ds, parts):
    rf = models.random_forest(42).fit(ds.X[parts[0]], ds.y[parts[0]])
    imp = models.gene_importance(rf, ds.genes)
    values = [v for _, v in imp]
    assert {g for g, _ in imp} == set(ds.genes) and len(imp) == 75
    assert values == sorted(values, reverse=True)
    assert sum(values) == pytest.approx(1)


def test_repeated_splits_deterministic(ds):
    rows = models.repeated_splits(ds, seeds=(0, 1))
    assert rows == models.repeated_splits(ds, seeds=(0, 1))
    assert [r["seed"] for r in rows] == [0, 1]
    assert list(rows[0]) == [
        "seed",
        "rf",
        "logreg",
        "base_30",
        "pseudo_30",
        "acc_30",
        "base_50",
        "pseudo_50",
        "acc_50",
    ]
