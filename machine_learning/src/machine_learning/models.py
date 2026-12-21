"""Random Forest, Logistic Regression and pseudo-labelling, on one split or on many."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from machine_learning.data import Dataset, split

HIDDEN_FRACTIONS = (0.3, 0.5)


def random_forest(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=200, random_state=seed)


def logistic_regression() -> Pipeline:
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, average="macro"))


@dataclass(frozen=True)
class Evaluation:
    """A fitted model and its scores on the test samples."""

    model: RandomForestClassifier | Pipeline
    y_true: np.ndarray
    y_pred: np.ndarray
    macro_f1: float
    report: str
    confusion: np.ndarray


def evaluate(model, ds: Dataset, train: np.ndarray, test: np.ndarray) -> Evaluation:
    model.fit(ds.X[train], ds.y[train])
    y_true, y_pred = ds.y[test], model.predict(ds.X[test])
    return Evaluation(
        model=model,
        y_true=y_true,
        y_pred=y_pred,
        macro_f1=macro_f1(y_true, y_pred),
        report=classification_report(
            y_true, y_pred, target_names=ds.classes, digits=3, zero_division=0
        ),
        confusion=confusion_matrix(y_true, y_pred),
    )


def gene_importance(
    rf: RandomForestClassifier, genes: tuple[str, ...]
) -> list[tuple[str, float]]:
    pairs = zip(genes, rf.feature_importances_.tolist())
    return sorted(pairs, key=lambda p: -p[1])


def hide_labels(
    train: np.ndarray, y: np.ndarray, fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Split ``train`` into (still labelled, label hidden), keeping class proportions."""
    labelled, hidden = train_test_split(
        train, test_size=fraction, stratify=y[train], random_state=seed
    )
    return labelled, hidden


@dataclass(frozen=True)
class PseudoResult:
    fraction: float
    n_labelled: int
    n_hidden: int
    baseline_f1: float
    pseudo_f1: float
    pseudo_accuracy: float


def pseudo_label(
    ds: Dataset, train: np.ndarray, test: np.ndarray, fraction: float, seed: int
) -> PseudoResult:
    """Fit on the labelled part, label the hidden part, refit on both; score on ``test``."""
    labelled, hidden = hide_labels(train, ds.y, fraction, seed)
    baseline = random_forest(seed)
    baseline.fit(ds.X[labelled], ds.y[labelled])
    guessed = baseline.predict(ds.X[hidden])
    retrained = random_forest(seed)
    retrained.fit(
        np.vstack([ds.X[labelled], ds.X[hidden]]),
        np.concatenate([ds.y[labelled], guessed]),
    )
    return PseudoResult(
        fraction=fraction,
        n_labelled=len(labelled),
        n_hidden=len(hidden),
        baseline_f1=macro_f1(ds.y[test], baseline.predict(ds.X[test])),
        pseudo_f1=macro_f1(ds.y[test], retrained.predict(ds.X[test])),
        # the hidden truth is used only here, to describe the pseudo-labels
        pseudo_accuracy=float((guessed == ds.y[hidden]).mean()),
    )


def _one_split(ds: Dataset, seed: int) -> dict[str, float]:
    train, test = split(ds.y, seed)
    row = {
        "seed": seed,
        "rf": evaluate(random_forest(seed), ds, train, test).macro_f1,
        "logreg": evaluate(logistic_regression(), ds, train, test).macro_f1,
    }
    for fraction in HIDDEN_FRACTIONS:
        p = pseudo_label(ds, train, test, fraction, seed)
        pct = round(100 * fraction)
        row[f"base_{pct}"] = p.baseline_f1
        row[f"pseudo_{pct}"] = p.pseudo_f1
        row[f"acc_{pct}"] = p.pseudo_accuracy
    return row


def repeated_splits(
    ds: Dataset, seeds: Iterable[int] = range(20)
) -> list[dict[str, float]]:
    """Every comparison on several train/test splits, one row per seed."""
    return Parallel(n_jobs=4)(delayed(_one_split)(ds, s) for s in seeds)
