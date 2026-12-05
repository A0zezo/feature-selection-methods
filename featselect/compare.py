"""Compare common feature-selection methods on the same classifier and folds.

Notes on the two selectors that need care:
- chi2 only accepts non-negative features, so it runs behind a MinMaxScaler.
- a plain VarianceThreshold does not pick a feature count (it drops only
  near-constant columns), so "variance" here ranks by variance and keeps k.
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import (
    RFE,
    SelectFromModel,
    SelectKBest,
    chi2,
    f_classif,
    mutual_info_classif,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def variance_scores(X, y=None):
    return np.asarray(X).var(axis=0)


class PassthroughSelector(BaseEstimator, TransformerMixin):
    """Keeps every feature; used as the 'no selection' baseline."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray(X)


def build_selectors(k: int, seed: int = 0) -> dict:
    """Selector objects keyed by method name. `k` is the target feature count."""
    return {
        "variance": SelectKBest(variance_scores, k=k),
        "f_classif": SelectKBest(f_classif, k=k),
        "mutual_info": SelectKBest(
            lambda X, y: mutual_info_classif(X, y, random_state=seed), k=k
        ),
        "chi2": Pipeline([
            ("minmax", MinMaxScaler()),
            ("select", SelectKBest(chi2, k=k)),
        ]),
        "l1": SelectFromModel(
            LogisticRegression(penalty="l1", solver="liblinear", C=0.2, max_iter=2000),
            threshold=-np.inf,
            max_features=k,
        ),
        "rfe": RFE(LogisticRegression(max_iter=2000), n_features_to_select=k, step=0.2),
    }


def _support(selector, n_features: int) -> np.ndarray:
    """Boolean mask of kept features, for plain selectors and pipelines."""
    if isinstance(selector, Pipeline):
        return _support(selector.steps[-1][1], n_features)
    return np.asarray(selector.get_support())


def cv_accuracy(X, y, selector, folds: int = 5, seed: int = 0):
    """Mean and std CV accuracy for scaler -> selector -> logistic regression."""
    pipe = Pipeline([
        ("scale", StandardScaler()),
        ("select", selector),
        ("clf", LogisticRegression(max_iter=2000)),
    ])
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
    return float(scores.mean()), float(scores.std()), pipe


def evaluate_all(X, y, k: int, seed: int = 0) -> list[dict]:
    """One row per method: features kept, CV accuracy, wall time."""
    Xs = StandardScaler().fit_transform(X)
    rows = []
    t0 = time.perf_counter()
    mean, std, _ = cv_accuracy(X, y, PassthroughSelector(), seed=seed)
    rows.append({"method": "all features", "n_features": X.shape[1],
                 "acc": mean, "std": std, "seconds": time.perf_counter() - t0})
    for name, sel in build_selectors(k, seed=seed).items():
        t0 = time.perf_counter()
        mean, std, _ = cv_accuracy(X, y, sel, seed=seed)
        secs = time.perf_counter() - t0
        sel.fit(Xs, y)
        n_sel = int(_support(sel, X.shape[1]).sum())
        rows.append({"method": name, "n_features": n_sel,
                     "acc": mean, "std": std, "seconds": secs})
    return rows


def selected_indices(X, y, method: str, k: int, seed: int = 0) -> np.ndarray:
    """Feature indices a method keeps, fitted on the full (standardised) data."""
    if method == "all":
        return np.arange(X.shape[1])
    sel = build_selectors(k, seed=seed)[method]
    sel.fit(StandardScaler().fit_transform(X), y)
    return np.where(_support(sel, X.shape[1]))[0]
