import numpy as np
from sklearn.datasets import make_classification
from sklearn.feature_selection import chi2, mutual_info_classif

from featselect.compare import build_selectors, cv_accuracy, evaluate_all, selected_indices


def make(seed=0):
    return make_classification(n_samples=400, n_features=20, n_informative=4,
                               n_redundant=0, n_repeated=0, shuffle=False,
                               class_sep=1.5, flip_y=0.02, random_state=seed)


def test_selectors_reduce_to_k():
    X, y = make()
    for name, sel in build_selectors(6).items():
        sel.fit(X, y)
        kept = sel.transform(X[:5]).shape[1]
        assert 1 <= kept <= 6, f"{name} kept {kept}"


def test_mutual_info_ranks_informative_features_first():
    X, y = make()
    mi = mutual_info_classif(X, y, random_state=0)
    top4 = set(np.argsort(-mi)[:4].tolist())
    assert len(top4 & set(range(4))) >= 3


def test_chi2_scores_are_non_negative():
    X, y = make()
    s, _ = chi2(np.abs(X), y)
    assert np.all(s >= 0)


def test_evaluate_all_shape_and_accuracy():
    X, y = make()
    rows = evaluate_all(X, y, k=6)
    assert len(rows) == 7
    for r in rows:
        assert 0.5 <= r["acc"] <= 1.0
    assert rows[0]["n_features"] == 20


def test_cv_accuracy_passthrough():
    X, y = make()
    mean, std, _ = cv_accuracy(X, y, "passthrough")
    assert 0.5 < mean < 1.0 and std >= 0


def test_selected_indices_are_valid():
    X, y = make()
    for method in ("variance", "f_classif", "chi2", "l1", "rfe"):
        idx = selected_indices(X, y, method, k=6)
        assert len(idx) >= 1 and idx.max() < X.shape[1]
