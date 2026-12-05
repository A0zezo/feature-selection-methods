import numpy as np
from sklearn.datasets import make_classification
from sklearn.feature_selection import mutual_info_classif

from featselect.compare import evaluate_all, selected_indices

X, y = make_classification(
    n_samples=800, n_features=30, n_informative=6, n_redundant=4, n_repeated=0,
    shuffle=False, class_sep=1.0, flip_y=0.05, random_state=0,
)
print(f"data: {X.shape[0]} rows, {X.shape[1]} features, 6 informative (indices 0-5), 4 redundant, 20 noise")
print("classifier: logistic regression, 5-fold stratified CV, features standardised\n")

rows = evaluate_all(X, y, k=8)
print(f"{'method':<14} {'features':>9} {'cv accuracy':>14} {'fit+score (s)':>14}")
for r in rows:
    print(f"{r['method']:<14} {r['n_features']:>9} {r['acc']:>9.3f} +/- {r['std']:.3f} {r['seconds']:>13.2f}")

mi = mutual_info_classif(X, y, random_state=0)
top = np.argsort(-mi)[:8]
print(f"\ntop-8 by mutual information: {sorted(top.tolist())}")
print(f"informative features recovered: {len(set(top.tolist()) & set(range(6)))}/6")

print("\nfeature sets chosen at k=8:")
for method in ("f_classif", "mutual_info", "chi2", "l1", "rfe"):
    idx = selected_indices(X, y, method, k=8)
    print(f"  {method:<12} {sorted(idx.tolist())}")

noise_only = [i for i in range(10, 30)]
print(f"\nnoise features (10-29) kept by RFE: {len(set(selected_indices(X, y, 'rfe', 8).tolist()) & set(noise_only))}/20")
