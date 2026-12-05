# feature-selection-methods

Compare six common feature-selection methods on the same classifier and the same folds: variance ranking, ANOVA F, mutual information, chi-squared, L1 regularisation, and recursive feature elimination.

## What is here

- `featselect/compare.py` - `build_selectors(k)`, `cv_accuracy` (scaler -> selector -> logistic regression, stratified 5-fold), `evaluate_all`, `selected_indices`.
- `tests/test_compare.py` - every selector reduces to at most k, mutual information ranks informative features first, chi2 scores non-negative, table shape.
- `demo.py` - 30 features (6 informative, 4 redundant, 20 noise), k=8, accuracy and wall time per method.

## Run it

```
pip install scikit-learn numpy pytest
python3 -m pytest -q
python3 demo.py
```

## Real output (`python3 demo.py`, this machine)

```
data: 800 rows, 30 features, 6 informative (indices 0-5), 4 redundant, 20 noise
classifier: logistic regression, 5-fold stratified CV, features standardised

method          features    cv accuracy  fit+score (s)
all features          30     0.889 +/- 0.022          0.02
variance               8     0.661 +/- 0.127          0.02
f_classif              8     0.900 +/- 0.028          0.02
mutual_info            8     0.904 +/- 0.016          0.26
chi2                   8     0.882 +/- 0.016          0.03
l1                     8     0.901 +/- 0.025          0.03
rfe                    8     0.908 +/- 0.016          0.05

top-8 by mutual information: [0, 1, 3, 4, 6, 7, 9, 24]
informative features recovered: 4/6

feature sets chosen at k=8:
  f_classif    [0, 1, 3, 4, 6, 7, 9, 25]
  mutual_info  [0, 1, 3, 4, 6, 7, 9, 24]
  chi2         [0, 1, 3, 4, 6, 7, 9, 25]
  l1           [1, 4, 5, 7, 9, 10, 25, 27]
  rfe          [1, 2, 4, 5, 6, 7, 8, 9]

noise features (10-29) kept by RFE: 0/20
```

Tests: `6 passed in 0.88s`

## What the numbers say

- Dropping from 30 to 8 features does not cost accuracy: `all features` scores 0.889, RFE 0.908 and mutual information 0.904. Removing the 20 noise columns helps slightly and the spread shrinks (`+/- 0.022` down to `+/- 0.016`).
- Ranking by variance alone is the clear loser at 0.661 with the widest spread. On standardised features variance carries no information about the target, and the table shows it plainly.
- Supervised univariate filters (`f_classif`, `chi2`, mutual information) agree closely and pick almost the same eight columns. Mutual information costs 0.26 s against 0.02 s for the F-test because it estimates densities, which is worth knowing before putting it in a loop.
- `chi2` needs non-negative inputs, so it runs behind a `MinMaxScaler` here. That is a real constraint of the method, not a quirk of this code.
- Only 4 of the 6 informative features appear in the univariate top-8. The two missing ones (indices 2 and 5) are correlated with the redundant columns, so the univariate scores split their signal; RFE, which evaluates subsets, keeps both and ends with 0 noise features.

## Limits

- One synthetic data set, one classifier (logistic regression), one random seed for the folds. The ordering of the methods is not a general ranking; the point is the workflow and how to read the trade-offs.
- `n_features` counts features kept before fitting the classifier inside each fold; with RFE the count is fixed by `n_features_to_select`.
- No stability check (repeated CV, selection frequency across bootstrap samples), which is what you would need before trusting a feature list in production.
