"""The predictions of AnDE do not depend on the units of the continuous
attributes when the bins of the super-parents count as densities."""

# Authors: scikit-bayes developers
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import logsumexp
from scipy.stats import norm
from sklearn.datasets import load_breast_cancer, load_iris

from skbn import AnDE, GaussianALR, WeightedAnDE

MODELS = [
    AnDE(),
    AnDE(n_dependence=2),
    AnDE(strategy="mdlp"),
    AnDE(strategy="kmeans", n_bins=3),
    AnDE(unseen_state="backoff", n_dependence=2, n_bins=8),
    AnDE(min_parent_count=20),
    AnDE(var_prior_weight=0.0),
    WeightedAnDE(weight_level=1),
    WeightedAnDE(weight_level=3, modular=True),
    WeightedAnDE(weight_level=4),
    WeightedAnDE(weight_scope="factor", weight_level=3),
    WeightedAnDE(weight_scope="factor", mean="geometric", weight_level=3),
]


def _mixed_data(seed=0, n=400, missing=False):
    """Two discrete and three continuous attributes, and three classes."""
    rng = np.random.RandomState(seed)
    y = rng.randint(0, 3, n)
    discrete = (rng.randint(0, 3, (n, 2)) + y[:, None] * (rng.rand(n, 2) < 0.4)) % 3
    continuous = rng.normal(size=(n, 3)) + 0.7 * np.c_[y, y == 1, y == 2]
    continuous[:, 2] += 0.5 * continuous[:, 0]
    X = np.c_[discrete, continuous]
    if missing:
        X[rng.rand(*X.shape) < 0.1] = np.nan
    return X, y


@pytest.mark.parametrize("model", MODELS, ids=str)
@pytest.mark.parametrize("missing", [False, True])
def test_predictions_do_not_depend_on_the_units(model, missing):
    X, y = _mixed_data(missing=missing)
    train, test = np.arange(300), np.arange(300, 400)
    # Powers of two (exact products), from kilometres to millimetres and beyond
    factor = np.array([1, 1, 2.0**20, 2.0**-10, 32.0])
    shift = np.array([0, 0, 2.0**20, 0, -64.0])
    assert model.continuous_parents == "density"
    expected = model.fit(X[train], y[train]).predict_proba(X[test])
    Z = X * factor + shift
    proba = model.fit(Z[train], y[train]).predict_proba(Z[test])
    assert_allclose(proba, expected, atol=1e-4)


def test_probability_of_the_bins_depends_on_the_units():
    # What the documentation says of the model of HAODE
    X, y = _mixed_data()
    clf = AnDE(continuous_parents="probability")
    expected = clf.fit(X, y).predict(X)
    assert (clf.fit(X * 100, y).predict(X * 100) != expected).any()


@pytest.mark.parametrize("n_dependence", [1, 2])
def test_components_are_densities_of_all_the_attributes(n_dependence):
    """The pool equals the mean of P(y, bin) / width times the Gaussian and
    discrete conditionals of the children, computed by hand."""
    X, y = _mixed_data()
    X_train, X_test, y_train = X[:300], X[300:], y[:300]
    clf = AnDE(n_dependence=n_dependence, continuous_parents="density", n_bins=3)
    clf.fit(X_train, y_train)
    gauss = clf.feature_types_["gaussian"]
    assert gauss == [2, 3, 4]
    sd, pooled = X_train.std(axis=0), X_train.var(axis=0)

    def code(A, j):
        return np.digitize(A[:, j], clf.cut_points_[j]) if j in gauss else A[:, j]

    scores = np.zeros((len(X_test), 3, len(clf.ensemble_)))
    active = np.zeros((len(X_test), len(clf.ensemble_)), dtype=bool)
    for m, info in enumerate(clf.ensemble_):
        parents = info["parent_indices"]
        n_combos = np.prod([3 for _ in parents])
        for r, x in enumerate(X_test):
            rows = np.ones(len(X_train), dtype=bool)
            log_width = 0.0
            for j in parents:
                b = code(x[None], j)[0]
                rows &= code(X_train, j) == b
                if j in gauss:
                    column = X_train[:, j]
                    edges = np.r_[column.min(), clf.cut_points_[j], column.max()]
                    log_width += np.log(edges[int(b) + 1] - edges[int(b)])
            active[r, m] = rows.any()
            for c in range(3):
                state = rows & (y_train == c)
                n = state.sum()
                total = np.log((n + 1) / (len(X_train) + 3 * n_combos)) - log_width
                for j in info["child_indices"]:
                    values = X_train[state, j]
                    if j not in gauss:
                        total += np.log(((values == x[j]).sum() + 1) / (n + 3))
                        continue
                    mean = values.mean() if n else X_train[:, j].mean()
                    var = values.var() if n else pooled[j]
                    var = (n * var + pooled[j]) / (n + 1)
                    total += norm.logpdf(x[j], mean, np.sqrt(var))
                scores[r, c, m] = total
    assert (sd > 0).all()
    assert active.any(axis=1).all()
    pool = logsumexp(scores + np.where(active, 0, -np.inf)[:, None], axis=2)
    expected = np.exp(pool - logsumexp(pool, axis=1, keepdims=True))
    assert_allclose(clf.predict_proba(X_test), expected, atol=1e-6)


def test_density_changes_nothing_without_gaussian_children():
    X, y = _mixed_data()
    discrete = X[:, :2]
    for A, params in ((discrete, {}), (X, {"continuous_children": "discretized"})):
        haode = AnDE(continuous_parents="probability", **params)
        expected = haode.fit(A, y).predict_proba(A)
        proba = AnDE(continuous_parents="density", **params).fit(A, y).predict_proba(A)
        assert_array_equal(proba, expected)


def test_density_keeps_the_geometric_mean():
    X, y = _mixed_data()
    haode = AnDE(mean="geometric", continuous_parents="probability")
    expected = haode.fit(X, y).predict_proba(X)
    clf = AnDE(mean="geometric", continuous_parents="density").fit(X, y)
    assert_allclose(clf.predict_proba(X), expected, atol=1e-6)


def test_density_with_sample_weights_is_that_of_repeated_rows():
    X, y = _mixed_data(n=150)
    weight = np.random.RandomState(1).randint(0, 3, len(X))
    clf = AnDE(continuous_parents="density", strategy="quantile")
    weighted = clf.fit(X, y, sample_weight=weight).predict_proba(X)
    repeated = clf.fit(np.repeat(X, weight, axis=0), np.repeat(y, weight))
    assert_allclose(weighted, repeated.predict_proba(X), atol=1e-8)


@pytest.mark.parametrize("n_dependence", [1, 2])
def test_density_with_more_discrete_values_than_bins(n_dependence):
    # The same data with the values of the discrete attribute in another order
    X, y = _mixed_data()
    rng = np.random.RandomState(3)
    X[:, 0] = rng.randint(0, 40, len(X))
    Z = X.copy()
    Z[:, 0] = rng.permutation(40)[X[:, 0].astype(int)]
    clf = AnDE(n_dependence=n_dependence, categorical_features=[0, 1], n_bins=3)
    expected = clf.fit(X, y).predict_proba(X)
    assert_allclose(clf.fit(Z, y).predict_proba(Z), expected, atol=1e-10)


def test_density_with_constant_and_point_mass_attributes():
    X, y = _mixed_data()
    X[:, 2] = 5.0
    X[: len(X) // 2, 3] = 0.0
    clf = AnDE(
        gaussian_features=[2, 3, 4], continuous_parents="density", strategy="mdlp"
    )
    assert np.isfinite(clf.fit(X, y).predict_log_proba(X)).all()


def test_density_improves_the_log_loss_on_breast_cancer():
    X, y = load_breast_cancer(return_X_y=True)
    train, test = np.arange(len(X)) % 2 == 0, np.arange(len(X)) % 2 == 1

    def log_loss(clf):
        log_proba = clf.fit(X[train], y[train]).predict_log_proba(X[test])
        return -log_proba[np.arange(test.sum()), y[test]].mean()

    haode = AnDE(continuous_parents="probability")
    assert log_loss(AnDE()) < 0.8 * log_loss(haode)


def test_gaussian_alr_has_no_such_parameter():
    assert "continuous_parents" not in GaussianALR().get_params()


@pytest.mark.parametrize("strategy", ["quantile", "kmeans", "uniform", "mdlp"])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("scale", [1e-30, 1e-9, 1e12])
def test_the_bins_do_not_depend_on_very_large_units(strategy, weighted, scale):
    X, y = load_iris(return_X_y=True)
    weight = np.linspace(0.5, 1.5, len(y)) if weighted else None
    model = AnDE(strategy=strategy)
    expected = model.fit(X, y, sample_weight=weight).predict_proba(X)
    X_units = X * [scale, 1, scale, 1]
    proba = model.fit(X_units, y, sample_weight=weight).predict_proba(X_units)
    assert_allclose(proba, expected, atol=1e-9)
