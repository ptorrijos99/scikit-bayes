"""The rules that set the weights of the components of AnDE, against their
definitions, and the mean of the posteriors of the components."""

# Authors: scikit-bayes developers
# SPDX-License-Identifier: BSD-3-Clause

import copy
import pickle
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import logsumexp
from sklearn.datasets import load_iris

import skbn._spnde
import skbn.weight_rules
from skbn import AnDE, RuleWeightedAnDE, WeightedAnDE
from skbn._kernels import DISCRETE, gaussian_log_norms

RULES = ("map", "mutual_info", "kl", "compression")


def _data(kind, seed=0, n=90, missing=False):
    """Training data with two or three classes: discrete, continuous or both,
    with states that a single sample has."""
    rng = np.random.RandomState(seed)
    y = np.concatenate([[0, 1, 2], rng.randint(0, 3, n - 3)])
    discrete = rng.randint(0, 4, (n, 3)) + y[:, None] * (rng.rand(n, 3) < 0.4)
    continuous = rng.normal(size=(n, 3)) * [1, 30, 0.1] + 0.8 * y[:, None]
    X = {
        "discrete": discrete.astype(float),
        "continuous": continuous,
        "mixed": np.c_[discrete[:, :2], continuous[:, :2], discrete[:, 2] > 2],
    }[kind]
    if missing:
        X[rng.rand(*X.shape) < 0.1] = np.nan
    options = {
        "discrete": {"categorical_features": [0, 1, 2]},
        "continuous": {},
        "mixed": {"categorical_features": [0, 1], "bernoulli_features": [4]},
    }[kind]
    return X, y, options


def _refit_without(model, X, y, i, sw, monkeypatch):
    """Joints and activity of the components for sample ``i`` when ``model``
    is fitted without it (or without one unit of its weight), except for the
    cut-points and the pooled moments."""
    w = np.ones(len(y)) if sw is None else sw.copy()
    w[i] -= min(w[i], 1.0)
    keep = w > 0
    ref = copy.copy(model)
    codes = ref._value_codes(X)
    parents, unseen = ref._encoder.transform(X)
    parents = np.where(unseen, -1, parents)
    kind, voff, gidx, cards = ref._layout()
    gauss = ref.backoff_.feature_types_["gaussian"]
    pooled = skbn._spnde._weighted_moments(X[:, gauss], sw)

    # The class-level model, by its definition
    C, alpha, nu = len(ref.classes_), ref.alpha, ref.var_prior_weight
    root = np.zeros(C)
    disc = np.zeros((C, cards.sum()))
    mean, var = np.zeros((C, len(gauss))), np.zeros((C, len(gauss)))
    epsilon = ref.backoff_.estimators_["gaussian"].epsilon_ if gauss else 0.0
    epsilon = np.broadcast_to(epsilon, len(gauss))
    for c in range(C):
        for j in np.flatnonzero(kind == DISCRETE):
            own = keep & (y == c) & (codes[:, j] >= 0)
            count = np.bincount(codes[own, j], weights=w[own], minlength=cards[j])
            disc[c, voff[j] : voff[j] + cards[j]] = np.log(
                (count + alpha) / (count.sum() + alpha * cards[j])
            )
        for j in gauss:
            own, g = keep & (y == c) & ~np.isnan(X[:, j]), gidx[j]
            size, mean[c, g], v = 0.0, pooled[0][g], pooled[1][g]
            if own.any():
                size = w[own].sum()
                mean[c, g] = np.average(X[own, j], weights=w[own])
                v = np.average((X[own, j] - mean[c, g]) ** 2, weights=w[own])
            var[c, g] = v + epsilon[g]
            if nu:
                shrunk = size * var[c, g] + nu * (pooled[1][g] + epsilon[g])
                var[c, g] = shrunk / (size + nu)
    ref._backoff_tables = lambda *args: (root, disc, mean, var, gaussian_log_norms(var))

    with monkeypatch.context() as patch:
        patch.setattr(skbn._spnde, "_weighted_moments", lambda *args: pooled)
        ref._fit_components(
            X[keep],
            y[keep],
            parents[keep],
            codes[keep],
            sample_weight=None if sw is None else w[keep],
        )
    scores, _, active, _ = ref._jll_per_model(X[i : i + 1])
    return scores[0], active[0]


def _reference_tables(model, X, y, sw, monkeypatch):
    """Joint of the true class and total of every component, in logarithms
    and shape (n, n_models), with every sample left out."""
    true, both = np.full((2, len(y), len(model.ensemble_)), -np.inf)
    for i in range(len(y)):
        scores, active = _refit_without(model, X, y, i, sw, monkeypatch)
        true[i, active] = scores[y[i], active]
        both[i, active] = logsumexp(scores, axis=0)[active]
    return true, both


def _by_row(log_table):
    """The table divided by the largest value of every row."""
    peak = log_table.max(axis=1, keepdims=True)
    return np.exp(log_table - np.where(np.isfinite(peak), peak, 0.0))


CASES = [
    ("discrete", {}, False, None),
    ("discrete", {"unseen_state": "backoff"}, False, None),
    ("discrete", {"n_dependence": 2, "alpha": 0.3}, False, None),
    ("discrete", {"unseen_state": "backoff", "n_dependence": 2}, True, "counts"),
    ("discrete", {"min_parent_count": 12}, False, None),
    ("continuous", {}, False, None),
    ("continuous", {"var_prior_weight": 0.0}, False, None),
    ("continuous", {"continuous_parents": "probability"}, True, None),
    ("continuous", {"unseen_state": "backoff", "n_dependence": 2}, False, None),
    ("continuous", {"continuous_children": "discretized"}, False, None),
    ("mixed", {}, False, None),
    ("mixed", {"unseen_state": "backoff"}, True, "real"),
    ("mixed", {"n_dependence": 2, "n_bins": 3}, True, "counts"),
    (
        "mixed",
        {"continuous_parents": "probability", "unseen_state": "backoff"},
        False,
        "real",
    ),
]


@pytest.mark.parametrize("kind, options, missing, weights", CASES, ids=str)
def test_leave_one_out_is_a_fit_without_each_sample(
    kind, options, missing, weights, monkeypatch
):
    X, y, types = _data(kind, missing=missing)
    rng = np.random.RandomState(1)
    sw = None
    if weights is not None:
        sw = rng.randint(1, 4, len(y)).astype(float)
        if weights == "real":
            sw = rng.uniform(0.2, 2.5, len(y))
    model = RuleWeightedAnDE(**types, **options).fit(X, y, sample_weight=sw)
    if options.get("continuous_children") == "discretized":
        assert not model.feature_types_["gaussian"]
    true, both = _reference_tables(model, X, y, sw, monkeypatch)

    joints = model._leave_one_out(X, y, sw)
    assert_allclose(joints[0], _by_row(true), rtol=1e-5, atol=1e-30)
    assert_allclose(joints[1], _by_row(both), rtol=1e-5, atol=1e-30)

    model.average = "posterior"
    posteriors = model._leave_one_out(X, y, sw)
    active = np.isfinite(both)
    with np.errstate(invalid="ignore"):
        expected = np.where(active, true - both, -np.inf)
    assert_allclose(posteriors[0], _by_row(expected), rtol=1e-5, atol=1e-30)
    assert_array_equal(posteriors[2], active)

    # Neither the size of the blocks nor the threads change the result
    monkeypatch.setattr(skbn.weight_rules, "_BLOCK_VALUES", 2 * len(y))
    monkeypatch.setattr(skbn._core, "_CHUNK_ELEMENTS", 500)
    model.n_jobs = 2
    assert_allclose(model._leave_one_out(X, y, sw)[0], posteriors[0], rtol=1e-5)


@pytest.mark.parametrize("kind", ["discrete", "mixed"])
def test_maplmd_is_the_solution_of_em(kind, monkeypatch):
    X, y, types = _data(kind)
    model = RuleWeightedAnDE(average="posterior", **types).fit(X, y)
    true, both = _reference_tables(model, X, y, None, monkeypatch)
    assert np.isfinite(both).all()
    likelihood = np.exp(true - both)
    w = np.full(true.shape[1], 1 / true.shape[1])
    for _ in range(20000):
        shares = likelihood * w
        w = (shares / shares.sum(axis=1, keepdims=True)).sum(axis=0) + 1
        w /= w.sum()
    assert_allclose(model.learned_weights_[:-1], w, atol=1e-5)
    assert model.n_iter_ > 0


@pytest.mark.parametrize("kind", ["discrete", "mixed"])
def test_maplmg_is_a_maximum(kind, monkeypatch):
    X, y, types = _data(kind)
    model = RuleWeightedAnDE(**types).fit(X, y)
    true, both = _reference_tables(model, X, y, None, monkeypatch)

    def objective(w):
        w = w / w.sum()
        fit = logsumexp(true, axis=1, b=w) - logsumexp(both, axis=1, b=w)
        return fit[np.isfinite(both).any(axis=1)].sum() + np.log(w).sum()

    w = model.learned_weights_[:-1]
    assert_allclose(w.sum(), 1.0)
    rng = np.random.RandomState(0)
    best = objective(w)
    assert best >= max(map(objective, rng.dirichlet(np.ones(len(w)), 1000)))
    near = w * np.exp(1e-2 * rng.normal(size=(300, len(w))))
    assert best >= max(map(objective, near))


def test_closed_form_weights_by_hand():
    # The first attribute is the class and the second one is constant
    X, y = np.array([[0, 0], [0, 0], [1, 0], [1, 0]]), np.array([0, 0, 1, 1])

    def weights(rule):
        clf = RuleWeightedAnDE(
            rule=rule, categorical_features=[0, 1], unseen_state="backoff"
        )
        return clf.fit(X, y).learned_weights_[:-1]

    assert_allclose(weights("mutual_info"), [np.log(2), 0])
    assert_allclose(weights("kl"), [np.log(2), np.log(2), 0])
    # Component 0: P(y | x) = 3/4, and so does component 1, whose child is the
    # first attribute with the smoothing of the class-level estimate
    null = 4 * np.log(0.5) + np.log(0.01)
    w = 1 - (4 * np.log(0.75) + np.log(0.99 / 2)) / null
    assert_allclose(weights("compression"), [w, w])


@pytest.mark.parametrize("n_dependence", [1, 2])
@pytest.mark.parametrize("missing", [False, True])
def test_closed_form_weights_by_definition(n_dependence, missing):
    X, y, types = _data("mixed", n=200, missing=missing)
    fitted = {
        rule: RuleWeightedAnDE(n_dependence, rule=rule, n_bins=3, **types).fit(X, y)
        for rule in ("mutual_info", "kl")
    }
    model = fitted["kl"]
    codes, unseen = model._encoder.transform(X)
    prior = np.bincount(y) / len(y)
    mutual_info, divergence = [], []
    for info in model.ensemble_:
        parents = list(info["parent_indices"])
        known = ~unseen[:, parents].any(axis=1)
        total = 0.0
        for value in np.unique(codes[known][:, parents], axis=0):
            own = known & (codes[:, parents] == value).all(axis=1)
            p = np.bincount(y[own], minlength=3) / own.sum()
            terms = [a * np.log(a / b) for a, b in zip(p, prior) if a > 0]
            divergence.append(max(sum(terms), 0))
            total += own.sum() / known.sum() * divergence[-1]
        mutual_info.append(total)
    assert_allclose(model.learned_weights_[:-1], divergence, atol=1e-12)
    assert_allclose(
        fitted["mutual_info"].learned_weights_[:-1], mutual_info, atol=1e-12
    )


@pytest.mark.parametrize("n_dependence", [1, 2])
@pytest.mark.parametrize("kind", ["discrete", "mixed"])
@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("pool", ["joint", "posterior", "geometric"])
def test_prediction_by_definition(rule, pool, kind, n_dependence):
    if rule == "map" and pool == "geometric":
        pytest.skip("Not defined")
    X, y, types = _data(kind)
    test = np.vstack([_data(kind, seed=1)[0][:40], _data(kind, 2, missing=True)[0]])
    test[0, 0] = 99.0  # A category never seen
    how = {"mean": pool} if pool == "geometric" else {"average": pool}
    clf = RuleWeightedAnDE(n_dependence, rule=rule, **how, **types).fit(X, y)
    ref = AnDE(n_dependence, mean="geometric", **types).fit(X, y)
    scores, codes, active, naive = ref._jll_per_model(test)
    keys = ref._parent_keys(codes)
    table = [clf._term_key_slice(m, 0) for m in range(len(clf.ensemble_))]
    if pool == "posterior":
        scores = scores - logsumexp(scores, axis=1, keepdims=True)
    expected = np.empty((len(test), 3))
    for i in range(len(test)):
        own = np.flatnonzero(active[i])
        if not len(own):
            expected[i] = naive[i]
            continue
        w = np.array(
            [
                table[m][1][list(table[m][0]).index(keys[i, m]) if rule == "kl" else 0]
                for m in own
            ]
        ).ravel()
        if pool == "geometric":
            expected[i] = scores[i][:, own] @ w / len(own)
        else:
            w = w if w.any() else np.ones(len(w))
            expected[i] = logsumexp(scores[i][:, own], axis=1, b=w)
    expected -= logsumexp(expected, axis=1, keepdims=True)
    assert_allclose(clf.predict_proba(test), np.exp(expected), atol=1e-10)


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("average", ["joint", "posterior"])
def test_a_weight_of_two_repeats_the_sample(rule, average):
    X, y, types = _data("mixed", missing=True)
    times = np.random.RandomState(0).randint(0, 4, len(y))
    clf = RuleWeightedAnDE(rule=rule, average=average, **types)
    weighted = clf.fit(X, y, sample_weight=times).predict_proba(X)
    repeated = clf.fit(np.repeat(X, times, axis=0), np.repeat(y, times))
    assert_allclose(weighted, repeated.predict_proba(X), atol=1e-5)


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("average", ["joint", "posterior"])
def test_units_and_threads_do_not_matter(rule, average):
    X, y, _ = _data("continuous", n=300)
    clf = RuleWeightedAnDE(rule=rule, average=average)
    expected = clf.fit(X, y).predict_proba(X)
    Z = X * [2.0**10, 1, 2.0**-10]
    assert_allclose(clf.fit(Z, y).predict_proba(Z), expected, atol=1e-5)
    clf.set_params(n_jobs=2)
    assert_array_equal(clf.fit(X, y).predict_proba(X), expected)


@pytest.mark.parametrize("average", ["joint", "posterior"])
def test_without_smoothing(average):
    # Some samples have probability zero without their own counts
    X, y, types = _data("discrete")
    clf = RuleWeightedAnDE(average=average, alpha=0.0, **types).fit(X, y)
    assert np.isfinite(clf.learned_weights_).all()
    assert np.isfinite(clf.predict_proba(X)).all()


def test_map_is_not_defined_for_the_geometric_mean():
    X, y, types = _data("discrete")
    with pytest.raises(ValueError, match="geometric"):
        RuleWeightedAnDE(mean="geometric", **types).fit(X, y)


@pytest.mark.parametrize("rule", RULES)
def test_a_single_component_is_the_model_without_weights(rule):
    X, y, types = _data("mixed")
    for n in (0, X.shape[1]):
        clf = RuleWeightedAnDE(n, rule=rule, **types).fit(X, y)
        if rule != "kl" or n == 0:
            ref = AnDE(n, **types).fit(X, y)
            assert_allclose(clf.predict_proba(X), ref.predict_proba(X), atol=1e-12)


def test_weight_table():
    X, y, types = _data("discrete")
    clf = RuleWeightedAnDE(rule="kl", **types).fit(X, y)
    table = clf.weight_table()
    assert_allclose(table.weights.ravel(), clf.learned_weights_[:-1])
    assert_array_equal(table.parent_values[:4].astype(float), np.unique(X[:, 0])[:4])


@pytest.mark.parametrize("kind", ["discrete", "continuous", "mixed"])
@pytest.mark.parametrize("n_dependence", [1, 2])
def test_mean_of_the_posteriors(kind, n_dependence):
    X, y, types = _data(kind)
    test = np.vstack([X, _data(kind, seed=3, missing=True)[0]])
    if kind == "discrete":
        test[0] = 99.0  # No component takes part
    clf = AnDE(n_dependence, average="posterior", **types).fit(X, y)
    assert clf._uses_joint_counts() == (kind == "discrete")
    scores, _, active, naive = (
        WeightedAnDE(n_dependence, max_iter=1, **types).fit(X, y)._jll_per_model(test)
    )
    posterior = np.exp(scores - logsumexp(scores, axis=1, keepdims=True))
    expected = np.where(active[:, None], posterior, 0.0).sum(axis=2)
    naive = np.exp(naive - logsumexp(naive, axis=1, keepdims=True))
    expected = np.where(active.any(axis=1)[:, None], expected, naive)
    expected /= expected.sum(axis=1, keepdims=True)
    assert_allclose(clf.predict_proba(test), expected, atol=1e-10)
    if kind == "discrete":
        assert not active[0].any()

    geometric = AnDE(n_dependence, mean="geometric", **types).fit(X, y)
    both = AnDE(n_dependence, mean="geometric", average="posterior", **types)
    assert_array_equal(
        both.fit(X, y).predict_proba(test), geometric.predict_proba(test)
    )


def test_models_pickled_without_the_average():
    X, y, types = _data("mixed")
    clf = AnDE(**types).fit(X, y)
    expected = clf.predict_proba(X)
    del clf.average
    assert_array_equal(pickle.loads(pickle.dumps(clf)).predict_proba(X), expected)


@pytest.mark.parametrize("rule", ["map", "mutual_info", "kl", "compression"])
def test_a_class_without_weight_is_left_out(rule):
    X, y = load_iris(return_X_y=True)
    weight = (y < 2).astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        model = RuleWeightedAnDE(rule=rule).fit(X, y, sample_weight=weight)
    weights = model.learned_weights_
    assert np.isfinite(weights).all() and weights.max() > 0
