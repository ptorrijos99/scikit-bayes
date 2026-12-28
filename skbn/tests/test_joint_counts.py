"""The ensembles fitted from the counts of the pairs or triples of attributes
give the predictions of those fitted component by component."""

# Authors: scikit-bayes developers
# SPDX-License-Identifier: BSD-3-Clause

import pickle

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from skbn import AnDE, WeightedAnDE, _joint, _spnde


class _ByComponent(AnDE):
    """AnDE with a table for every component."""

    def _only_pools_joints(self):
        return False


def _discrete_data(cards, n=300, n_classes=3, seed=0):
    rng = np.random.RandomState(seed)
    X = np.column_stack([rng.randint(0, c, n) for c in cards])
    y = (X[:, 0] + X[:, -1] + (rng.rand(n) < 0.4)) % n_classes
    return X.astype(float), y


def _fit_both(X, y, **params):
    params.setdefault("categorical_features", list(range(X.shape[1])))
    joint, single = AnDE(**params).fit(X, y), _ByComponent(**params).fit(X, y)
    assert joint._joint is not None
    assert single._joint is None
    return joint, single


def _assert_same_model(joint, single, X):
    assert_allclose(joint.predict_log_proba(X), single.predict_log_proba(X), atol=1e-9)
    for per_factor in (False, True):
        parts = zip(
            joint._get_jll_per_model(X, per_factor),
            single._get_jll_per_model(X, per_factor),
            strict=True,
        )
        for a, b in parts:
            assert_allclose(a, b, atol=1e-9)
    for a, b in zip(joint.ensemble_, single.ensemble_, strict=True):
        assert a.keys() == b.keys()
        for key in a:
            assert_allclose(a[key], b[key], err_msg=key)


@pytest.mark.parametrize("n_dependence", [1, 2])
@pytest.mark.parametrize(
    "params",
    [
        {},
        {"alpha": 1e-3},
        {"min_parent_count": 12},
        {"min_parent_count": 10**6},
        {"n_jobs": 2},
    ],
    ids=str,
)
@pytest.mark.parametrize(
    "cards", [(3, 2, 4, 5, 2, 3), (1, 3, 1, 4, 2, 1), (2, 1, 1)], ids=str
)
def test_same_model_as_one_table_per_component(n_dependence, params, cards):
    X, y = _discrete_data(cards)
    joint, single = _fit_both(X, y, n_dependence=n_dependence, **params)
    rng = np.random.RandomState(1)
    # Also with values that were not in training, and with missing ones
    Z = X[:60].copy()
    Z[rng.rand(*Z.shape) < 0.05] = 9
    Z[rng.rand(*Z.shape) < 0.05] = np.nan
    _assert_same_model(joint, single, np.r_[X[:40], Z, np.full((1, len(cards)), 9.0)])


@pytest.mark.parametrize("n_dependence", [1, 2])
def test_binary_and_discretized_attributes(n_dependence):
    X, y = _discrete_data((2, 2, 3, 4))
    X[:, 3] += np.random.RandomState(0).normal(size=len(X))
    joint, single = _fit_both(
        X,
        y,
        n_dependence=n_dependence,
        categorical_features=[2],
        bernoulli_features=[0, 1],
        gaussian_features=[3],
        continuous_children="discretized",
    )
    _assert_same_model(joint, single, X[:80])


@pytest.mark.parametrize("n_dependence, d, alpha", [(1, 150, 1e-6), (2, 60, 1e-9)])
def test_products_that_leave_the_range_of_a_double(n_dependence, d, alpha):
    # Every logarithm is taken in several steps, with this smoothing
    X, y = _discrete_data([2] * d, n=400)
    joint, single = _fit_both(X, y, n_dependence=n_dependence, alpha=alpha)
    assert joint._joint.flush > 0
    assert_allclose(
        joint.predict_log_proba(X[:30]), single.predict_log_proba(X[:30]), atol=1e-8
    )


def test_joints_below_the_range_of_the_direct_sum():
    # The products fit in a double, but not the joint of a sample
    d = 150
    X, y = _discrete_data([5] * d, n=5000, n_classes=2)
    joint, single = _fit_both(X, y)
    assert joint._joint.flush == 0
    assert_allclose(
        joint.predict_log_proba(X[:30]), single.predict_log_proba(X[:30]), atol=1e-8
    )


@pytest.mark.parametrize(
    "params",
    [{"alpha": 0.0}, {"mean": "geometric"}, {"unseen_state": "backoff"}],
    ids=str,
)
def test_models_that_need_a_table_per_component(params):
    X, y = _discrete_data((3, 2, 4))
    assert AnDE(categorical_features=[0, 1, 2], **params).fit(X, y)._joint is None


def test_data_that_need_a_table_per_component(monkeypatch):
    X, y = _discrete_data((3, 2, 4))
    clf = AnDE(categorical_features=[0, 1, 2])
    assert clf.fit(X, y)._joint is not None
    assert clf.fit(X, y, sample_weight=np.ones(len(X)))._joint is None
    missing = X.copy()
    missing[0, 0] = np.nan
    assert clf.fit(missing, y)._joint is None
    assert WeightedAnDE(categorical_features=[0, 1, 2]).fit(X, y)._joint is None
    continuous = X + np.random.RandomState(0).normal(size=X.shape)
    assert AnDE().fit(continuous, y)._joint is None
    # Many values and few samples: the states seen take less memory
    monkeypatch.setattr(_joint, "_SMALL_COUNTS", 0)
    monkeypatch.setattr(_joint, "_LARGE_COUNTS", 0)
    wide = np.random.RandomState(0).randint(0, 40, (200, 6))
    clf = AnDE(n_dependence=2, categorical_features=list(range(6)))
    assert clf.fit(wide, y[:200])._joint is None


def test_a_large_table_that_takes_less_than_those_of_the_components(monkeypatch):
    monkeypatch.setattr(_joint, "_SMALL_COUNTS", 0)
    monkeypatch.setattr(_joint, "_LARGE_COUNTS", 0)
    X, y = _discrete_data((3, 2, 4, 5, 2, 3), n=2000)
    _assert_same_model(*_fit_both(X, y), X[:50])


@pytest.mark.parametrize("n_dependence", [1, 2])
@pytest.mark.parametrize("mean", ["arithmetic", "geometric"])
def test_same_model_wherever_the_light_states_end(monkeypatch, n_dependence, mean):
    """The states with few training rows give the same estimates from those
    rows as from a row of the table."""
    X, y = _discrete_data((150, 2, 120, 3), n=600)
    params = {"n_dependence": n_dependence, "mean": mean}
    fitted, n_dense = [], []
    for most in (0, 4, 16, 600):
        monkeypatch.setattr(_spnde, "most_light", lambda *_, most=most: most)
        clf = _ByComponent(categorical_features=[0, 1, 2, 3], **params).fit(X, y)
        fitted.append(clf.predict_log_proba(X))
        n_dense.append(len(clf._tables.dense))
        assert_array_equal(fitted[-1], fitted[0])
    assert n_dense[0] > n_dense[1] > n_dense[2] >= n_dense[3] == 0


def test_attributes_with_many_values_keep_more_states_light():
    assert _joint.max_light(230 * 5, 230) == 16
    assert _joint.max_light(230 * 100, 230) == 25
    assert _joint.max_light(230 * 10**4, 230) == 64
    assert _joint.max_light(0, 0) == 16


def test_refit_and_pickle():
    X, y = _discrete_data((3, 2, 4))
    clf = AnDE(categorical_features=[0, 1, 2]).fit(X, y)
    expected = clf.predict_proba(X)
    assert_array_equal(pickle.loads(pickle.dumps(clf)).predict_proba(X), expected)
    # A model fitted by component after one fitted by counts, and back
    clf.set_params(alpha=0.0).fit(X, y)
    assert clf._joint is None
    assert_array_equal(clf.set_params(alpha=1.0).fit(X, y).predict_proba(X), expected)
