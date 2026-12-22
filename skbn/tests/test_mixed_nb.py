"""Tests for skbn.mixed_nb module."""

# Authors: scikit-bayes developers
# SPDX-License-Identifier: BSD-3-Clause

import tracemalloc
import warnings

import numba as nb
import numpy as np
import pytest
from sklearn.naive_bayes import BernoulliNB, CategoricalNB, GaussianNB

from skbn.mixed_nb import MixedNB, WeightedNB

# The check_estimator() function is a rigorous test suite that ensures
# full compatibility with scikit-learn's API. Initially, it is marked
# as skipped. You should uncomment the decorator to run it once the basic
# implementation is stable. Passing this check is the main goal.
#


# --- Unit Tests for MixedNB Logic ---

# A sample dataset for testing purposes.
# Features:
# 0: Gaussian (float)
# 1: Bernoulli (2 unique values)
# 2: Categorical (3 unique values: 0, 1, 2)
X_MIXED = np.array(
    [[0.5, 0, 0], [-1.2, 1, 1], [0.6, 1, 2], [-0.1, 0, 0], [2.5, 1, 1], [-3.0, 0, 2]]
)
Y_MIXED = np.array([0, 1, 1, 0, 1, 0])


def test_feature_type_auto_detection():
    """Test that feature types are correctly inferred from data."""
    clf = MixedNB()
    clf.fit(X_MIXED, Y_MIXED)

    expected_types = {"gaussian": [0], "bernoulli": [1], "categorical": [2]}
    assert clf.feature_types_ == expected_types


def test_feature_type_manual_override():
    """Test that manual feature type specification overrides auto-detection."""
    # Force feature 2 to be treated as Bernoulli (even though it has 3 values)
    # This is not a typical use case but tests the override mechanism.
    clf = MixedNB(bernoulli_features=[1, 2])
    clf.fit(X_MIXED, Y_MIXED)

    expected_types = {"gaussian": [0], "bernoulli": [1, 2], "categorical": []}
    assert clf.feature_types_ == expected_types
    assert "gaussian" in clf.estimators_
    assert "bernoulli" in clf.estimators_
    assert "categorical" not in clf.estimators_


@pytest.mark.parametrize(
    "reference, make_X",
    [
        (GaussianNB, lambda rng: rng.normal(size=(200, 3))),
        (CategoricalNB, lambda rng: rng.integers(0, 4, size=(200, 3))),
        (BernoulliNB, lambda rng: rng.integers(0, 2, size=(200, 3))),
    ],
    ids=["gaussian", "categorical", "bernoulli"],
)
def test_equivalence_with_sklearn_naive_bayes(reference, make_X):
    """On a single attribute type, MixedNB reproduces the scikit-learn Naive Bayes."""
    rng = np.random.default_rng(0)
    X = make_X(rng)
    y = (X[:, 0] + X[:, 1] > np.median(X[:, 0] + X[:, 1])).astype(int)
    params = {} if reference is GaussianNB else {"alpha": 1.0}
    expected = reference(**params).fit(X, y).predict_proba(X)
    got = MixedNB(**params).fit(X, y).predict_proba(X)
    np.testing.assert_allclose(got, expected, rtol=1e-7, atol=1e-9)


def _searchsorted_codes(col, categories):
    pos = np.minimum(np.searchsorted(categories, col), len(categories) - 1)
    known = categories[pos] == col
    return np.where(known, pos, 0), ~known


@pytest.mark.parametrize(
    "make_col",
    [
        lambda rng, n: rng.randint(-5, 8, n),  # small integer range: table
        lambda rng, n: rng.randint(0, 4, n).astype(float),  # integral floats
        lambda rng, n: rng.randint(0, 6, n).astype(np.uint8),
        lambda rng, n: rng.randint(0, 10**9, n),  # wide range: sorted search
        lambda rng, n: rng.randint(-3, 3, n) * 0.5,  # non-integral values
        lambda rng, n: rng.normal(size=n),
    ],
)
def test_category_encoding_matches_unique_and_searchsorted(make_col):
    from skbn._core import _encode_values, _unique_values

    rng = np.random.RandomState(0)
    for n in (1, 7, 300):
        col = make_col(rng, n)
        categories = _unique_values(col)
        reference = np.unique(col)
        assert categories.dtype == reference.dtype
        np.testing.assert_array_equal(categories, reference)
        unseen = np.array([-100, 250, 10**9 + 1])
        if col.dtype.kind == "f":
            unseen = np.array([0.25, -1e300, np.inf, np.nan])
        test = np.concatenate([col, unseen.astype(col.dtype), make_col(rng, 50)])
        codes, mask = _encode_values(test, categories)
        expected_codes, expected_mask = _searchsorted_codes(test, reference)
        np.testing.assert_array_equal(codes, expected_codes)
        np.testing.assert_array_equal(mask, expected_mask)


def test_predict_on_a_dataframe_does_not_warn_about_feature_names():
    # predict validates X once: a second check would see the array that the
    # first one returned, without the feature names of the DataFrame
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(30, 2)), columns=["a", "b"])
    y = rng.integers(0, 2, 30)
    model = MixedNB().fit(X, y)
    with warnings.catch_warnings():
        if not nb.config.DISABLE_JIT:  # Compiled code does not warn
            warnings.simplefilter("error")
        model.predict(X)


# Class 0 never has the first attribute at 1, so without smoothing its
# estimate is a zero probability. By hand, P(x_0 = 0) is 1 and 1/4 and
# P(x_1 = 0) is 1/2 in both classes, so the posterior of (0, 0) is 4 to 1
X_ZERO = np.array([[0, 0], [0, 1], [0, 0], [0, 1], [1, 0], [1, 1], [0, 1], [1, 0]])
Y_ZERO = np.array([0, 0, 0, 0, 1, 1, 1, 1])


@pytest.mark.parametrize("model", [MixedNB, WeightedNB])
def test_bernoulli_features_without_smoothing(model):
    # The posterior of WeightedNB is that of its generative model when a
    # large penalty holds the weights at 1
    params = {"l2_reg": 1e12} if model is WeightedNB else {}
    with warnings.catch_warnings():
        if not nb.config.DISABLE_JIT:  # Compiled code does not warn
            warnings.simplefilter("error")
        # threadpoolctl's, in an environment with two OpenMP libraries
        warnings.filterwarnings("ignore", message="(?s).*OpenMP")
        clf = model(alpha=0, **params).fit(X_ZERO, Y_ZERO)
        proba = clf.predict_proba([[0, 0], [1, 0], [1, 1]])
    np.testing.assert_allclose(proba, [[0.8, 0.2], [0, 1], [0, 1]], atol=1e-6)


def test_prediction_of_a_sample_does_not_depend_on_the_batch():
    # A missing value elsewhere in the batch must not change the prediction
    clf = MixedNB(alpha=0).fit(X_ZERO, Y_ZERO)
    batch = np.vstack([X_ZERO, [[np.nan, 0]]])
    np.testing.assert_array_equal(
        clf.predict_proba(batch)[:-1], clf.predict_proba(X_ZERO)
    )


def test_zero_probabilities_are_counted_not_merged():
    # Both classes give the sample probability 0, class 0 through two
    # attributes and class 1 through one: class 1 is the likelier, as in
    # WeightedNB with weights 1 and in AnDE(n_dependence=0)
    X = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 1], [1, 1, 0], [1, 1, 0], [1, 1, 0]])
    y = np.array([0, 0, 0, 1, 1, 1])
    clf = MixedNB(alpha=0).fit(X, y)
    np.testing.assert_allclose(clf.predict_proba([[1, 1, 1]]), [[0, 1]], atol=1e-12)


def test_far_values_do_not_overflow():
    X = np.array([[0.1, 1.2], [0.4, 0.9], [2.3, 3.1], [2.8, 3.5]])
    clf = MixedNB().fit(X, [0, 0, 1, 1])
    with warnings.catch_warnings():
        if not nb.config.DISABLE_JIT:  # Compiled code does not warn
            warnings.simplefilter("error")
        proba = clf.predict_proba([[1e200, 1.0], [-1e200, 3.3]])
    np.testing.assert_allclose(proba, [[1, 0], [0, 1]], atol=1e-12)


def _peak_memory(func):
    tracemalloc.start()
    func()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak


@pytest.mark.skipif(
    nb.config.DISABLE_JIT, reason="Too many samples for kernels run as Python"
)
def test_mixed_nb_predicts_in_blocks_of_rows():
    # The array of every sample, class and attribute would take 192 MB
    rng = np.random.default_rng(0)
    y = rng.integers(0, 10, 60_000)
    X = rng.normal(size=(len(y), 40)) + y[:, None]
    clf = MixedNB().fit(X[:1000], y[:1000])
    clf.predict_proba(X[:10])
    assert _peak_memory(lambda: clf.predict_proba(X)) < 80e6


@pytest.mark.skipif(
    nb.config.DISABLE_JIT, reason="Too many samples for kernels run as Python"
)
def test_weighted_nb_fit_holds_one_array_of_terms():
    # Every sample, class and attribute (and the prior): 60 MB in float64
    rng = np.random.default_rng(0)
    n, d, n_classes = 30_000, 24, 10
    y = rng.integers(0, n_classes, n)
    X = rng.normal(size=(n, d)) + y[:, None]
    WeightedNB(max_iter=1000).fit(X[:200, :2], y[:200])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Stopped after one iteration
        peak = _peak_memory(lambda: WeightedNB(max_iter=1).fit(X, y))
    assert peak < 1.6 * 8 * n * n_classes * (d + 1)
