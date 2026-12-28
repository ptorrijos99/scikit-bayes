"""Tests of the dispatch of the compiled kernels."""

# Authors: scikit-bayes developers
# SPDX-License-Identifier: BSD-3-Clause

import importlib
import pkgutil

import numba as nb
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.special import logsumexp

import skbn._kernels
from skbn._kernels import (
    _Kernel,
    _log_softmax,
    _pairwise_sum,
    _state_index,
    _threads,
    _weighted_geometric_scores,
    _weighted_objective,
)
from skbn._kernels._spnde import _gaussian_moments


def _row_sums(x):
    out = np.zeros(x.shape[0])
    for i in nb.prange(x.shape[0]):
        out[i] = x[i].sum()
    return out


@pytest.mark.skipif(
    nb.config.DISABLE_JIT, reason="Without the JIT there is nothing to compile"
)
def test_kernel_compiles_the_parallel_version_only_for_several_threads():
    kernel = _Kernel(_row_sums)
    x = np.arange(12.0).reshape(4, 3)
    np.testing.assert_array_equal(kernel(x), x.sum(axis=1))
    assert kernel._parallel is None
    with _threads(None):
        kernel(x)
    assert kernel._parallel is None
    with _threads(2):
        np.testing.assert_array_equal(kernel(x), x.sum(axis=1))
    assert kernel._parallel is not None
    assert kernel._parallel.targetoptions.get("parallel")
    assert not kernel._serial.targetoptions.get("parallel")
    assert kernel._parallel.py_func.__qualname__ != kernel._serial.py_func.__qualname__


def test_threads_restores_the_previous_setting():
    previous = nb.get_num_threads()
    with _threads(2):
        with _threads(None):
            assert nb.get_num_threads() == 1
        assert nb.get_num_threads() == min(2, nb.config.NUMBA_NUM_THREADS)
    assert nb.get_num_threads() == previous


def test_state_index_of_large_grids_matches_unique():
    """Grids too large for a dense index are sorted by a radix sort, up to the
    largest key a 64-bit index allows."""
    rng = np.random.RandomState(0)
    for n_grid in (10**5, 2**40, 2**62):
        for high in (50, n_grid):
            keys = rng.randint(0, high, size=2000, dtype=np.int64)
            keys[:3] = n_grid - 1
            states, index = _state_index(keys, n_grid)
            np.testing.assert_array_equal(states, np.unique(keys))
            np.testing.assert_array_equal(index, np.searchsorted(states, keys))


@pytest.mark.parametrize("n", [1, 7, 8, 9, 40, 127, 128, 129, 300, 1000, 4099])
def test_pairwise_sum_has_the_bits_of_numpy_sum(n):
    # The compiled weighted objective relies on summing in NumPy's order
    rng = np.random.default_rng(n)
    x = rng.normal(size=(20, n)) * 10.0 ** rng.uniform(-3, 6, size=(20, n))
    for row in x:
        assert _pairwise_sum(row, 0, n) == 0.0 + row.sum()


@pytest.mark.parametrize("n_classes", [2, 3, 4, 7])  # Evaluated four at a time
@pytest.mark.parametrize("n_models", [1, 3])
def test_weighted_objective_matches_numpy(n_classes, n_models):
    rng = np.random.RandomState(0)
    n, n_terms, n_keys = 50, 6, 4
    index = rng.randint(0, n_keys, size=(n, n_models * n_terms)) * n_classes
    index = (index + np.arange(n_models * n_terms) * n_keys * n_classes).ravel()
    values = -5 * rng.exponential(size=(n, n_classes, n_models, n_terms))
    values[3, 0] = -1e10
    theta = rng.uniform(0.5, 1.5, size=n_models * n_terms * n_keys * n_classes)
    active = np.ones((n, n_models), dtype=bool)
    Y = np.eye(n_classes)[rng.randint(0, n_classes, n)] * rng.rand(n, 1)
    Y[7] = 0  # Left out, whatever its scores
    values[7] = np.nan
    design = (index, 1, values.ravel(), n_terms, theta, np.zeros((0, 0, 0)), active)

    weights = theta[
        index.reshape(n, 1, n_models, -1) + np.arange(n_classes)[:, None, None]
    ]
    scores = (weights * values).sum(axis=3).mean(axis=2)
    np.testing.assert_allclose(
        _weighted_geometric_scores(*design, n_classes), scores, rtol=1e-13
    )
    kept = np.arange(n) != 7
    log_prob = scores[kept] - logsumexp(scores[kept], axis=1, keepdims=True)
    residual = np.exp(log_prob) * Y[kept].sum(axis=1, keepdims=True) - Y[kept]
    expected = np.zeros_like(theta)
    rows = index.reshape(n, 1, n_models, -1) + np.arange(n_classes)[:, None, None]
    np.add.at(
        expected, rows[kept], residual[:, :, None, None] * values[kept] / n_models
    )
    nll, grad = _weighted_objective(*design, Y, True, False, 1)
    np.testing.assert_allclose(nll, -(log_prob * Y[kept]).sum(), rtol=1e-13)
    np.testing.assert_allclose(grad, expected, rtol=1e-10, atol=1e-12)

    # In several pieces the gradient is the same to rounding, and to the bit
    # whatever the number of threads
    split = _weighted_objective(*design, Y, True, False, 3)
    assert split[0] == nll
    np.testing.assert_allclose(split[1], grad, rtol=1e-10, atol=1e-12)
    with _threads(2):
        threaded = _weighted_objective(*design, Y, True, False, 3)
    assert threaded[0] == nll
    np.testing.assert_array_equal(threaded[1], split[1])


def test_log_softmax_normalises_scores_of_any_size():
    rng = np.random.RandomState(0)
    scores = rng.normal(scale=20, size=(200, 3))
    expected = scores - logsumexp(scores, axis=1, keepdims=True)
    np.testing.assert_allclose(_log_softmax(scores), expected, atol=1e-13)
    # Next to the clamped zero, sample values keep only six decimals
    far = -1e10 + np.round(scores)
    np.testing.assert_allclose(np.exp(_log_softmax(far)).sum(axis=1), 1, rtol=1e-14)
    odd = np.array([[np.nan, 0, 1], [-np.inf] * 3, [-np.inf, 0, 0], [np.inf, 0, 0]])
    np.testing.assert_allclose(
        np.exp(_log_softmax(odd)),
        [[1 / 3] * 3, [1 / 3] * 3, [0, 0.5, 0.5], [1 / 3] * 3],
    )


@nb.njit
def _moments(index, xg, sw, mean, var, gcount):
    """The kernel, which only compiled functions can call."""
    _gaussian_moments(index, xg, sw, mean, var, gcount, len(mean))


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("missing", [False, True])
def test_gaussian_moments_of_every_state(weighted, missing):
    """The means and variances of every state are those of its samples with a
    value, and a super-parent has none in its own component."""
    rng = np.random.RandomState(0)
    X = rng.randn(300, 4)
    if missing:
        X[rng.rand(*X.shape) < 0.2] = np.nan
    w = rng.randint(1, 4, 300).astype(float)
    index = np.where(rng.rand(300) < 0.1, -1, rng.randint(0, 5, 300))
    mean, var, total = (np.zeros((6, 4)) for _ in range(3))
    sw = w if weighted else np.zeros(0)
    _moments(index, X, sw, mean, var, total)
    w = w if weighted else np.ones(300)
    for s in range(6):
        for g in range(4):
            rows = (index == s) & ~np.isnan(X[:, g])
            assert total[s, g] == w[rows].sum()
            if not rows.any():
                assert np.isnan(mean[s, g]) and np.isnan(var[s, g])
                continue
            mu = np.average(X[rows, g], weights=w[rows])
            assert_allclose(mean[s, g], mu, rtol=1e-12)
            expected = np.average((X[rows, g] - mu) ** 2, weights=w[rows])
            assert_allclose(var[s, g], expected, rtol=1e-12)


@pytest.mark.skipif(
    nb.config.DISABLE_JIT, reason="Without the JIT there is nothing to compile"
)
def test_every_kernel_says_its_error_model():
    # One that does not is cached with that of the first kernel that calls it,
    # so whether it raises would depend on which model was used first
    names = [m.name for m in pkgutil.iter_modules(skbn._kernels.__path__)]
    n_kernels = 0
    for name in names:
        module = importlib.import_module(f"skbn._kernels.{name}")
        for kernel in vars(module).values():
            kernel = getattr(kernel, "_serial", kernel)
            if hasattr(kernel, "targetoptions"):
                assert kernel.targetoptions["error_model"] == "numpy", kernel
                n_kernels += 1
    assert n_kernels > 80
