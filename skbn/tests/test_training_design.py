"""The compact designs on which the discriminative weights are fitted give the
objective of the full one."""

# Authors: scikit-bayes developers
# SPDX-License-Identifier: BSD-3-Clause

import numba as nb
import numpy as np
import pytest

import skbn.ande as ande
from skbn import GaussianALR, WeightedAnDE

# Fewer samples when the kernels run as Python (NUMBA_DISABLE_JIT=1)
N_SAMPLES = 30 if nb.config.DISABLE_JIT else 160


def _data(kind, n=N_SAMPLES):
    rng = np.random.RandomState(0)
    y = rng.randint(0, 3, n)
    discrete = (rng.randint(0, 4, (n, 3)) + y[:, None] * (rng.rand(n, 3) < 0.4)) % 4
    if kind == "discrete":
        wide = rng.randint(0, 60, (n, 1))  # Pairs seen once
        return np.column_stack([discrete, wide]).astype(float), y
    normal = rng.normal(size=(n, 3)) * [1, 5, 0.1] + y[:, None]
    normal[0, 0] = 400.0  # An outlier, with tiny densities
    if kind == "gaussian":
        return normal, y
    X = np.column_stack([normal[:, :2], discrete[:, :2], discrete[:, 2] > 1])
    if kind == "missing":
        X[rng.rand(*X.shape) < 0.1] = np.nan
    return X.astype(float), y


def _designs(model, X, y):
    """Fitted ``model`` and the full and compact designs of its training."""
    model.fit(X, y)
    y_idx = np.searchsorted(model.classes_, y)
    return model._design(X)[0], model._training_design(X, y_idx), np.eye(3)[y_idx]


# Values up to which the design is full: none, one component or all of them
FULL = [0, N_SAMPLES * 3 * 6, ande._FULL_DESIGN]


def _thetas(model):
    rng = np.random.RandomState(1)
    start = np.zeros(model.n_weights_) if model._offset else np.ones(model.n_weights_)
    return start, start + rng.normal(scale=0.4, size=start.size)


SCHEMES = [
    dict(n_dependence=0),
    dict(n_dependence=1),
    dict(n_dependence=2),
    dict(unseen_state="backoff"),
    dict(min_parent_count=9),
    dict(continuous_parents="probability", alpha=0.1),
]


@pytest.mark.parametrize("index_bytes", [0, 4])
@pytest.mark.parametrize("scheme", SCHEMES, ids=str)
@pytest.mark.parametrize("kind", ["discrete", "gaussian", "mixed", "missing"])
def test_factor_cells_give_the_full_objective(kind, scheme, index_bytes, monkeypatch):
    monkeypatch.setattr(ande, "_FULL_DESIGN", 0)
    monkeypatch.setattr(ande, "_INDEX_BYTES", index_bytes)
    X, y = _data(kind)
    sw = np.random.RandomState(2).rand(len(y))
    for level in (1, 2, 3, 4):
        for pool in (("geometric", "joint"), ("arithmetic", "joint"))[level % 2 :] + (
            ("arithmetic", "posterior"),
        ):
            model = WeightedAnDE(
                weight_scope="factor",
                weight_level=level,
                mean=pool[0],
                average=pool[1],
                max_iter=1,
                tol=1.0,
                **scheme,
            )
            full, cells, Y = _designs(model, X, y)
            np.testing.assert_array_equal(cells.active, full.active)
            Y = Y * full.active.any(axis=1)[:, None] * sw[:, None]
            for theta in _thetas(model):
                expected = model._nll_and_grad(theta, full, Y)
                nll, grad = model._nll_and_grad(theta, cells, Y)
                np.testing.assert_allclose(nll, expected[0], rtol=1e-12)
                scale = np.abs(expected[1]).max()
                np.testing.assert_allclose(grad, expected[1], atol=1e-12 * scale)


@pytest.mark.parametrize("full_design", FULL)
@pytest.mark.parametrize("index_bytes", [0, 4])
@pytest.mark.parametrize("kind", ["discrete", "gaussian", "mixed", "missing"])
def test_one_component_of_the_cells_is_that_of_the_design(
    kind, index_bytes, full_design, monkeypatch
):
    monkeypatch.setattr(ande, "_FULL_DESIGN", full_design)
    monkeypatch.setattr(ande, "_INDEX_BYTES", index_bytes)
    X, y = _data(kind)
    options = dict(modular=True, max_iter=1, tol=1.0)
    models = [
        WeightedAnDE(weight_scope="factor", weight_level=4, **options),
        WeightedAnDE(weight_level=4, **options),
        WeightedAnDE(weight_level=3, average="posterior", **options),
        WeightedAnDE(weight_level=2, mean="geometric", **options),
        GaussianALR(max_iter=1),
    ]
    for model in models:
        model.fit(X, y)
        full = model._design(X)[0]
        Y = np.eye(3)[y]
        theta = _thetas(model)[1]
        found = 0
        for m, rows, design in model._component_designs(X):
            lo, hi = model._component_bounds[m : m + 2]
            np.testing.assert_array_equal(rows, full.active[:, m])
            part = np.append(theta[lo:hi], theta[-1])
            expected = model._nll_and_grad(
                part, full.component(m, rows, lo, hi), Y[rows]
            )
            nll, grad = model._nll_and_grad(part, design, Y[rows])
            np.testing.assert_allclose(nll, expected[0], rtol=1e-12)
            scale = np.abs(expected[1]).max()
            np.testing.assert_allclose(grad, expected[1], atol=1e-12 * scale)
            found += 1
        assert found == full.active.any(axis=0).sum()


@pytest.mark.parametrize("scheme", SCHEMES[1:], ids=str)
@pytest.mark.parametrize("kind", ["discrete", "gaussian", "mixed", "missing"])
def test_mixture_table_gives_the_full_objective(kind, scheme):
    X, y = _data(kind)
    sw = np.random.RandomState(2).rand(len(y))
    for level in (1, 2, 3, 4):
        for average in ("joint", "posterior")[: 1 + level // 3]:
            model = WeightedAnDE(
                weight_level=level, average=average, max_iter=1, tol=1.0, **scheme
            )
            full, table, Y = _designs(model, X, y)
            np.testing.assert_array_equal(table.active, full.active)
            Y = Y * full.active.any(axis=1)[:, None] * sw[:, None]
            for theta in _thetas(model):
                expected = model._nll_and_grad(theta, full, Y)
                nll, grad = model._nll_and_grad(theta, table, Y)
                # In single precision
                np.testing.assert_allclose(nll, expected[0], rtol=1e-6)
                scale = max(np.abs(expected[1]).max(), 1.0)
                np.testing.assert_allclose(grad, expected[1], atol=2e-6 * scale)


@pytest.mark.parametrize("level", [1, 2])
def test_weights_that_cancel_are_not_fitted(level, monkeypatch):
    X, y = _data("mixed")
    model = WeightedAnDE(weight_level=level, average="posterior")
    full, _, Y = _designs(model, X, y)
    _, grad = model._nll_and_grad(_thetas(model)[1], full, Y)
    np.testing.assert_allclose(grad, 0, atol=1e-12)
    assert model.n_iter_ == 0
    np.testing.assert_array_equal(model.learned_weights_, 1.0)


def test_mixture_table_with_vanishing_weights():
    X, y = _data("mixed")
    model = WeightedAnDE(max_iter=1)
    _, table, Y = _designs(model, X, y)
    theta = np.array([-2000.0, -1000.0, 0.0, -1500.0, -1200.0, 0.0])
    nll, grad = model._nll_and_grad(theta, table, Y)
    assert np.isfinite(nll) and np.isfinite(grad).all()


@pytest.mark.parametrize("level", [1, 2, 3, 4])
@pytest.mark.parametrize("n_dependence", [0, 1, 2])
@pytest.mark.parametrize("kind", ["discrete", "gaussian", "missing"])
def test_factor_weights_are_the_keys_of_the_samples(kind, n_dependence, level):
    X, y = _data(kind)
    model = WeightedAnDE(
        n_dependence=n_dependence, weight_scope="factor", weight_level=level, max_iter=1
    ).fit(X, y)
    codes, missing = model._encoder.transform(X)
    keys = model._weight_base(X, codes, missing)
    np.testing.assert_array_equal(model._base_keys, np.unique(keys[keys >= 0]))


@pytest.mark.parametrize("scope", ["component", "factor"])
@pytest.mark.parametrize("kind", ["discrete", "mixed", "missing"])
def test_modular_weights_do_not_depend_on_the_design(kind, scope, monkeypatch):
    X, y = _data(kind)
    weights = []
    for full_design in FULL:
        monkeypatch.setattr(ande, "_FULL_DESIGN", full_design)
        model = WeightedAnDE(
            weight_scope=scope, weight_level=4, modular=True, max_iter=3
        )
        weights.append(model.fit(X, y).learned_weights_)
    np.testing.assert_allclose(weights[0], weights[2], rtol=1e-8)
    np.testing.assert_allclose(weights[1], weights[2], rtol=1e-8)


@pytest.mark.skipif(nb.config.DISABLE_JIT, reason="Threads need compiled kernels")
@pytest.mark.parametrize("n_threads", [2, 3])
@pytest.mark.parametrize("kind", ["discrete", "missing"])
def test_factor_cells_do_not_depend_on_the_threads(kind, n_threads, monkeypatch):
    monkeypatch.setattr(ande, "_FULL_DESIGN", 0)
    monkeypatch.setattr(ande, "_n_pieces", lambda *sizes: 5)
    X, y = _data(kind)
    weights = [
        WeightedAnDE(weight_scope="factor", weight_level=4, max_iter=3, n_jobs=n_jobs)
        .fit(X, y)
        .learned_weights_
        for n_jobs in (1, n_threads)
    ]
    np.testing.assert_array_equal(*weights)
