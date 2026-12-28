"""Tests for the installation check and the report of versions."""

# Authors: scikit-bayes developers
# SPDX-License-Identifier: BSD-3-Clause

import numba as nb
import numpy as np
import pytest

import skbn
from skbn import _check
from skbn.__main__ import main
from skbn.tests._discovery import all_estimators


def test_show_versions_lists_the_dependencies(capsys):
    skbn.show_versions()
    out = capsys.readouterr().out
    for name in ("python", "scikit-bayes", "numpy", "scipy", "sklearn", "numba"):
        assert f"{name}:" in out
    assert skbn.__version__ in out


def test_check_runs_every_classifier():
    # A classifier added to the package must be added to the check
    checked = {type(model).__name__ for model in _check._models(None).values()}
    classifiers = {
        name for name, cls in all_estimators() if hasattr(cls, "predict_proba")
    }
    assert checked == classifiers


def test_check_compiles_the_joint_counts():
    X, y = np.arange(40).reshape(20, 2) % 3.0, np.arange(20) % 2
    discrete = [m for n, m in _check._models(None).items() if "discretized" in n]
    assert [m.fit(X, y)._joint is not None for m in discrete] == [True, True]


def test_check_passes_and_reports_every_model(capsys):
    assert main([]) == 0
    out = capsys.readouterr().out
    assert "All checks passed" in out
    assert out.count("  ok") == len(_check._models(None)) + 2
    assert "FAILED" not in out


def test_check_reports_a_wrong_result(capsys, monkeypatch):
    # A model whose probabilities are wrong makes the check fail, and the
    # others are still run
    class Broken(skbn.TAN):
        def predict_proba(self, X):
            return np.full((len(X), 3), np.nan)

    models = _check._models
    monkeypatch.setattr(
        _check, "_models", lambda n_jobs: {**models(n_jobs), "TAN()": Broken()}
    )
    assert main([]) == 1
    out = capsys.readouterr().out
    assert "FAILED: probabilities are not finite" in out
    assert "1 check(s) failed: TAN()." in out
    assert out.count("  ok") == len(models(None)) + 1


def test_check_groups_name_its_models():
    grouped = [name for group in _check._GROUPS for name in group]
    models = _check._models(None)
    assert sorted(grouped) == sorted(models)
    assert set(_check._LARGE + _check._WIDE) <= set(models)


class _Compiles:
    """A model that compiles a kernel that is not cached on every fit."""

    fits = 0

    def fit(self, X, y):
        self.fits += 1
        self.value = nb.njit(lambda x: x + 1)(1)
        return self

    def predict_proba(self, X):
        return np.full((len(X), 1), self.value)


@pytest.mark.skipif(
    nb.config.DISABLE_JIT, reason="Without the JIT there is nothing to compile"
)
def test_check_notices_what_is_not_compiled():
    X, y = np.zeros((4, 2)), np.zeros(4)
    model = _Compiles()
    assert not _check._are_compiled({"model": model}, X, y)
    assert not hasattr(model, "value")  # Stopped before the compilation
    assert _check._are_compiled({"other": skbn.MDLPDiscretizer()}, X, y)
    assert model.fit(X, y).value == 2  # The compiler still works


def test_check_compiles_in_processes():
    X, y = np.arange(40).reshape(20, 2) % 3.0, np.arange(20) % 2
    models = {"AnJE()": skbn.AnJE(), "other": skbn.AnJE(), "broken": None}
    assert 1 <= _check._compile_in_parallel(models, X, y) <= len(_check._GROUPS) + 2
