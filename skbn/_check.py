"""Versions of the environment and a check of the installation."""

# Authors: scikit-bayes developers
# SPDX-License-Identifier: BSD-3-Clause

import importlib
import platform
import sys
import time
import warnings

import numpy as np
from joblib import Parallel, cpu_count, delayed, parallel_backend


def show_versions():
    """Print the versions of scikit-bayes and of the software it runs on.

    Paste the output in a bug report.

    Examples
    --------
    >>> import skbn
    >>> skbn.show_versions()  # doctest: +SKIP
    """
    import numba

    from . import __version__

    print(f"{'python':>14}: {sys.version.split()[0]} ({platform.platform()})")
    print(f"{'scikit-bayes':>14}: {__version__}")
    for name in (
        "numpy",
        "scipy",
        "sklearn",
        "numba",
        "llvmlite",
        "joblib",
        "threadpoolctl",
        "pandas",
    ):
        try:
            version = importlib.import_module(name).__version__
        except ImportError:
            version = "not installed"
        print(f"{name:>14}: {version}")
    print(
        f"{'numba threads':>14}: {numba.config.NUMBA_NUM_THREADS}"
        f" (threading layer: {numba.config.THREADING_LAYER})"
    )


def _models(n_jobs):
    """The classifiers the check runs, with few iterations for the weighted
    ones: it compiles their kernels, it does not tune them."""
    from . import (
        ALR,
        KDB,
        TAN,
        AnDE,
        AnJE,
        GaussianALR,
        GaussianAnJE,
        MixedNB,
        RuleWeightedAnDE,
        WeightedAnDE,
        WeightedKDB,
        WeightedNB,
        WeightedTAN,
    )

    return {
        "MixedNB()": MixedNB(),
        "WeightedNB()": WeightedNB(max_iter=20),
        "AnDE(n_dependence=1)": AnDE(n_dependence=1, n_jobs=n_jobs),
        "AnDE(n_dependence=2)": AnDE(n_dependence=2, n_jobs=n_jobs),
        # The ensembles of discrete attributes have kernels of their own
        "AnDE(1), discretized": AnDE(
            1, continuous_children="discretized", n_jobs=n_jobs
        ),
        "AnDE(2), discretized": AnDE(
            2, continuous_children="discretized", n_jobs=n_jobs
        ),
        "WeightedAnDE()": WeightedAnDE(max_iter=20, n_jobs=n_jobs),
        "WeightedAnDE(factor)": WeightedAnDE(
            weight_scope="factor", max_iter=20, n_jobs=n_jobs
        ),
        "RuleWeightedAnDE()": RuleWeightedAnDE(n_jobs=n_jobs),
        "AnJE()": AnJE(n_jobs=n_jobs),
        "ALR()": ALR(max_iter=20, l2_reg=1.0, n_jobs=n_jobs),
        "GaussianAnJE()": GaussianAnJE(n_jobs=n_jobs),
        "GaussianALR()": GaussianALR(max_iter=20, l2_reg=1.0, n_jobs=n_jobs),
        "TAN()": TAN(n_jobs=n_jobs),
        "KDB(k=2)": KDB(k=2, n_jobs=n_jobs),
        "WeightedTAN()": WeightedTAN(max_iter=20, n_jobs=n_jobs),
        "WeightedKDB(k=2)": WeightedKDB(k=2, max_iter=20, n_jobs=n_jobs),
    }


# The models whose training design is another one, with kernels of its own, on
# large data, and those with other types of counts above 65,535 samples
_LARGE = ("WeightedAnDE(factor)", "GaussianALR()")
_WIDE = ("AnDE(1), discretized", "AnDE(2), discretized")

# The models that one process compiles, in order: those that share most of
# their kernels are together. The models left out are on their own
_GROUPS = (
    ("AnDE(n_dependence=1)", "AnDE(n_dependence=2)", "WeightedAnDE()"),
    ("AnDE(1), discretized", "AnDE(2), discretized"),
    ("WeightedAnDE(factor)",),
    ("MixedNB()", "WeightedNB()", "AnJE()", "GaussianAnJE()", "ALR()", "GaussianALR()"),
    ("TAN()", "KDB(k=2)", "WeightedTAN()", "WeightedKDB(k=2)", "RuleWeightedAnDE()"),
)


class _NotCompiled(Exception):
    """A kernel is not in the cache."""


def _probabilities(name, model, X, y):
    """The probabilities of ``X`` under ``model``, and those that it gives
    when it is trained as with large data, for the models that differ. The
    models with other types of counts are fitted on many samples too."""
    from . import ande, anje

    out = []
    if name in _LARGE:  # First, while other processes compile the rest
        full_design = ande._FULL_DESIGN
        ande._FULL_DESIGN = 0
        try:
            out.append(model.fit(X, y).predict_proba(X))
        finally:
            ande._FULL_DESIGN = full_design
    if name == "AnJE()":
        limits = anje._MAX_KEY_COUNTS, anje._MAX_DENSE_KEYS
        try:  # The counts of missing values or weights, then of large joins
            anje._MAX_KEY_COUNTS = 0
            out.append(model.fit(X, y).predict_proba(X))
            anje._MAX_DENSE_KEYS = 0
            out.append(model.fit(X, y).predict_proba(X))
        finally:
            anje._MAX_KEY_COUNTS, anje._MAX_DENSE_KEYS = limits
    if name in _WIDE:
        copies = (1 << 16) // len(X) + 1
        model.fit(np.tile(X, (copies, 1)), np.tile(y, copies)).predict_proba(X)
    return [model.fit(X, y).predict_proba(X), *out]


def _compile(models, X, y):
    """Compile the kernels of ``models``. What fails is reported later, by the
    check."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, model in models.items():
            try:
                _probabilities(name, model, X, y)
            except Exception:
                pass


def _are_compiled(models, X, y):
    """Whether the kernels of ``models`` are in the cache. It stops at the
    first one that is not, before it is compiled."""
    from numba.core import event

    class Stop(event.Listener):
        def on_start(self, event):
            raise _NotCompiled

        def on_end(self, event):
            pass

    for name, model in models.items():
        try:
            with event.install_listener("numba:compile", Stop()):
                _probabilities(name, model, X, y)
        except _NotCompiled:
            return False
        except Exception:  # Reported later, by the check
            pass
    return True


def _compile_in_parallel(models, X, y):
    """Compile the kernels of ``models`` into the cache, in several processes
    because Numba compiles one kernel at a time in each. Returns their
    number."""
    groups = [{n: models[n] for n in group if n in models} for group in _GROUPS]
    grouped = {name for group in groups for name in group}
    groups = [group for group in groups if group]
    groups += [{n: model} for n, model in models.items() if n not in grouped]
    n_processes = min(len(groups), cpu_count())
    # Two threads, so that the threaded kernels are compiled if asked for
    with parallel_backend("loky", inner_max_num_threads=2):
        Parallel(n_jobs=n_processes, pre_dispatch="all", batch_size=1)(
            delayed(_compile)(group, X, y) for group in groups
        )
    return n_processes


def check_installation(n_jobs=None):
    """Fit and evaluate every model once and report what it found.

    The first use of a model compiles its kernels, which takes from a second
    to half a minute per model and is cached on disk. Running this check after
    installing or upgrading pays that cost once, in one place and in less
    time, because it compiles in up to five processes. It then verifies the
    results on the iris data: probabilities that are finite and sum to one, a
    training accuracy above 0.9, the equality of :class:`MixedNB` with
    scikit-learn's ``GaussianNB`` and the cut-points of
    :class:`MDLPDiscretizer`. It is what ``python -m skbn`` runs.

    Parameters
    ----------
    n_jobs : int, default=None
        Number of threads of the kernels. With more than one, the threaded
        versions of the kernels are the ones compiled.

    Returns
    -------
    ok : bool
        Whether every check passed.
    """
    from sklearn.datasets import load_iris
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.naive_bayes import GaussianNB

    from . import MDLPDiscretizer

    show_versions()
    print()
    X, y = load_iris(return_X_y=True)
    X_iris = X
    # A categorical and a binary attribute next to the continuous ones
    X = np.column_stack([X, np.digitize(X[:, 2], [2.5, 4.9]), X[:, 3] > 1.6])
    failed = []

    def report(name, problems):
        status = "ok" if not problems else "FAILED: " + "; ".join(problems)
        print(f"  {name:<24} {status}")
        if problems:
            failed.append(name)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        models = _models(n_jobs)
        if not _are_compiled(models, X, y):
            print("Compiling the kernels, only this time...", flush=True)
            start = time.perf_counter()
            n_processes = _compile_in_parallel(models, X, y)
            seconds = time.perf_counter() - start
            print(f"  {seconds:.0f} s with {n_processes} process(es)")
            print()

        print("Results of every model:")
        for name, model in models.items():
            problems = []
            try:
                proba, *others = _probabilities(name, model, X, y)
                if not np.all(np.isfinite(proba)):
                    problems.append("probabilities are not finite")
                elif not np.allclose(proba.sum(axis=1), 1.0):
                    problems.append("probabilities do not sum to one")
                elif np.mean(model.classes_[proba.argmax(axis=1)] == y) < 0.9:
                    problems.append("training accuracy below 0.9")
                elif not all(np.allclose(proba, p, atol=1e-6) for p in others):
                    problems.append("differs when trained as with large data")
            except Exception as error:  # Reported, so that the check goes on
                problems.append(f"{type(error).__name__}: {error}")
            report(name, problems)

        ours = _models(None)["MixedNB()"].fit(X_iris, y).predict_proba(X_iris)
        theirs = GaussianNB().fit(X_iris, y).predict_proba(X_iris)
        same = np.allclose(ours, theirs, rtol=0, atol=1e-12)
        report("MixedNB = GaussianNB", [] if same else ["differs from GaussianNB"])

        cuts = MDLPDiscretizer().fit(X_iris, y).cut_points_
        right = [len(c) for c in cuts] == [2, 2, 2, 2]
        report("MDLPDiscretizer", [] if right else ["unexpected cut-points on iris"])

    if failed:
        print(f"\n{len(failed)} check(s) failed: {', '.join(failed)}.")
    else:
        print(
            "\nAll checks passed. The compiled kernels are cached on disk: from"
            " now on the models start in a fraction of a second."
        )
    return not failed
