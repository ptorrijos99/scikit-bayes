"""Dispatch of the compiled kernels, and what all of them share.

:func:`_threads` sets the number of threads of the kernels called from a
Python thread, and :class:`_Kernel` compiles the parallel version of a kernel
only once it runs with more than one thread. The attribute kinds, the
clamped log zero, the block of samples evaluated together and the inlined
scalar helpers (clamping, binary search, Gaussian log-density) are used by
the kernels of every family.
"""

# Authors: scikit-bayes developers
# SPDX-License-Identifier: BSD-3-Clause

import functools
import threading
import types
from contextlib import contextmanager

import numba as nb
import numpy as np
from joblib import effective_n_jobs

IGNORED, DISCRETE, GAUSSIAN = 0, 1, 2

# Value that np.nan_to_num(nan=-1e10, neginf=-1e10) gives a degenerate
# log-likelihood (zero probability or variance)
LOG_ZERO = -1e10
_FLOAT_MAX = np.finfo(np.float64).max


# Samples evaluated together, component by component, so that the tables of
# a component stay in cache while the block is evaluated
_BLOCK_ROWS = 256


# Whether the kernels called from this Python thread run their parallel
# version (set by _threads)
_state = threading.local()


@contextmanager
def _threads(n_jobs):
    """Run the kernels with the number of threads that ``n_jobs`` asks for
    (``None`` is 1, negative values count back from the number of CPUs).

    ``numba.set_num_threads`` is process-wide, so nested calls in the same
    process restore the previous count on exit; concurrent calls from
    different Python threads (e.g. ``joblib``'s ``threading`` backend with
    differing ``n_jobs``) are not isolated from each other.
    """
    n = max(1, min(effective_n_jobs(n_jobs), nb.config.NUMBA_NUM_THREADS))
    previous = nb.get_num_threads(), getattr(_state, "parallel", False)
    nb.set_num_threads(n)
    _state.parallel = n > 1
    try:
        yield
    finally:
        nb.set_num_threads(previous[0])
        _state.parallel = previous[1]


# Options of every compiled function. A division by zero gives what it gives in
# NumPy, instead of a check of every divisor. All of them say so, because a
# function that does not takes the error model of the first one that calls it,
# and is cached like that for the others
_OPTIONS = {"cache": True, "error_model": "numpy"}
_INLINE = {**_OPTIONS, "inline": "always"}

# Options of the functions that only other kernels call. Without the wrappers
# for Python and C those that take the tables of a model, tuples of dozens of
# arrays, compile in about half of the time
_INTERNAL = {**_OPTIONS, "no_cpython_wrapper": True, "no_cfunc_wrapper": True}


class _Kernel:
    """A kernel compiled serially, and with ``parallel=True`` only the first
    time it runs with more than one thread: the parallel version takes two to
    five times longer to compile, a cost single-threaded use does not pay.
    Both versions are cached on disk."""

    def __init__(self, func):
        functools.update_wrapper(self, func)
        self._func = func
        self._serial = nb.njit(**_OPTIONS)(func)
        self._parallel = None

    def __call__(self, *args):
        if not getattr(_state, "parallel", False):
            return self._serial(*args)
        if self._parallel is None:
            func = self._func
            # A copy under another name, so that the cache keeps both versions
            twin = types.FunctionType(
                func.__code__, func.__globals__, func.__name__ + "_parallel"
            )
            twin.__qualname__ = func.__qualname__ + "_parallel"
            self._parallel = nb.njit(parallel=True, **_OPTIONS)(twin)
        return self._parallel(*args)


@nb.njit(**_INLINE)
def _clamp(v):
    """``np.nan_to_num(v, nan=-1e10, neginf=-1e10)``."""
    if v != v or v == -np.inf:
        return LOG_ZERO
    if v == np.inf:
        return _FLOAT_MAX
    return v


@nb.njit(**_INLINE)
def _find(keys, lo, hi, key):
    """Position of ``key`` in the sorted ``keys[lo:hi]``, or -1."""
    end = hi
    while lo < hi:
        mid = (lo + hi) >> 1
        if keys[mid] < key:
            lo = mid + 1
        else:
            hi = mid
    if lo < end and keys[lo] == key:
        return lo
    return -1


@nb.njit(**_OPTIONS)
def _position_map(keys, lo, hi, size, n_lookups):
    """Position of every key of ``[0, size)`` in ``keys[lo:hi]``, -1 for the
    absent ones; or an empty array when ``n_lookups`` searches with
    :func:`_find` cost less than filling it."""
    if size > 8 * n_lookups + 64:
        return np.empty(0, dtype=np.int64)
    position = np.full(size, -1, dtype=np.int64)
    for s in range(lo, hi):
        position[keys[s]] = s
    return position


@nb.njit(**_INLINE)
def _gaussian_ll(x, mean, var, logn):
    """Gaussian log-density, clamped as ``np.nan_to_num``; ``logn`` is
    ``log(2 pi var)``, from :func:`gaussian_log_norms`. Missing values
    (``NaN``) contribute 0 (marginalised out)."""
    if x != x:
        return 0.0
    diff = x - mean
    return _clamp(-0.5 * (diff * diff / var + logn))


@nb.njit(**_INLINE)
def _gaussian_ll_inverse(x, mean, inverse, logn):
    """:func:`_gaussian_ll` given the inverse of the variance."""
    if x != x:
        return 0.0
    diff = x - mean
    return _clamp(-0.5 * (diff * diff * inverse + logn))


@nb.njit(**_OPTIONS)
def gaussian_log_norms(var):
    """``log(2 pi var)`` of every Gaussian: the term of the log-density that
    does not depend on the sample, computed once per table instead of once
    per evaluation."""
    out = np.empty(var.shape)
    for s in range(var.shape[0]):
        for g in range(var.shape[1]):
            out[s, g] = np.log(2.0 * np.pi * var[s, g])
    return out
