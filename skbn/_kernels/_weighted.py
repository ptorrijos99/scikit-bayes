"""Weighted AnDE: the pools of exponent-weighted components.

The scores and the objective of the discriminative weights of WeightedAnDE,
pooled geometrically or arithmetically, of which WeightedNB, WeightedTAN and
WeightedKDB use the geometric pool of their factors, and the pairwise sums
that follow NumPy's order of summation.
"""

# Authors: scikit-bayes developers
# SPDX-License-Identifier: BSD-3-Clause

import numba as nb
import numpy as np

from ._runtime import _FLOAT_MAX, _INTERNAL, _Kernel


@nb.njit(cache=True)
def _pairwise_block(a, lo, n):
    """NumPy's pairwise sum of ``a[lo:lo + n]`` for ``n <= 128``: eight
    partial sums, combined as a tree, then the rest one by one."""
    if n < 8:
        res = 0.0
        for i in range(n):
            res += a[lo + i]
        return res
    r0, r1, r2, r3 = a[lo], a[lo + 1], a[lo + 2], a[lo + 3]
    r4, r5, r6, r7 = a[lo + 4], a[lo + 5], a[lo + 6], a[lo + 7]
    i = 8
    while i < n - n % 8:
        r0 += a[lo + i]
        r1 += a[lo + i + 1]
        r2 += a[lo + i + 2]
        r3 += a[lo + i + 3]
        r4 += a[lo + i + 4]
        r5 += a[lo + i + 5]
        r6 += a[lo + i + 6]
        r7 += a[lo + i + 7]
        i += 8
    res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
    while i < n:
        res += a[lo + i]
        i += 1
    return res


@nb.njit(cache=True)
def _pairwise_sum(a, lo, n):
    """``np.sum(a[lo:lo + n])`` with the order of NumPy's pairwise summation,
    so that the result is the same to the bit: blocks of up to 128 items,
    and above that the sum of the two halves (the first rounded down to a
    multiple of 8). The halves are walked with a stack: a recursive function
    compiled with ``cache=True`` crashed when called from another one."""
    if n <= 128:
        return _pairwise_block(a, lo, n)
    seg_lo = np.empty(96, dtype=np.int64)
    seg_n = np.empty(96, dtype=np.int64)
    merge = np.empty(96, dtype=np.bool_)
    values = np.empty(64)
    top, n_values = 1, 0
    seg_lo[0], seg_n[0], merge[0] = lo, n, False
    while top:
        top -= 1
        start, size = seg_lo[top], seg_n[top]
        if merge[top]:
            values[n_values - 2] = values[n_values - 2] + values[n_values - 1]
            n_values -= 1
        elif size <= 128:
            values[n_values] = _pairwise_block(a, start, size)
            n_values += 1
        else:
            half = size // 2
            half -= half % 8
            # Popped in reverse: the first half, then the second, then their sum
            seg_lo[top], seg_n[top], merge[top] = start, size, True
            seg_lo[top + 1], seg_n[top + 1], merge[top + 1] = (
                start + half,
                size - half,
                False,
            )
            seg_lo[top + 2], seg_n[top + 2], merge[top + 2] = start, half, False
            top += 3
    return values[0]


@nb.njit(cache=True, inline="always")
def _term_sums(base, row, index, class_step, values, n_terms, theta, sums):
    """Sum over the terms of ``values[row + c * n_terms + t] *
    theta[index[base + t] + c * class_step]`` for every class ``c``: up to
    four classes at once, each one in the order of the terms, so that the
    sums do not wait on each other."""
    n_classes = sums.shape[0]
    base = np.uintp(base)
    c = 0
    while c < n_classes:
        s0 = np.uintp(row + c * n_terms)
        s1, s2, s3 = s0 + np.uintp(n_terms), s0 + np.uintp(2 * n_terms), s0
        j0 = c * class_step
        v0 = v1 = v2 = v3 = 0.0
        if c + 4 <= n_classes:
            s3 = s0 + np.uintp(3 * n_terms)
            for t in range(np.uintp(n_terms)):
                j = np.uintp(index[base + t] + j0)
                v0 += values[s0 + t] * theta[j]
                v1 += values[s1 + t] * theta[j + np.uintp(class_step)]
                v2 += values[s2 + t] * theta[j + np.uintp(2 * class_step)]
                v3 += values[s3 + t] * theta[j + np.uintp(3 * class_step)]
            sums[c], sums[c + 1], sums[c + 2], sums[c + 3] = v0, v1, v2, v3
            c += 4
        elif c + 2 <= n_classes:
            for t in range(np.uintp(n_terms)):
                j = np.uintp(index[base + t] + j0)
                v0 += values[s0 + t] * theta[j]
                v1 += values[s1 + t] * theta[j + np.uintp(class_step)]
            sums[c], sums[c + 1] = v0, v1
            c += 2
        else:
            for t in range(np.uintp(n_terms)):
                v0 += values[s0 + t] * theta[np.uintp(index[base + t] + j0)]
            sums[c] = v0
            c += 1


@nb.njit(cache=True, inline="always")
def _add_term_gradient(base, row, index, class_step, values, n_terms, d, grad):
    """Transpose of :func:`_term_sums`: adds ``values * d[c]`` to the gradient
    of the weight of every term and class, two classes at once."""
    n_classes = d.shape[0]
    base = np.uintp(base)
    c = 0
    while c < n_classes:
        s0 = np.uintp(row + c * n_terms)
        j0 = c * class_step
        d0 = d[c]
        if c + 2 <= n_classes:
            s1 = s0 + np.uintp(n_terms)
            d1 = d[c + 1]
            for t in range(np.uintp(n_terms)):
                j = np.uintp(index[base + t] + j0)
                grad[j] += values[s0 + t] * d0
                grad[j + np.uintp(class_step)] += values[s1 + t] * d1
            c += 2
        else:
            for t in range(np.uintp(n_terms)):
                grad[np.uintp(index[base + t] + j0)] += values[s0 + t] * d0
            c += 1


@nb.njit(**_INTERNAL)
def _component_terms(i, index, class_step, values, n_terms, theta, intercept, u):
    """Scores ``u[c, m]`` of the components for sample ``i``.

    Each one is the sum over the ``n_terms`` terms of the component of
    ``values[k] * theta[index[kb] + c * class_step]``, with
    ``k = ((i * n_classes + c) * n_models + m) * n_terms + t`` and
    ``kb = (i * n_models + m) * n_terms + t`` (the weights of the classes of
    a term are consecutive, or the same one), plus ``intercept[i, c, m]``
    unless it is empty. An empty ``values`` stands for ones, with a single
    term."""
    n_classes, n_models = u.shape
    if values.shape[0] == 0:
        for m in range(n_models):
            j = index[i * n_models + m]
            for c in range(n_classes):
                u[c, m] = theta[np.uintp(j + c * class_step)]
    else:
        for c in range(n_classes):
            row = (i * n_classes + c) * n_models
            shift = c * class_step
            for m in range(n_models):
                start = np.uintp((row + m) * n_terms)
                base = np.uintp((i * n_models + m) * n_terms)
                v = 0.0
                # Unsigned indices: no check for negative ones at every read
                for t in range(np.uintp(n_terms)):
                    v += values[start + t] * theta[np.uintp(index[base + t] + shift)]
                u[c, m] = v
    if intercept.shape[0]:
        for c in range(n_classes):
            for m in range(n_models):
                u[c, m] += intercept[i, c, m]


@nb.njit(cache=True, error_model="numpy", inline="always")
def _log_sum_exp(v, work, pairwise):
    """``log(sum(exp(v)))`` as SciPy's ``logsumexp`` computes it (1.15 on):
    the largest entry ``peak``, found ``k`` times, plus ``log(k)`` plus
    ``log1p`` of the other entries' ``exp(x - peak)`` summed and divided by
    ``k``; the sum in NumPy's pairwise order (``pairwise``, a reduction over
    the last axis) or in order (over another axis). ``work`` holds the terms."""
    n = v.shape[0]
    peak = v[0]
    for j in range(1, n):
        peak = max(peak, v[j])
    count = 0
    for j in range(n):
        count += v[j] == peak
    shift = peak if -np.inf < peak < np.inf else 0.0
    for j in range(n):
        work[j] = 0.0 if v[j] == peak else np.exp(v[j] - shift)
    if pairwise and n >= 8:  # The same order below
        total = 0.0 + _pairwise_sum(work, 0, n)
    else:
        total = 0.0
        for j in range(n):
            total += work[j]
    if count == 1:
        return np.log1p(total) + peak
    if total != 0.0:
        total /= count
    return np.log1p(total) + np.log(count) + peak


@nb.njit(**_INTERNAL)
def _normalize_components(u, column, work):
    """Take from the scores ``u[c, m]`` of every component their log-sum-exp
    over the classes. ``column`` and ``work`` hold a value per class."""
    n_classes, n_models = u.shape
    for m in range(n_models):
        for c in range(n_classes):
            column[c] = u[c, m]
        # NumPy reduces the class axis, not the last one, in order
        norm = _log_sum_exp(column, work, False)
        for c in range(n_classes):
            u[c, m] -= norm


@nb.njit(**_INTERNAL)
def _geometric_pool(i, u, active, share, scores, work):
    """Pooled scores ``sum_m share[m] * u[c, m]`` of sample ``i``, summed as
    NumPy does; ``share`` gets ``active[i]`` over the number of active components (at
    least 1). ``work`` holds a value per component."""
    n_classes, n_models = u.shape
    n_active = 0
    for m in range(n_models):
        n_active += active[i, m]
    for m in range(n_models):
        share[m] = (1.0 if active[i, m] else 0.0) / max(n_active, 1)
    for c in range(n_classes):
        if n_models == 1:
            scores[c] = 0.0 + u[c, 0] * share[0]
            continue
        for m in range(n_models):
            work[m] = u[c, m] * share[m]
        scores[c] = 0.0 + _pairwise_sum(work, 0, n_models)


@nb.njit(cache=True)
def _weighted_geometric_scores(
    index, class_step, values, n_terms, theta, intercept, active, n_classes
):
    """Pooled scores of the geometric weighted ensemble, shape
    (n, n_classes): the mean of the scores of :func:`_component_terms` over
    the active components, 0 for a sample without any. The operations, and
    their order, are those of a sparse product of the terms and the weights
    summed over the components by NumPy, without the arrays of every sample,
    class and component."""
    n, n_models = active.shape
    scores = np.empty((n, n_classes))
    u = np.empty((n_classes, n_models))
    share, work = np.empty(n_models), np.empty(n_models)
    pooled = np.empty(n_classes)
    if n_models == 1 and values.shape[0] and not intercept.shape[0]:
        for i in range(n):
            _term_sums(
                i * n_terms,
                i * n_classes * n_terms,
                index,
                class_step,
                values,
                n_terms,
                theta,
                pooled,
            )
            for c in range(n_classes):
                scores[i, c] = pooled[c] if active[i, 0] else 0.0
        return scores
    for i in range(n):
        _component_terms(i, index, class_step, values, n_terms, theta, intercept, u)
        _geometric_pool(i, u, active, share, pooled, work)
        for c in range(n_classes):
            scores[i, c] = pooled[c]
    return scores


@nb.njit(cache=True)
def _weighted_arithmetic_scores(
    index,
    class_step,
    values,
    n_terms,
    theta,
    intercept,
    active,
    n_classes,
    posterior,
):
    """Pooled scores ``log sum_m exp(u[c, m])`` of the arithmetic weighted
    ensemble, shape (n, n_classes): over the active components, with ``u``
    from :func:`_component_terms`, and 0 for a sample without any. With
    ``posterior`` the scores of every component are normalized over the
    classes first."""
    n, n_models = active.shape
    scores = np.zeros((n, n_classes))
    u = np.empty((n_classes, n_models))
    masked, work = np.empty(n_models), np.empty(n_models)
    column, work_classes = np.empty(n_classes), np.empty(n_classes)
    for i in range(n):
        n_active = 0
        for m in range(n_models):
            n_active += active[i, m]
        if n_active == 0:
            continue
        _component_terms(i, index, class_step, values, n_terms, theta, intercept, u)
        if posterior:
            _normalize_components(u, column, work_classes)
        for c in range(n_classes):
            for m in range(n_models):
                masked[m] = u[c, m] if active[i, m] else -np.inf
            scores[i, c] = _log_sum_exp(masked, work, True)
    return scores


@nb.njit(error_model="numpy", **_INTERNAL)
def _single_objective_rows(
    lo, hi, index, class_step, values, n_terms, theta, intercept, active, Y, loss, grad
):
    """:func:`_objective_rows` of a single component, whose score is that of
    the sample: the model of WeightedNB, WeightedTAN, WeightedKDB and each of
    the modular weights of WeightedAnDE."""
    n_classes = Y.shape[1]
    ones, shifted = values.shape[0] == 0, intercept.shape[0] > 0
    scores, d = np.empty(n_classes), np.empty(n_classes)
    for i in range(lo, hi):
        weight = 0.0
        for c in range(n_classes):
            weight += Y[i, c]
        if weight == 0.0:
            continue
        base, row = i * n_terms, i * n_classes * n_terms
        if ones:
            j = index[i]
            for c in range(n_classes):
                scores[c] = theta[np.uintp(j + c * class_step)]
        else:
            _term_sums(base, row, index, class_step, values, n_terms, theta, scores)
        if shifted:
            for c in range(n_classes):
                scores[c] += intercept[i, c, 0]
        if not active[i, 0]:
            for c in range(n_classes):
                scores[c] = 0.0
        norm = _log_sum_exp(scores, d, True)
        for c in range(n_classes):
            log_prob = scores[c] - norm
            if Y[i, c] > 0.0:
                loss[i * n_classes + c] = log_prob * Y[i, c]
            d[c] = np.exp(log_prob) * weight - Y[i, c]
        if not active[i, 0]:
            continue
        if ones:
            j = index[i]
            for c in range(n_classes):
                grad[np.uintp(j + c * class_step)] += d[c]
        else:
            _add_term_gradient(base, row, index, class_step, values, n_terms, d, grad)


# Inlined, because the call takes longer than a sample with one component
@nb.njit(cache=True, inline="always", error_model="numpy")
def _pool_derivative(
    i,
    u,
    active,
    Y,
    weight,
    geometric,
    posterior,
    share,
    work,
    scores,
    column,
    work_classes,
    loss,
    du,
):
    """Pool the scores ``u[c, m]`` of the components of sample ``i``, of weight
    ``weight``, write its terms of the log-likelihood in ``loss`` and get in
    ``du`` the derivative of the loss with respect to ``u``, which ends
    normalized with ``posterior``. ``share`` and ``work`` hold a value per
    component, and the three that follow one per class."""
    n_classes, n_models = u.shape
    if geometric:
        _geometric_pool(i, u, active, share, scores, work)
    else:
        if posterior:
            _normalize_components(u, column, work_classes)
        # The responsibilities exp(u - score), which add up to one, share
        # their exponentials with the score
        for c in range(n_classes):
            peak = -np.inf
            for m in range(n_models):
                if active[i, m]:
                    peak = max(peak, u[c, m])
            total = 0.0
            for m in range(n_models):
                du[c, m] = 0.0
                if active[i, m] and peak > -np.inf:
                    du[c, m] = np.exp(u[c, m] - peak)
                total += du[c, m]
            if total > 0.0:
                scores[c] = peak + np.log(total)
                for m in range(n_models):
                    du[c, m] /= total
            else:  # No active component, or all of them at -inf
                n_active = 0
                for m in range(n_models):
                    n_active += active[i, m]
                scores[c] = peak if n_active else 0.0
    norm = _log_sum_exp(scores, work_classes, True)
    for c in range(n_classes):
        log_prob = scores[c] - norm
        if Y[i, c] > 0.0:
            loss[i * n_classes + c] = log_prob * Y[i, c]
        dscore = np.exp(log_prob) * weight - Y[i, c]
        if geometric:
            for m in range(n_models):
                du[c, m] = dscore * share[m]
        else:
            for m in range(n_models):
                du[c, m] *= dscore
    if posterior and not geometric:
        # Through log_q = u - logsumexp_c u, with q = exp(log_q) = exp(u)
        for m in range(n_models):
            total = 0.0
            for c in range(n_classes):
                total += du[c, m]
            for c in range(n_classes):
                du[c, m] -= np.exp(u[c, m]) * total


@nb.njit(error_model="numpy", **_INTERNAL)
def _objective_rows(
    lo,
    hi,
    index,
    class_step,
    values,
    n_terms,
    theta,
    intercept,
    active,
    Y,
    geometric,
    posterior,
    loss,
    grad,
):
    """The samples ``lo:hi`` of :func:`_weighted_objective`: the terms of the
    log-likelihood into ``loss``, their gradient added to ``grad``."""
    n_models = active.shape[1]
    n_classes = Y.shape[1]
    ones = values.shape[0] == 0
    u = np.empty((n_classes, n_models))
    du = np.empty((n_classes, n_models))
    share, work = np.empty(n_models), np.empty(n_models)
    scores = np.empty(n_classes)
    column, work_classes = np.empty(n_classes), np.empty(n_classes)
    for i in range(lo, hi):
        weight = 0.0
        for c in range(n_classes):
            weight += Y[i, c]
        if weight == 0.0:
            continue
        _component_terms(i, index, class_step, values, n_terms, theta, intercept, u)
        _pool_derivative(
            i,
            u,
            active,
            Y,
            weight,
            geometric,
            posterior,
            share,
            work,
            scores,
            column,
            work_classes,
            loss,
            du,
        )
        for c in range(n_classes):
            row = (i * n_classes + c) * n_models
            shift = c * class_step
            for m in range(n_models):
                start = np.uintp((row + m) * n_terms)
                base = np.uintp((i * n_models + m) * n_terms)
                d = du[c, m]
                if ones:
                    grad[np.uintp(index[base] + shift)] += d
                else:
                    for t in range(np.uintp(n_terms)):
                        j = np.uintp(index[base + t] + shift)
                        grad[j] += values[start + t] * d


@_Kernel
def _weighted_objective(
    index,
    class_step,
    values,
    n_terms,
    theta,
    intercept,
    active,
    Y,
    geometric,
    posterior,
    n_chunks,
):
    """Conditional negative log-likelihood of the weighted one-hot targets
    ``Y``, shape (n, n_classes), under the scores of
    :func:`_weighted_geometric_scores` (``geometric``) or
    :func:`_weighted_arithmetic_scores`, and its gradient with respect to
    ``theta``. A sample whose row of ``Y`` is zero is left out.

    A single pass over the samples, so that no array of every sample, class
    and component is held. They are split in ``n_chunks`` pieces with a
    gradient each, which the threads share out: the result depends on the
    number of pieces, in the last digits, but not on that of threads."""
    n, n_classes = Y.shape
    loss = np.zeros(n * n_classes)  # Of the sum, taken in NumPy's order
    grads = np.zeros((n_chunks, theta.shape[0]))
    size = (n + n_chunks - 1) // n_chunks
    single = geometric and active.shape[1] == 1
    for t in nb.prange(n_chunks):
        lo, hi = t * size, min(n, (t + 1) * size)
        if single:
            _single_objective_rows(
                lo,
                hi,
                index,
                class_step,
                values,
                n_terms,
                theta,
                intercept,
                active,
                Y,
                loss,
                grads[t],
            )
            continue
        _objective_rows(
            lo,
            hi,
            index,
            class_step,
            values,
            n_terms,
            theta,
            intercept,
            active,
            Y,
            geometric,
            posterior,
            loss,
            grads[t],
        )
    grad = grads[0]
    for t in range(1, n_chunks):
        for j in range(grad.shape[0]):
            grad[j] += grads[t, j]
    return -_pairwise_sum(loss, 0, loss.shape[0]), grad


@nb.njit(cache=True, error_model="numpy")
def _log_softmax(scores):
    """Log-probabilities of the classes from their scores, both of shape
    (n, n_classes). The largest score of a sample is taken from the others
    first: they can all be near ``LOG_ZERO``, where a float has six decimals
    left. A sample with a ``NaN`` or an infinite largest score gets the uniform
    distribution, and any other ``-inf`` the lowest float."""
    n, n_classes = scores.shape
    out = np.empty((n, n_classes))
    uniform = -np.log(n_classes)
    for i in range(n):
        best = 0
        valid = True
        for c in range(n_classes):
            valid &= scores[i, c] == scores[i, c]
            if scores[i, c] > scores[i, best]:
                best = c
        peak = scores[i, best]
        valid &= np.abs(peak) < np.inf
        rest = 0.0
        for c in range(n_classes):
            out[i, c] = scores[i, c] - peak
            if c != best:
                rest += np.exp(out[i, c])
        norm = np.log1p(rest)
        for c in range(n_classes):
            out[i, c] = max(out[i, c] - norm, -_FLOAT_MAX) if valid else uniform
    return out
