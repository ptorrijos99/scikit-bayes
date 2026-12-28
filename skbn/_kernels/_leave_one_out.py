"""Compiled kernels of the weights learned from leave-one-out components
(``rule="map"`` of :class:`skbn.RuleWeightedAnDE`).

The components are evaluated on their own training data, every sample without
its contribution to the counts and the moments that evaluate it. Only the
estimates of its own class change, besides the size of the training data, so
:func:`leave_one_out_joint` gives the joint of the true class and
:func:`add_components` takes the other classes from the fitted model.
"""

# Authors: scikit-bayes developers
# SPDX-License-Identifier: BSD-3-Clause

from typing import NamedTuple

import numba as nb
import numpy as np

from ._runtime import (
    _INLINE,
    _OPTIONS,
    DISCRETE,
    GAUSSIAN,
    _clamp,
    _gaussian_ll,
    _Kernel,
)
from ._states import _DENSE_CELLS_PER_ROW, _augmented_keys, _state_index


class TrainingChildren(NamedTuple):
    """What the estimates of the attributes need, besides the training data
    (``children`` of :func:`leave_one_out_joint`)."""

    # Type of every attribute: IGNORED, DISCRETE or GAUSSIAN
    kind: np.ndarray
    # Number of values of every discrete attribute
    cards: np.ndarray
    # Column of every Gaussian attribute in ``xg``
    gidx: np.ndarray
    # Log-width of the bins of the super-parents, as in SPnDETables
    log_width: np.ndarray
    # Mean and variance of every Gaussian attribute, whatever the class
    pooled_mean: np.ndarray
    pooled_var: np.ndarray
    # Logarithm of its unit
    log_unit: np.ndarray
    # Class-level counts of the value ``v`` of attribute ``j``, at column
    # ``voff[j] + v``, and their sum over the values, at ``[c, j]``
    voff: np.ndarray
    class_count: np.ndarray
    class_total: np.ndarray
    # Class-level weight, mean and variance of every Gaussian attribute, and
    # what is added to that variance
    class_weight: np.ndarray
    class_mean: np.ndarray
    class_var: np.ndarray
    class_epsilon: np.ndarray


@nb.njit(**_INLINE)
def _gaussian_without(x, w, weight, mean, var, epsilon, nu, g, children):
    """Log-density of ``x`` under the Gaussian of a state, or of a class, with
    that ``weight``, ``mean`` and (biased) ``var``, after removing from it the
    value ``x`` itself with weight ``w``."""
    pooled = children.pooled_var[g]
    left = weight - w
    if left > 1e-9:
        diff = x - mean
        rest = max(weight * var - w * diff * diff * weight / left, 0.0) / left
        mu = mean - w * diff / left
    else:  # It was the only one
        left, mu, rest = 0.0, children.pooled_mean[g], pooled
    rest += epsilon
    if nu > 0.0:
        rest = (left * rest + nu * (pooled + epsilon)) / (left + nu)
    norm = np.log(2.0 * np.pi * rest) - 2.0 * children.log_unit[g]
    return _gaussian_ll(x, mu, rest, norm)


@nb.njit(**_OPTIONS)
def _cells(index, column, card, n_states):
    """Cell of the value of a child and the state of every training row, -1
    when either is missing, and the number of cells: that of the states times
    the values, or that of those that occur when there are too many."""
    n, size = index.shape[0], n_states * card
    cell = np.empty(n, dtype=np.int64)
    for r in range(n):
        v = column[r]
        cell[r] = index[r] * card + v if index[r] >= 0 and v >= 0 else -1
    if size > _DENSE_CELLS_PER_ROW * n + 1024:
        found, cell = _state_index(cell, size)
        size = found.shape[0]
    return cell, size


@nb.njit(**_OPTIONS)
def _add_discrete_child(
    value, y, index, empty, w, hits, column, j, n_states, alpha, backoff, children
):
    """Add to ``value`` the log-conditional of the discrete child ``j`` of
    every training row, without the row in the counts. ``w`` is empty when
    unweighted, and ``hits`` holds the logarithms of the integer counts."""
    card, first = children.cards[j], children.voff[j]
    smooth = alpha * card
    weighted = w.shape[0] > 0
    cell, size = _cells(index, column, card, n_states)
    count, total = np.zeros(size), np.zeros(n_states)
    for r in range(cell.shape[0]):
        if cell[r] >= 0:
            weight = w[r] if weighted else 1.0
            count[cell[r]] += weight
            total[index[r]] += weight
    log_total = np.log(np.maximum(total - 1.0, 0.0) + smooth)
    for r in range(cell.shape[0]):
        if cell[r] < 0:
            continue
        s, own = index[r], min(w[r], 1.0) if weighted else 1.0
        if empty[s] and backoff:
            c = y[r]
            ll = np.log(children.class_count[c, first + column[r]] - own + alpha)
            ll -= np.log(children.class_total[c, j] - own + smooth)
        elif empty[s]:
            ll = -np.log(card)
        elif weighted:
            ll = np.log(count[cell[r]] - own + alpha) - np.log(total[s] - own + smooth)
        else:
            ll = hits[int(count[cell[r]]) - 1] - log_total[s]
        value[r] += _clamp(ll)


@nb.njit(**_OPTIONS)
def _add_gaussian_child(
    value, y, index, empty, w, xg, g, n_states, backoff, nu, epsilon, children
):
    """:func:`_add_discrete_child` for the Gaussian child of column ``g``."""
    weighted = w.shape[0] > 0
    n = index.shape[0]
    weight, mean, var = np.zeros(n_states), np.zeros(n_states), np.zeros(n_states)
    for r in range(n):
        s, x = index[r], xg[r, g]
        if s >= 0 and x == x:
            own = w[r] if weighted else 1.0
            weight[s] += own
            mean[s] += own * x
    for s in range(n_states):
        mean[s] /= max(weight[s], 1e-300)
    for r in range(n):
        s, x = index[r], xg[r, g]
        if s >= 0 and x == x:
            var[s] += (w[r] if weighted else 1.0) * (x - mean[s]) ** 2
    for s in range(n_states):
        var[s] /= max(weight[s], 1e-300)
    for r in range(n):
        s, x = index[r], xg[r, g]
        if s < 0 or x != x:
            continue
        size, mu, spread, added = weight[s], mean[s], var[s], epsilon
        if empty[s] and backoff:
            c = y[r]
            size, mu = children.class_weight[c, g], children.class_mean[c, g]
            spread, added = children.class_var[c, g], children.class_epsilon[g]
        own = min(w[r], 1.0) if weighted else 1.0
        value[r] += _gaussian_without(x, own, size, mu, spread, added, nu, g, children)


@_Kernel
def leave_one_out_joint(
    y,
    pcodes_t,
    codes_t,
    xg,
    sw,
    parents,
    strides,
    n_combos,
    n_classes,
    alpha,
    min_count,
    backoff,
    nu,
    epsilon,
    children,
):
    """Log-joint ``log P_m(y_r, x_r)`` of every training sample ``r`` under the
    component ``m`` fitted without it, shape (n, n_models), whether the
    component takes part in the prediction of the sample, and the training
    weight of every component.

    ``pcodes_t`` and ``codes_t`` are the codes of the training samples as
    parents and as children, transposed and negative when missing, and ``sw``
    is empty when unweighted. A sample of weight ``w`` stands for ``w``
    samples, of which one is removed. ``epsilon`` is added to the variances
    of every component, shape (n_models, n_gaussian). The cut-points of the
    super-parents and the pooled moments are those of all the samples.
    """
    n_features, n = codes_t.shape
    n_models, n_dep = parents.shape
    weighted = sw.shape[0] > 0
    out = np.empty((n, n_models))
    active = np.zeros((n, n_models), dtype=np.bool_)
    totals = np.zeros(n_models)
    hits = np.log(np.arange(0 if weighted else n + 1) + alpha)
    for m in nb.prange(n_models):
        keys = _augmented_keys(y, pcodes_t, parents[m], strides[m], n_combos[m])
        states, index = _state_index(keys, n_classes * n_combos[m])
        n_states = states.shape[0]
        for r in range(n):  # Now those of the parent instantiations
            keys[r] = keys[r] % n_combos[m] if keys[r] >= 0 else -1
        instantiations, at = _state_index(keys, n_combos[m])
        freq = np.zeros(instantiations.shape[0])
        weight, n_rows = np.zeros(n_states), np.zeros(n_states, dtype=np.int64)
        size = 0.0
        for r in range(n):
            if index[r] >= 0:
                w = sw[r] if weighted else 1.0
                n_rows[index[r]] += 1
                weight[index[r]] += w
                freq[at[r]] += w
                size += w
        # The states that the sample leaves without any other
        empty = (n_rows == 1) & (weight <= 1.0)
        cells = alpha * n_classes * n_combos[m]
        value = np.zeros(n)
        for r in range(n):
            s, w = index[r], min(sw[r], 1.0) if weighted else 1.0
            if s < 0:
                continue
            left = 0.0 if empty[s] else weight[s] - w
            value[r] = np.log(left + alpha) - np.log(size - w + cells)
            for q in range(n_dep):
                p = parents[m, q]
                if pcodes_t[p, r] < children.log_width.shape[1]:
                    value[r] -= children.log_width[p, pcodes_t[p, r]]
        q = 0
        for j in range(n_features):
            while q < n_dep and parents[m, q] < j:
                q += 1
            if q < n_dep and parents[m, q] == j:
                continue
            if children.kind[j] == DISCRETE and children.cards[j] > 1:
                _add_discrete_child(
                    value,
                    y,
                    index,
                    empty,
                    sw,
                    hits,
                    codes_t[j],
                    j,
                    n_states,
                    alpha,
                    backoff,
                    children,
                )
            elif children.kind[j] == GAUSSIAN:
                g = children.gidx[j]
                _add_gaussian_child(
                    value,
                    y,
                    index,
                    empty,
                    sw,
                    xg,
                    g,
                    n_states,
                    backoff,
                    nu,
                    epsilon[m, g],
                    children,
                )
        totals[m] = size
        for r in range(n):
            out[r, m] = value[r]
            if index[r] >= 0:
                w = min(sw[r], 1.0) if weighted else 1.0
                active[r, m] = freq[at[r]] - w >= min_count
    return out, active, totals


@_Kernel
def add_components(
    true,
    both,
    takes_part,
    peaks,
    first_row,
    first,
    scores,
    joint,
    active,
    y,
    sw,
    size,
    cells,
):
    """Add a block of components, the columns from ``first`` on, to the
    likelihoods of a block of samples, from ``first_row`` on.

    ``scores`` are the log-joints of the fitted components, shape
    (n_block, n_classes, n_models), and ``joint`` and ``active`` those of
    :func:`leave_one_out_joint` for all the samples, with the training weight
    ``size`` of the components and what the smoothing adds to it, ``cells``.
    With ``both``, of shape (n, n_components), ``true[r, m]`` gets
    ``P_m(y_r, x_r)`` and ``both[r, m]`` gets ``P_m(x_r)``; when it is empty,
    ``true[r, m]`` gets ``P_m(y_r | x_r)`` and ``takes_part[r, m]`` whether
    there is one. Every row is divided by its largest value, whose logarithm
    is in ``peaks``, so that it fits in single precision.
    """
    n_block, n_classes, n_models = scores.shape
    joints = both.shape[0] > 0
    for i in nb.prange(n_block):
        r = first_row + i
        w = min(sw[r], 1.0) if sw.shape[0] else 1.0
        values = np.full((2, n_models), -np.inf)
        for m in range(n_models):
            if not active[r, m]:
                continue
            shift = np.log(size[m] + cells[m]) - np.log(size[m] - w + cells[m])
            peak = joint[r, m]
            for c in range(n_classes):
                if c != y[r]:
                    peak = max(peak, scores[i, c, m] + shift)
            if peak == -np.inf:
                continue
            total = np.exp(joint[r, m] - peak)
            for c in range(n_classes):
                if c != y[r]:
                    total += np.exp(scores[i, c, m] + shift - peak)
            total = peak + np.log(total)
            values[0, m] = joint[r, m] - (0.0 if joints else total)
            values[1, m] = total
            if not joints:
                takes_part[r, first + m] = True
        for t in range(2 if joints else 1):
            table = both if t else true
            peak = values[t].max()
            if peak > peaks[r, t]:
                if first and peaks[r, t] > -np.inf:
                    scale = np.exp(peaks[r, t] - peak)
                    for m in range(first):
                        table[r, m] *= scale
                peaks[r, t] = peak
            for m in range(n_models):
                gap = values[t, m] - peaks[r, t]
                table[r, first + m] = np.exp(gap) if gap > -np.inf else 0.0


@_Kernel
def mixture_objective(w, true, both, takes_part, sw, n_pieces):
    """Conditional negative log-likelihood of the mixture of components with
    weights ``w``, up to a constant, and its gradient with respect to ``w``,
    from the tables of :func:`add_components`. The samples whose class has
    probability zero in every component are left out."""
    n, n_models = true.shape
    joints = both.shape[0] > 0
    loss, grad = np.zeros(n_pieces), np.zeros((n_pieces, n_models))
    for p in nb.prange(n_pieces):
        g = np.zeros(n_models)
        for r in range(n * p // n_pieces, n * (p + 1) // n_pieces):
            a = b = 0.0
            for m in range(n_models):
                a += true[r, m] * w[m]
            if joints:
                for m in range(n_models):
                    b += both[r, m] * w[m]
            else:
                for m in range(n_models):
                    b += takes_part[r, m] * w[m]
            if not (a > 0.0 and b > 0.0):
                continue
            s = sw[r] if sw.shape[0] else 1.0
            loss[p] += s * (np.log(b) - np.log(a))
            a, b = s / a, s / b
            if joints:
                for m in range(n_models):
                    g[m] += both[r, m] * b - true[r, m] * a
            else:
                for m in range(n_models):
                    g[m] += takes_part[r, m] * b - true[r, m] * a
        for m in range(n_models):
            grad[p, m] = g[m]
    value, total = 0.0, np.zeros(n_models)
    for p in range(n_pieces):
        value += loss[p]
        for m in range(n_models):
            total[m] += grad[p, m]
    return value, total
