"""Compiled kernels of the fit of the discriminative weights of WeightedAnDE.

The objective is evaluated once per iteration on every training sample, class
and component, and with factor weights on every factor too. A design that
holds a value for each of them is what limited the size of the data. Here:

- :func:`cells_objective` takes the factor weights. The factors of the training
  samples repeat, because that of a discrete attribute depends only on its value
  and on those of the super-parents, so each distinct one (a *cell*) is stored
  once, and the cells of a sample are found from its value codes. The Gaussian
  factors are evaluated from the parameters of the model.
- :func:`weighted_mixture_objective` takes a weight per component in the arithmetic
  mean, which is linear in the weights. It reads the probabilities, instead of
  their logarithms, in single precision and divided by the largest of every
  mean, and only two per sample and component, whatever the number of classes,
  when the weights do not depend on the class.
"""

# Authors: scikit-bayes developers
# SPDX-License-Identifier: BSD-3-Clause

from typing import NamedTuple

import numba as nb
import numpy as np

from ._runtime import _INTERNAL, _find, _gaussian_ll, _Kernel
from ._spnde import _find_states
from ._states import _state_index
from ._weighted import _pairwise_sum, _pool_derivative

# Samples in a block. The states of a component are read again by the other
# samples of the block, so a small one is slower; but it keeps the factors of
# all its samples, up to these values
_BLOCK_SAMPLES = 32
_BLOCK_VALUES = 1 << 22


class FactorCells(NamedTuple):
    """The factors of the training samples of an ensemble (``cells`` of
    :func:`cells_objective`).

    The factors of a component are ordered: the root, the discrete attributes
    and the Gaussian ones. With ``key`` the parent instantiation of a sample in
    component ``m`` and ``code`` the value of the attribute (0 for the root),
    the cell of one of the first ``n_discrete[m]`` factors ``t`` is
    ``offset[m, t] + key * card[m, t] + code``; or, when that grid would take
    more memory than the samples, ``offset[m, t] + index[slot[m, t], i]``. The
    cells of a component are consecutive: an empty one for the missing values,
    those of the root and those of the other factors. The arrays of the samples
    have them in the columns, because each factor goes over a block of them.

    A Gaussian factor is evaluated at every sample, from the parameters of its
    state. The cell of the root, counted from ``first_state[m]``, is the row of
    ``state`` and ``gaussian_weight``, and all the Gaussian attributes of a
    sample are evaluated together, those of ``xg`` in the columns."""

    # Value code of every attribute and sample, -1 when it is missing
    codes: np.ndarray
    # The same as super-parents
    pcodes: np.ndarray
    # Super-parents and their strides in the key, one row per component
    parents: np.ndarray
    strides: np.ndarray
    # Attribute of every factor, shape (n_models, n_terms), -1 for the root
    child: np.ndarray
    # Its place among the factors of :func:`component_scores`
    term: np.ndarray
    # Number of factors of every component before the Gaussian ones
    n_discrete: np.ndarray
    offset: np.ndarray
    card: np.ndarray
    slot: np.ndarray
    index: np.ndarray
    # Weight of class 0 of every cell
    weight: np.ndarray
    # Value of every cell for every class
    value: np.ndarray
    # First root of every component in the two arrays that follow, and the end
    first_state: np.ndarray
    # Row in ``mean``, ``var`` and ``logn`` of every root and class
    state: np.ndarray
    # Weight of class 0 of every Gaussian attribute under every root
    gaussian_weight: np.ndarray
    # What multiplies its log-density in every component: 0 when it is one of
    # the super-parents
    gaussian_scale: np.ndarray
    # Column of every Gaussian attribute, or -1
    gidx: np.ndarray
    xg: np.ndarray
    # Parameters of every augmented state and Gaussian attribute, followed by
    # those of the unseen states of every class
    mean: np.ndarray
    var: np.ndarray
    logn: np.ndarray
    # Added to the score of every class and component; or empty
    intercept: np.ndarray


@nb.njit(cache=True, inline="always")
def _block_cells(first, m, rows, n_rows, n_terms, cells, keys, ids):
    """The cells, in ``ids[t, a]``, of the first ``n_terms`` factors of the
    samples ``first + rows[:n_rows]`` in component ``m``."""
    keys[:n_rows] = 0
    for q in range(cells.parents.shape[1]):
        codes, stride = cells.pcodes[cells.parents[m, q]], cells.strides[m, q]
        for a in range(n_rows):
            keys[a] += codes[np.uintp(first + rows[a])] * stride
    empty = cells.offset[m, 0] - 1
    for t in range(n_terms):
        offset, card = cells.offset[m, t], cells.card[m, t]
        if cells.slot[m, t] >= 0:
            index = cells.index[cells.slot[m, t]]
            for a in range(n_rows):
                k = np.int64(index[np.uintp(first + rows[a])])
                ids[t, a] = offset + k if k >= 0 else empty
        elif t == 0:
            for a in range(n_rows):
                ids[t, a] = offset + keys[a]
        else:
            codes = cells.codes[cells.child[m, t]]
            for a in range(n_rows):
                code = np.int64(codes[np.uintp(first + rows[a])])
                ids[t, a] = offset + keys[a] * card + code if code >= 0 else empty


@nb.njit(cache=True)
def _distinct_cells(keys, code, card, grid, out):
    """Write in ``out`` the sorted distinct cells ``keys * card + code``, in
    ``[0, grid)``, of the samples without a negative key or code, and return how
    many there are. An empty ``code`` stands for zeros."""
    n = keys.shape[0]
    if code.shape[0]:
        own = np.empty(n, dtype=np.int64)
        for i in range(n):
            own[i] = keys[i] * card + code[i] if keys[i] >= 0 and code[i] >= 0 else -1
    else:
        own = keys
    if grid > 8 * n + 1024:
        states, _ = _state_index(own, grid)
        out[: states.shape[0]] = states
        return states.shape[0]
    seen = np.zeros(grid + 1, dtype=np.uint8)
    for i in range(n):
        seen[own[i]] = 1  # The last place is that of -1
    found = 0
    for k in range(grid):
        if seen[k]:
            out[found] = k
            found += 1
    return found


@_Kernel
def component_cells(keys, codes, child, card, n_keys):
    """The cells ``keys * card[t] + codes[child[t]]`` of every factor ``t`` of a
    component that occur in the samples, sorted: how many there are in each
    factor, and those of all of them one after another. A negative key or code
    is a missing value, and a negative ``child`` is the root, without a code."""
    n, n_terms = keys.shape[0], child.shape[0]
    first = np.zeros(n_terms + 1, dtype=np.int64)
    for t in range(n_terms):
        first[t + 1] = first[t] + min(n, n_keys * card[t])
    found = np.zeros(n_terms, dtype=np.int64)
    cells = np.empty(first[n_terms], dtype=np.int64)
    for t in nb.prange(n_terms):
        n_codes = n if child[t] >= 0 else 0
        found[t] = _distinct_cells(
            keys,
            codes[max(child[t], 0), :n_codes],
            card[t],
            n_keys * card[t],
            cells[first[t] : first[t + 1]],
        )
    n_found = 0
    for t in range(n_terms):
        n_found += found[t]
    out = np.empty(n_found, dtype=np.int64)
    at = 0
    for t in range(n_terms):
        for k in range(found[t]):
            out[at + k] = cells[first[t] + k]
        at += found[t]
    return found, out


@nb.njit(**_INTERNAL)
def _weigh_component(
    m,
    cells,
    size,
    states,
    first_of_slot,
    base_keys,
    bounds,
    offsets,
    value_stride,
    parent_stride,
    per_key,
):
    """The component ``m`` of :func:`weigh_cells`."""
    n_terms, n_discrete = cells.child.shape[1], cells.n_discrete[m]
    for t in range(n_discrete):
        u, slot, card = cells.term[m, t], cells.slot[m, t], cells.card[m, t]
        lo, hi = bounds[m, u], bounds[m, u + 1]
        for k in range(size[m, t]):
            state = states[first_of_slot[slot] + k] if slot >= 0 else k
            if t == 0:
                key = state * value_stride[m, u]
            else:
                key = state % card * value_stride[m, u]
                key += state // card * parent_stride[m, u]
            at = _find(base_keys, lo, hi, offsets[m, u] + key)
            cells.weight[cells.offset[m, t] + k] = max(at, 0) * per_key
    if n_discrete == n_terms:
        return
    slot = cells.slot[m, 0]
    for k in range(size[m, 0]):
        state = states[first_of_slot[slot] + k] if slot >= 0 else k
        for t in range(n_discrete, n_terms):
            u, g = cells.term[m, t], cells.gidx[cells.child[m, t]]
            key = offsets[m, u] + state * parent_stride[m, u]
            at = _find(base_keys, bounds[m, u], bounds[m, u + 1], key)
            cells.gaussian_weight[cells.first_state[m] + k, g] = max(at, 0) * per_key


@_Kernel
def weigh_cells(
    cells,
    size,
    states,
    first_of_slot,
    base_keys,
    bounds,
    offsets,
    value_stride,
    parent_stride,
    per_key,
):
    """Give the cells their weight of class 0, that of the key
    ``offsets + value * value_stride + parent * parent_stride`` among
    ``base_keys[bounds[m, t] : bounds[m, t + 1]]``. The value of the root is the
    parent instantiation, and that of a Gaussian factor is 0. ``states`` has the
    place in its grid of the cells of every factor with a slot."""
    for m in nb.prange(cells.child.shape[0]):
        _weigh_component(
            m,
            cells,
            size,
            states,
            first_of_slot,
            base_keys,
            bounds,
            offsets,
            value_stride,
            parent_stride,
            per_key,
        )


@_Kernel
def store_cells(first, factors, active, cells, inputs, tables, min_count, backoff):
    """Fill the cells of the samples from ``first`` on, given their factors, of
    :func:`component_scores`."""
    n, n_classes, n_models, n_terms = factors.shape
    ids, keys = np.empty((n_terms, n), dtype=np.int64), np.empty(n, dtype=np.int64)
    no_skip = np.zeros(inputs.codes.shape[1], dtype=np.bool_)
    act = np.empty(n, dtype=np.bool_)
    states = np.empty((n, n_classes), dtype=np.int64)
    n_states = cells.mean.shape[0] - n_classes
    for m in range(n_models):
        rows = np.flatnonzero(active[:, m])
        n_discrete = cells.n_discrete[m]
        _block_cells(first, m, rows, rows.shape[0], n_discrete, cells, keys, ids)
        if n_discrete < n_terms:
            _find_states(0, m, inputs, tables, no_skip, min_count, act, states)
            for a in range(rows.shape[0]):
                at = cells.first_state[m] + ids[0, a] - cells.offset[m, 0]
                for c in range(n_classes):
                    s = states[rows[a], c]
                    cells.state[at, c] = s if s >= 0 else n_states + c
        for t in range(n_discrete):
            for a in range(rows.shape[0]):
                k = ids[t, a]
                if k < cells.offset[m, 0]:
                    continue
                for c in range(n_classes):
                    cells.value[k, c] = factors[rows[a], c, m, cells.term[m, t]]


@nb.njit(cache=True, inline="always")
def _dot(a, b):
    """Dot product with four partial sums, which do not wait on each other."""
    n = np.uintp(a.shape[0])
    s0 = s1 = s2 = s3 = 0.0
    m = np.uintp(0)
    while m + np.uintp(4) <= n:
        s0 += a[m] * b[m]
        s1 += a[m + np.uintp(1)] * b[m + np.uintp(1)]
        s2 += a[m + np.uintp(2)] * b[m + np.uintp(2)]
        s3 += a[m + np.uintp(3)] * b[m + np.uintp(3)]
        m += np.uintp(4)
    while m < n:
        s0 += a[m] * b[m]
        m += np.uintp(1)
    return (s0 + s1) + (s2 + s3)


@nb.njit(error_model="numpy", **_INTERNAL)
def _component_block(
    first, m, rows, n_rows, cells, weighted, by_root, keys, ids, dens, total
):
    """Scores ``total[c, a]`` in component ``m`` of the samples of
    :func:`_block_cells`, whose cells go to ``ids`` and the log-densities of the
    Gaussian attributes to ``dens[a, c]``, given the cells and the Gaussian
    attributes under every root by their weights."""
    n_classes, n_discrete = total.shape[0], cells.n_discrete[m]
    _block_cells(first, m, rows, n_rows, n_discrete, cells, keys, ids)
    total[:, :n_rows] = 0.0
    for t in range(n_discrete):
        at = ids[t]
        for c in range(n_classes):
            out = total[c]
            for a in range(n_rows):
                out[a] += weighted[np.uintp(at[a]), c]
    if n_discrete == ids.shape[0]:
        return
    shift = cells.first_state[m] - cells.offset[m, 0]
    for a in range(n_rows):
        x, root = cells.xg[first + rows[a]], shift + ids[0, a]
        for c in range(n_classes):
            s, own = cells.state[root, c], dens[a, c]
            mean, var, logn = cells.mean[s], cells.var[s], cells.logn[s]
            for g in range(own.shape[0]):
                own[g] = _gaussian_ll(x[g], mean[g], var[g], logn[g])
            total[c, a] += _dot(own, by_root[root, c])


@nb.njit(error_model="numpy", **_INTERNAL)
def _cells_rows(
    lo,
    hi,
    cells,
    weighted,
    by_root,
    active,
    Y,
    geometric,
    posterior,
    loss,
    grad,
    grad_root,
):
    """The samples ``lo:hi`` of :func:`cells_objective`: the terms of the
    log-likelihood into ``loss``, and into ``grad`` and ``grad_root`` the
    gradient with respect to ``weighted`` and ``by_root``."""
    n_classes = Y.shape[1]
    n_models, n_terms = cells.child.shape
    # The cells of a block are kept between the scores and the gradient
    n_values = n_models * n_terms * n_classes
    size = max(4, min(_BLOCK_SAMPLES, _BLOCK_VALUES // n_values))
    ids = np.empty((n_models, n_terms, size), dtype=np.int64)
    dens = np.empty((n_models, size, n_classes, by_root.shape[2]))
    u = np.zeros((size, n_classes, n_models))
    du = np.empty((size, n_classes, n_models))
    share, work = np.empty(n_models), np.empty(n_models)
    total, scores = np.empty((n_classes, size)), np.empty(n_classes)
    column, work_classes = np.empty(n_classes), np.empty(n_classes)
    keys, rows = np.empty(size, dtype=np.int64), np.empty(size, dtype=np.int64)
    weight = np.empty(size)
    for first in range(lo, hi, size):
        n_block = min(size, hi - first)
        for b in range(n_block):
            weight[b] = 0.0
            for c in range(n_classes):
                weight[b] += Y[first + b, c]
        for m in range(n_models):
            n_rows = 0
            for b in range(n_block):
                if active[first + b, m] and weight[b] != 0.0:
                    rows[n_rows] = b
                    n_rows += 1
                else:
                    u[b, :, m] = 0.0
            _component_block(
                first,
                m,
                rows,
                n_rows,
                cells,
                weighted,
                by_root,
                keys,
                ids[m],
                dens[m],
                total,
            )
            for c in range(n_classes):
                shift = cells.intercept[c, m] if cells.intercept.shape[0] else 0.0
                for a in range(n_rows):
                    u[rows[a], c, m] = total[c, a] + shift
        for b in range(n_block):
            if weight[b] != 0.0:
                _pool_derivative(
                    first + b,
                    u[b],
                    active,
                    Y,
                    weight[b],
                    geometric,
                    posterior,
                    share,
                    work,
                    scores,
                    column,
                    work_classes,
                    loss,
                    du[b],
                )
        for m in range(n_models):
            n_rows = 0
            for b in range(n_block):
                if active[first + b, m] and weight[b] != 0.0:
                    for c in range(n_classes):
                        total[c, n_rows] = du[b, c, m]
                    n_rows += 1
            for t in range(cells.n_discrete[m]):
                at = ids[m, t]
                for c in range(n_classes):
                    d = total[c]
                    for a in range(n_rows):
                        grad[np.uintp(at[a]), c] += d[a]
            if cells.n_discrete[m] == n_terms:
                continue
            shift = cells.first_state[m] - cells.offset[m, 0]
            for a in range(n_rows):
                for c in range(n_classes):
                    out, own = grad_root[shift + ids[m, 0, a], c], dens[m, a, c]
                    d = total[c, a]
                    for g in range(out.shape[0]):
                        out[g] += own[g] * d


@nb.njit(cache=True)
def _add_to(total, piece):
    total, piece = total.ravel(), piece.ravel()  # Views, as both are contiguous
    for k in range(total.shape[0]):
        total[k] += piece[k]


@_Kernel
def cells_objective(
    cells, step, theta, active, Y, geometric, posterior, n_chunks, n_threads
):
    """:func:`_weighted_objective` of the factor weights, from the
    :class:`FactorCells` of the training samples. The cells are multiplied by
    their weights once, before the samples, and so is their gradient after
    them. The gradient of each of the ``n_chunks`` pieces takes as much as the
    cells, so only ``n_threads`` of them are held at once."""
    n, n_classes = Y.shape
    n_cells = cells.weight.shape[0]
    weighted = np.empty((n_cells, n_classes))
    for k in range(n_cells):
        for c in range(n_classes):
            weighted[k, c] = cells.value[k, c] * theta[cells.weight[k] + c * step]
    n_roots, n_gauss = cells.gaussian_weight.shape
    by_root = np.empty((n_roots, n_classes, n_gauss))
    scale = np.empty((n_roots, n_gauss))
    for m in range(cells.child.shape[0]):
        for k in range(cells.first_state[m], cells.first_state[m + 1]):
            for g in range(n_gauss):
                scale[k, g] = cells.gaussian_scale[m, g]
                for c in range(n_classes):
                    w = theta[cells.gaussian_weight[k, g] + c * step]
                    by_root[k, c, g] = scale[k, g] * w
    loss = np.zeros(n * n_classes)
    width = min(n_chunks, n_threads)
    grads = np.zeros((width, n_cells, n_classes))
    grads_root = np.zeros((width, n_roots, n_classes, n_gauss))
    total, total_root = grads[0], grads_root[0]
    if n_chunks > width:
        total, total_root = np.zeros(total.shape), np.zeros(total_root.shape)
    size = (n + n_chunks - 1) // n_chunks
    for first in range(0, n_chunks, width):
        n_pieces = min(width, n_chunks - first)
        for p in nb.prange(n_pieces):
            if first > 0:
                grads[p] = 0.0
                grads_root[p] = 0.0
            lo = min(n, (first + p) * size)
            _cells_rows(
                lo,
                min(n, lo + size),
                cells,
                weighted,
                by_root,
                active,
                Y,
                geometric,
                posterior,
                loss,
                grads[p],
                grads_root[p],
            )
        # The pieces are added in order, whatever the number of threads
        for p in range(0 if n_chunks > width else 1, n_pieces):
            _add_to(total, grads[p])
            _add_to(total_root, grads_root[p])
    grad = np.zeros(theta.shape[0])
    for k in range(n_cells):
        for c in range(n_classes):
            grad[cells.weight[k] + c * step] += cells.value[k, c] * total[k, c]
    for k in range(n_roots):
        for c in range(n_classes):
            for g in range(n_gauss):
                weight = cells.gaussian_weight[k, g] + c * step
                grad[weight] += scale[k, g] * total_root[k, c, g]
    return -_pairwise_sum(loss, 0, loss.shape[0]), grad


@_Kernel
def expand_cells(cells, rows, values, index):
    """The factors ``values``, shape (n_rows, n_classes, 1, n_terms), and the
    weights of class 0 ``index``, shape (n_rows, 1, n_terms), of the samples
    ``rows`` in the first component of ``cells``, for
    :func:`_weighted_objective`."""
    n_classes, n_terms = values.shape[1], values.shape[3]
    size = max(8, min(4096, (1 << 16) // (n_terms * n_classes)))
    n_discrete = cells.n_discrete[0]
    n_blocks = (rows.shape[0] + size - 1) // size
    ones = np.ones(cells.value.shape)
    n_roots, n_gauss = cells.gaussian_weight.shape
    by_root = np.ones((n_roots, n_classes, n_gauss))
    shift = cells.first_state[0] - cells.offset[0, 0]
    for b in nb.prange(n_blocks):
        lo, hi = b * size, min(rows.shape[0], (b + 1) * size)
        ids = np.empty((n_terms, size), dtype=np.int64)
        keys = np.empty(size, dtype=np.int64)
        dens = np.empty((size, n_classes, n_gauss))
        total = np.empty((n_classes, size))
        _component_block(
            0, 0, rows[lo:hi], hi - lo, cells, ones, by_root, keys, ids, dens, total
        )
        for t in range(n_discrete):
            at = cells.term[0, t]
            for a in range(hi - lo):
                index[lo + a, 0, at] = cells.weight[ids[t, a]]
                for c in range(n_classes):
                    values[lo + a, c, 0, at] = cells.value[ids[t, a], c]
        for t in range(n_discrete, n_terms):
            at, g = cells.term[0, t], cells.gidx[cells.child[0, t]]
            scale = cells.gaussian_scale[0, g]
            for a in range(hi - lo):
                index[lo + a, 0, at] = cells.gaussian_weight[shift + ids[0, a], g]
                for c in range(n_classes):
                    values[lo + a, c, 0, at] = scale * dens[a, c, g]


# What the rows of the table of a mixture hold for a sample: the joint of its
# class and that of all the classes, when they share the weights; the joint of
# every class; or the joint of every class next to the largest of the component,
# for the posteriors, and again that of its own, which can be too small
OWN_JOINT, JOINTS, POSTERIORS = 0, 1, 2


@_Kernel
def store_mixture(scores, active, y, first, kind, table, peaks):
    """Write the rows from ``first`` on of the ``table`` of
    :func:`weighted_mixture_objective`, from the log-joints of a block of samples, shape
    (n_block, n_classes, n_models). Every row is divided by its largest value,
    whose logarithm goes to ``peaks``."""
    n, n_classes, n_models = scores.shape
    for i in nb.prange(n):
        r = first + i
        rows = np.full((table.shape[1], n_models), -np.inf)
        for m in range(n_models):
            if not active[i, m]:
                continue
            peak = scores[i, :, m].max()
            if peak == -np.inf:
                continue
            if kind == JOINTS:
                rows[:, m] = scores[i, :, m]
                continue
            if kind == POSTERIORS:
                for c in range(n_classes):
                    rows[c, m] = scores[i, c, m] - peak
                rows[n_classes, m] = scores[i, y[r], m] - peak
                continue
            total = 0.0
            for c in range(n_classes):
                total += np.exp(scores[i, c, m] - peak)
            rows[0, m], rows[1, m] = scores[i, y[r], m], peak + np.log(total)
        for k in range(rows.shape[0]):
            peak = rows[k].max()
            if kind == POSTERIORS and k < n_classes:
                peak = 0.0  # The components keep the scale of their classes
            peaks[r, k] = peak
            for m in range(n_models):
                gap = rows[k, m] - peak
                table[r, k, m] = np.exp(gap) if gap > -np.inf else 0.0


@nb.njit(error_model="numpy", **_INTERNAL)
def _mixture_row(table, peaks, kind, y, weight, w, grad, sums, scores, own):
    """Loss of a sample with the weights ``w`` of its components, one row, or
    one per class when they depend on it, and its gradient added to ``grad``."""
    n_rows, n_models = table.shape
    if kind == OWN_JOINT:
        a, b = _dot(table[0], w[0]), _dot(table[1], w[0])
        if not (a > 0.0 and b > 0.0):
            return 0.0
        for m in range(np.uintp(n_models)):
            grad[0, m] += table[1, m] * (weight / b) - table[0, m] * (weight / a)
        return weight * (np.log(b) + peaks[1] - np.log(a) - peaks[0])

    if kind == JOINTS:
        peak = -np.inf
        for c in range(n_rows):
            sums[c] = _dot(table[c], w[c])
            scores[c] = np.log(sums[c]) + peaks[c] if sums[c] > 0.0 else -np.inf
            peak = max(peak, scores[c])
        if scores[y] == -np.inf:
            return 0.0
        norm = 0.0
        for c in range(n_rows):
            norm += np.exp(scores[c] - peak)
        for c in range(n_rows):
            if not sums[c] > 0.0:
                continue
            d = np.exp(scores[c] - peak) / norm - (1.0 if c == y else 0.0)
            d *= weight / sums[c]
            for m in range(np.uintp(n_models)):
                grad[c, m] += table[c, m] * d
        return weight * (peak + np.log(norm) - scores[y])

    n_classes, n_active, total = n_rows - 1, 0, 0.0
    for m in range(n_models):
        own[m] = 0.0
        for c in range(n_classes):
            own[m] += table[c, m] * w[c, m]
        if own[m] > 0.0:
            n_active += 1
            total += table[n_classes, m] * w[y, m] / own[m]
    if not total > 0.0:
        return 0.0
    for m in range(n_models):
        if not own[m] > 0.0:
            continue
        d = weight * table[n_classes, m] / (total * own[m])
        grad[y, m] -= d
        for c in range(n_classes):
            grad[c, m] += d * w[y, m] / own[m] * table[c, m]
    return weight * (np.log(n_active) - np.log(total) - peaks[n_classes])


@_Kernel
def weighted_mixture_objective(theta, table, peaks, index, step, y, sw, kind, n_pieces):
    """Conditional negative log-likelihood, up to a constant, of the arithmetic
    mean of the components with the weights ``exp(theta)``, and its gradient
    with respect to ``theta``.

    ``table`` and ``peaks`` are those of :func:`store_mixture`. The weight of
    class 0 of component ``m`` for sample ``r`` is ``index[r, m]``, or
    ``index[0, m]`` for all of them when it has a single row, and that of class
    ``c`` comes ``c * step`` places after it. ``sw`` is the weight of every
    sample, 0 for those left out. The scale of the weights does not matter, so
    the largest is taken as one."""
    n, _, n_models = table.shape
    n_weights = theta.shape[0]
    n_own = peaks.shape[1] - (1 if kind == POSTERIORS else 0) if step else 1
    # No weight is exactly zero, so that every mean has a logarithm
    values = np.exp(np.maximum(theta - theta.max(), -690.0))
    shared = index.shape[0] == 1
    losses, grads = np.zeros(n_pieces), np.zeros((n_pieces, n_weights))
    for p in nb.prange(n_pieces):
        w, grad = np.empty((n_own, n_models)), np.zeros((n_own, n_models))
        sums, scores = np.empty(table.shape[1]), np.empty(table.shape[1])
        own = np.empty(n_models)
        if shared:
            for c in range(n_own):
                for m in range(n_models):
                    w[c, m] = values[index[0, m] + c * step]
        loss = 0.0
        for r in range(n * p // n_pieces, n * (p + 1) // n_pieces):
            if sw[r] == 0.0:
                continue
            if not shared:
                for c in range(n_own):
                    for m in range(np.uintp(n_models)):
                        w[c, m] = values[np.uintp(index[r, m] + c * step)]
                grad[:] = 0.0
            loss += _mixture_row(
                table[r], peaks[r], kind, y[r], sw[r], w, grad, sums, scores, own
            )
            if not shared:
                for c in range(n_own):
                    for m in range(np.uintp(n_models)):
                        grads[p, np.uintp(index[r, m] + c * step)] += grad[c, m]
        if shared:
            for c in range(n_own):
                for m in range(n_models):
                    grads[p, index[0, m] + c * step] += grad[c, m]
        losses[p] = loss
    loss, out = 0.0, np.zeros(n_weights)
    for p in range(n_pieces):
        loss += losses[p]
        for j in range(n_weights):
            out[j] += grads[p, j]
    return loss, out * values
