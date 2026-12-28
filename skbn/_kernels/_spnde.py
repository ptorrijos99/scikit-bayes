"""Compiled kernels that count and evaluate the SPnDEs of an ensemble.

Every SPnDE is a Naive Bayes model on the augmented class ``Y* = (y, x_p)``.
Its parameters are stored per augmented state observed in training, in flat
tables shared by all the components of the ensemble, described field by
field in :class:`SPnDETables`; the samples to evaluate come in an
:class:`~skbn._kernels._states.EvaluationInputs`.
"""

# Authors: scikit-bayes developers
# SPDX-License-Identifier: BSD-3-Clause

from typing import NamedTuple

import numba as nb
import numpy as np

from ._runtime import (
    _BLOCK_ROWS,
    _INTERNAL,
    DISCRETE,
    GAUSSIAN,
    _clamp,
    _find,
    _gaussian_ll,
    _gaussian_ll_inverse,
    _Kernel,
    _position_map,
)
from ._states import _augmented_keys, _histogram, _state_index

# Augmented states with up to this many training rows keep the rows instead of
# a dense row of estimates
_MAX_LIGHT = 16


@_Kernel
def index_states(y, pcodes_t, parents, strides, n_combos, n_classes, max_light):
    """Sizes of the tables of every component, shape (n_models, 3): its
    number of augmented states seen in training, of dense states (more than
    ``max_light`` training rows) and of training rows in its light states."""
    n = y.shape[0]
    n_models = parents.shape[0]
    sizes = np.zeros((n_models, 3), dtype=np.int64)
    for m in nb.prange(n_models):
        keys = _augmented_keys(y, pcodes_t, parents[m], strides[m], n_combos[m])
        states, index = _state_index(keys, n_classes * n_combos[m])
        rows_of = np.zeros(states.shape[0], dtype=np.int64)
        for r in range(n):
            idx = index[r]
            if idx >= 0:
                rows_of[idx] += 1
        sizes[m, 0] = states.shape[0]
        for s in range(states.shape[0]):
            if rows_of[s] > max_light:
                sizes[m, 1] += 1
            else:
                sizes[m, 2] += rows_of[s]
    return sizes


@nb.njit(**_INTERNAL, error_model="numpy")
def _gaussian_moments(index, xg, sw, mean, var, gcount, n_states):
    """Fill the mean and the (biased) variance of every Gaussian attribute in
    every state, and the sum of the weights ``sw`` (empty when unweighted) of
    its valid values, from the state ``index`` of every sample (negative when
    it has none). The samples are read whole, one after the other: read
    attribute by attribute, every value would be loaded from memory apart."""
    n, n_gauss = xg.shape
    weighted = sw.shape[0] > 0
    for r in range(n):
        if index[r] < 0:
            continue
        x, w = xg[r], sw[r] if weighted else 1.0
        total, weight = mean[index[r]], gcount[index[r]]
        for g in range(n_gauss):
            valid = x[g] == x[g]
            weight[g] += w if valid else 0.0
            total[g] += w * x[g] if valid else 0.0
    for s in range(n_states):
        for g in range(n_gauss):
            mean[s, g] = mean[s, g] / gcount[s, g] if gcount[s, g] > 0.0 else np.nan
    for r in range(n):
        if index[r] < 0:
            continue
        x, w = xg[r], sw[r] if weighted else 1.0
        mu, total = mean[index[r]], var[index[r]]
        for g in range(n_gauss):
            diff = x[g] - mu[g]
            total[g] += w * diff * diff if x[g] == x[g] else 0.0
    for s in range(n_states):
        for g in range(n_gauss):
            var[s, g] = var[s, g] / gcount[s, g] if gcount[s, g] > 0.0 else np.nan


@_Kernel
def count_tables(
    y,
    pcodes_t,
    codes,
    xg,
    parents,
    strides,
    n_combos,
    n_classes,
    max_light,
    state_off,
    dense_off,
    light_off,
    attrs,
    kind,
    doff,
    gidx,
    n_columns,
    by_shared,
    pcards,
    max_cells,
    sw,
):
    """Sufficient statistics of every component.

    Returns the state keys, the total sample weight of every state, the
    dense row of every state (-1 for a light one) and the offset of its
    training rows in ``rows`` (-1 for a dense one), the value counts of the
    dense states (``n_columns`` columns, see ``doff``), the training rows of
    the light states, the mean and the (biased) variance of every Gaussian
    attribute per state, and the valid weight sum of every Gaussian attribute
    per state. ``sw`` is empty when unweighted; negative codes and ``NaN``
    entries are skipped.
    """
    n = y.shape[0]
    n_models = parents.shape[0]
    n_dep = parents.shape[1]
    n_total = state_off[n_models]
    n_gauss = xg.shape[1]
    weighted = sw.shape[0] > 0
    keys_out = np.empty(n_total, dtype=np.int64)
    count = np.zeros(n_total)
    drow = np.empty(n_total, dtype=np.int64)
    loff = np.empty(n_total, dtype=np.int64)
    dense = np.zeros((dense_off[n_models], n_columns))
    rows = np.empty(light_off[n_models], dtype=np.int32)
    mean = np.zeros((n_total, n_gauss))
    var = np.zeros((n_total, n_gauss))
    gcount = np.zeros((n_total, n_gauss))
    for m in nb.prange(n_models):
        keys = _augmented_keys(y, pcodes_t, parents[m], strides[m], n_combos[m])
        states, index = _state_index(keys, n_classes * n_combos[m])
        o = state_off[m]
        n_states = states.shape[0]
        for t in range(n_states):  # Assigning the slice takes seconds to compile
            keys_out[o + t] = states[t]
        rows_of = np.zeros(n_states, dtype=np.int64)
        for r in range(n):
            idx = index[r]
            if idx >= 0:
                rows_of[idx] += 1
                count[o + idx] += sw[r] if weighted else 1.0
        next_dense, next_light = dense_off[m], light_off[m]
        for t in range(n_states):
            s = o + t
            if rows_of[t] > max_light:
                drow[s], loff[s] = next_dense, -1
                next_dense += 1
            else:
                drow[s], loff[s] = -1, next_light
                next_light += rows_of[t]
        # Training rows of the light states, in row order; dense row of every
        # training row (-1 when its state is light or missing)
        filled = np.zeros(n_states, dtype=np.int64)
        row_dense = np.full(n, -1, dtype=np.int64)
        for r in range(n):
            idx = index[r]
            if idx < 0:
                continue
            s = o + idx
            row_dense[r] = drow[s]
            if drow[s] < 0:
                rows[loff[s] + filled[idx]] = r
                filled[idx] += 1
        # Discrete children of the dense states
        child = np.empty(attrs.shape[0], dtype=np.int64)
        n_child = 0
        q = 0
        for a in range(attrs.shape[0]):
            j = attrs[a]
            while q < n_dep and parents[m, q] < j:
                q += 1
            if (q < n_dep and parents[m, q] == j) or kind[j] != DISCRETE:
                continue
            if by_shared[m]:
                cells = n_classes * pcards[j]
                for p in range(n_dep):
                    cells *= pcards[parents[m, p]]
                if cells <= max_cells:
                    continue  # Counted by count_pairs or count_triples
            child[n_child] = j
            n_child += 1
        offset = np.empty(n_child, dtype=np.int64)
        for t in range(n_child):
            offset[t] = doff[child[t]]
        for r in range(n):
            if row_dense[r] < 0:
                continue
            w = sw[r] if weighted else 1.0
            row = dense[row_dense[r]]
            sample = codes[r]
            for t in range(n_child):
                v = sample[child[t]]
                if v >= 0:
                    row[offset[t] + v] += w
        if n_gauss == 0:
            continue
        _gaussian_moments(index, xg, sw, mean[o:], var[o:], gcount[o:], n_states)
        # A super-parent is not a child of its component
        for q in range(n_dep):
            j = parents[m, q]
            if kind[j] == GAUSSIAN:
                for s in range(o, o + n_states):
                    mean[s, gidx[j]] = var[s, gidx[j]] = gcount[s, gidx[j]] = 0.0
    return keys_out, count, drow, loff, dense, rows, mean, var, gcount


@_Kernel
def count_pairs(
    codes_t, y, n_classes, cards, single, child_col, smap, moff, max_cells, dense
):
    """Value counts of the discrete children of the components with one
    parent, in the rows of their dense states, from one count of every pair
    of attributes: :func:`count_triples` for one parent.

    ``single[a]`` is the component of parent ``a``, whose state
    ``y * cards[a] + x_a`` has its dense row in ``smap[moff[single[a]] +
    state]``. The counts ``N(y, x_a, x_b)`` of the pair ``a < b`` give the
    child ``b`` of ``(a)`` and the child ``a`` of ``(b)``. A pair with more
    than ``max_cells`` cells is left to :func:`count_tables`.
    """
    n_attrs, n = codes_t.shape
    for a in nb.prange(n_attrs - 1):
        ca = cards[a]
        xa = codes_t[a]
        base = np.empty(n, dtype=np.int64)
        for r in range(n):
            base[r] = y[r] * ca + xa[r]
        cells = np.empty(max_cells, dtype=np.int64)
        m_a = moff[single[a]]
        col_a = child_col[a]
        for b in range(a + 1, n_attrs):
            cb = cards[b]
            size = n_classes * ca * cb
            if size > max_cells:
                continue  # Counted by count_tables
            xb = codes_t[b]
            m_b, col_b = moff[single[b]], child_col[b]
            counts = cells
            _histogram(base, cb, xb, counts, size)
            # Cell (y * ca + va) * cb + vb
            for k in range(n_classes):
                for va in range(ca):
                    block = (k * ca + va) * cb
                    if col_b >= 0:
                        row = smap[m_a + k * ca + va]
                        if row >= 0:
                            for vb in range(cb):
                                dense[row, col_b + vb] = counts[block + vb]
                    if col_a >= 0:
                        for vb in range(cb):
                            row = smap[m_b + k * cb + vb]
                            if row >= 0:
                                dense[row, col_a + va] = counts[block + vb]


@_Kernel
def count_triples(
    codes_t,
    y,
    n_classes,
    cards,
    first,
    second,
    pair_group,
    child_col,
    smap,
    moff,
    max_cells,
    dense,
):
    """Value counts of the discrete children of the components with two
    parents, in the rows of their dense states, from one count of every
    triple of attributes.

    The attributes are those of ``codes_t``, shape (n_attrs, n), with
    ``cards[i]`` values; ``pair_group[a, b]`` is the component of parents
    ``a < b``, whose state ``(y * cards[a] + x_a) * cards[b] + x_b`` has its
    dense row in ``smap[moff[pair_group[a, b]] + state]`` (-1 for a light or
    unseen state), and ``child_col[c]`` is the column of the values of ``c``
    as a child (-1 when it is not a discrete child). The counts
    ``N(y, x_a, x_b, x_c)`` of the triple ``a < b < c`` give the children
    ``c``, ``b`` and ``a`` of the components ``(a, b)``, ``(a, c)`` and
    ``(b, c)``: one pass over the samples instead of three. A triple with
    more than ``max_cells`` cells is left to :func:`count_tables`, which
    counts the rows of the dense states only.
    The pairs ``(first[t], second[t])`` are processed in parallel; each
    child column of a component belongs to a single triple.
    """
    n_attrs, n = codes_t.shape
    for t in nb.prange(first.shape[0]):
        a, b = first[t], second[t]
        ca, cb = cards[a], cards[b]
        xa, xb = codes_t[a], codes_t[b]
        base = np.empty(n, dtype=np.int64)
        for r in range(n):
            base[r] = (y[r] * ca + xa[r]) * cb + xb[r]
        cells = np.empty(max_cells, dtype=np.int64)
        m_ab = moff[pair_group[a, b]]
        for c in range(b + 1, n_attrs):
            cc = cards[c]
            xc = codes_t[c]
            m_ac, m_bc = moff[pair_group[a, c]], moff[pair_group[b, c]]
            col_a, col_b, col_c = child_col[a], child_col[b], child_col[c]
            size = n_classes * ca * cb * cc
            if size > max_cells:
                continue  # Counted by count_tables
            counts = cells
            _histogram(base, cc, xc, counts, size)
            # Cell ((y * ca + va) * cb + vb) * cc + vc
            for k in range(n_classes):
                for va in range(ca):
                    for vb in range(cb):
                        block = ((k * ca + va) * cb + vb) * cc
                        if col_c >= 0:
                            row = smap[m_ab + (k * ca + va) * cb + vb]
                            if row >= 0:
                                for vc in range(cc):
                                    dense[row, col_c + vc] = counts[block + vc]
                        for vc in range(cc):
                            if col_b >= 0:
                                row = smap[m_ac + (k * ca + va) * cc + vc]
                                if row >= 0:
                                    dense[row, col_b + vb] = counts[block + vc]
                            if col_a >= 0:
                                row = smap[m_bc + (k * cb + vb) * cc + vc]
                                if row >= 0:
                                    dense[row, col_a + va] = counts[block + vc]


@_Kernel
def dense_estimates(dense, log_hits, log_total, group_of):
    """Replace, in place, the value counts ``k = dense[s, c]`` of the dense
    states by ``log_hits[k] - log_total[s, group_of[c]]``, clamped as
    ``np.nan_to_num``. With the logarithms taken by NumPy over every count
    and every state total, the estimates are those of NumPy over the whole
    table, without a logarithm per entry."""
    for s in nb.prange(dense.shape[0]):
        row = dense[s]
        total = log_total[s]
        for c in range(row.shape[0]):
            row[c] = _clamp(log_hits[int(row[c])] - total[group_of[c]])


@nb.njit(**_INTERNAL, error_model="numpy")
def _backoff_log_likelihood(r, c, j, inputs, tables):
    """``log P(x_rj | c)`` of the class-level Naive Bayes, clamped as
    ``np.nan_to_num`` (the discrete tables are clamped when they are built),
    on the back-off paths that few samples take."""
    if tables.kind[j] == DISCRETE:
        code = inputs.codes[r, j]
        return tables.b_disc[c, tables.voff[j] + code] if code >= 0 else 0.0
    if tables.kind[j] == GAUSSIAN:
        g = tables.gidx[j]
        return _gaussian_ll(
            inputs.xg[r, g],
            tables.b_mean[c, g],
            tables.b_var[c, g],
            tables.b_logn[c, g],
        )
    return 0.0


@nb.njit(cache=True, inline="always")
def _count_hits(s, count, loff, rows, tcodes, sample, hits):
    """Number of training rows of the light state ``s`` that share the value
    of ``sample`` in every column of ``tcodes``. The rows are read whole, one
    after the other; read column by column, each row would be loaded once
    per child."""
    hits[:] = 0
    for t in range(loff[s], loff[s] + int(count[s])):
        trow = tcodes[rows[t]]
        for col in range(hits.shape[0]):
            hits[col] += trow[col] == sample[col]


class SPnDETables(NamedTuple):
    """The fitted tables of an ensemble of SPnDEs, ``tables`` of
    :func:`component_scores` and :func:`pooled_scores`.

    The components that differ only in which constant attributes
    (``const``) are among their parents have the same parameters, stored
    once for their group ``g = group[m]``; its augmented states ``s`` are
    ``state_off[g]:state_off[g + 1]``. ``log P(x_j = v | s)`` of a discrete
    child (categorical, or Bernoulli with values 0 and 1) has ``-inf``
    replaced by ``LOG_ZERO``. A dense state (more than ``_MAX_LIGHT``
    training rows) keeps it in a row of ``dense``; a light state keeps only
    its training rows, and the number ``k`` of them with ``x_j = v`` gives
    the estimate from ``lut``. Most states of high-order or high-cardinality
    ensembles have a few rows, and a dense row per state would cost far more
    memory.
    """

    # Super-parents of every component, shape (n_models, n_dependence)
    parents: np.ndarray
    # Stride of every parent in the parent key (the first most significant)
    strides: np.ndarray
    # Number of parent instantiations of every component
    n_combos: np.ndarray
    # Group of every component
    group: np.ndarray
    # First component of every group, which computes its scores
    rep: np.ndarray
    # Attributes with one value as parents and no information as children
    const: np.ndarray
    # Offset of the states of every group, and their total at the end
    state_off: np.ndarray
    # Key ``y * n_combos + parent_key`` of every state, sorted per group
    state_keys: np.ndarray
    # Root ``log P(y, x_p)`` of every state
    root: np.ndarray
    # Number of training rows of every state
    count: np.ndarray
    # Row of every dense state in ``dense``, -1 for a light one
    drow: np.ndarray
    # Light state ``s`` has the rows ``rows[loff[s]:loff[s] + count[s]]``
    loff: np.ndarray
    # ``log P(x_j = v | s)`` of the dense states, at column ``doff[j] + v``
    dense: np.ndarray
    # Row in ``tcodes`` of every training row of the light states
    rows: np.ndarray
    # Value codes of those training rows, attribute ``j`` in column dcol[j]
    tcodes: np.ndarray
    # Light estimate ``lut[count[s], grp[j], k]``
    lut: np.ndarray
    # ``mean[s, g]`` of the Gaussian of attribute ``j`` (``g = gidx[j]``)
    mean: np.ndarray
    # ``var[s, g]``, its variance
    var: np.ndarray
    # ``log(2 pi var)``, from :func:`gaussian_log_norms`
    logn: np.ndarray
    # Group ``g`` has the parent keys ``pk_off[g]:pk_off[g + 1]``
    pk_off: np.ndarray
    # Distinct parent keys seen in training, sorted per group
    pk_keys: np.ndarray
    # Training frequency of every parent key
    pk_count: np.ndarray
    # Root of a state never seen in training, per group
    log_prior_unseen: np.ndarray
    # Class log-prior of the class-level back-off Naive Bayes
    b_root: np.ndarray
    # Its discrete log-conditionals, of value ``v`` of ``j`` at ``voff[j] + v``
    b_disc: np.ndarray
    # Its Gaussian means, shape (n_classes, n_gaussian)
    b_mean: np.ndarray
    # Its Gaussian variances
    b_var: np.ndarray
    # Their ``log(2 pi var)``
    b_logn: np.ndarray
    # Type of every attribute: ``IGNORED``, ``DISCRETE`` or ``GAUSSIAN``
    kind: np.ndarray
    # Offset of every discrete attribute in the columns of ``b_disc``
    voff: np.ndarray
    # Column of every Gaussian attribute in ``xg``, ``mean`` and ``var``
    gidx: np.ndarray
    # Possible children: Gaussian or discrete with more than one value
    attrs: np.ndarray
    # Column of every discrete child in ``tcodes``, -1 for the others
    dcol: np.ndarray
    # Offset of every discrete child in the columns of ``dense``
    doff: np.ndarray
    # Index of the number of values of every attribute in ``lut``
    grp: np.ndarray
    # Attributes whose estimate in an unseen state can differ from 0
    nonzero: np.ndarray
    # Log-width of bin ``b`` of attribute ``j`` as a parent, at ``[j, b]``
    # (0 for a discrete attribute, which can have more values), which divides
    # the root of a component; empty when the bins of the super-parents count
    # as probabilities
    log_width: np.ndarray = np.zeros((0, 0))


class _BlockChildren(NamedTuple):
    """The children of the samples of a block, whatever the component: those of
    a component are these without its super-parents. The evaluation reads them
    from here, instead of testing the type and the value of every attribute
    for every component and class."""

    # Discrete children with a value seen in training, in the order of the
    # attributes, shape (n_samples, n_features)
    attr: np.ndarray
    # Column of their value in ``dense``
    column: np.ndarray
    # Number of them before attribute ``j``, shape (n_samples, n_features + 1)
    before: np.ndarray
    # Columns in ``xg`` of the Gaussian children, in the order of the attributes
    gauss: np.ndarray
    # Number of them before attribute ``j``, shape (n_features + 1,)
    gauss_before: np.ndarray
    # Codes of the samples in the column order of ``tcodes``
    sample_codes: np.ndarray


@nb.njit(**_INTERNAL)
def _block_children(lo, hi, codes, dcol, doff, gidx, attrs, n_columns):
    """The :class:`_BlockChildren` of the samples ``lo:hi``."""
    n, d = hi - lo, codes.shape[1]
    attr = np.empty((n, d), dtype=np.int32)
    column = np.empty((n, d), dtype=np.int32)
    before = np.empty((n, d + 1), dtype=np.int32)
    sample_codes = np.empty((n, n_columns), dtype=np.int64)
    for i in range(n):
        n_present = 0
        for j in range(d):
            before[i, j] = n_present
            if dcol[j] < 0:
                continue
            code = codes[lo + i, j]
            sample_codes[i, dcol[j]] = code
            if code >= 0:
                attr[i, n_present] = j
                column[i, n_present] = doff[j] + code
                n_present += 1
        before[i, d] = n_present
    gauss = np.empty(attrs.shape[0], dtype=np.int32)
    gauss_before = np.zeros(d + 1, dtype=np.int32)
    n_gauss = 0
    for a in range(attrs.shape[0]):
        if dcol[attrs[a]] < 0:
            gauss[n_gauss] = gidx[attrs[a]]
            for j in range(attrs[a] + 1, d + 1):
                gauss_before[j] += 1
            n_gauss += 1
    return _BlockChildren(
        attr, column, before, gauss[:n_gauss], gauss_before, sample_codes
    )


@nb.njit(**_INTERNAL)
def _find_states(lo, m, inputs, tables, skip, min_count, act, states):
    """State of every class for the samples of a block, from ``lo`` on, under
    component ``m``, in ``states`` (-1 when it was never seen in training),
    and in ``act`` whether the component takes part in the prediction of the
    sample: whether the training frequency of its parent instantiation, 0
    when the value of a parent ``p`` with ``not skip[p]`` was never seen,
    reaches ``min_count``."""
    pcodes, punseen = inputs.pcodes, inputs.punseen
    parents, strides = tables.parents, tables.strides
    state_keys, pk_keys, pk_count = tables.state_keys, tables.pk_keys, tables.pk_count
    n_combos, g = tables.n_combos[m], tables.group[m]
    s_lo, s_hi = tables.state_off[g], tables.state_off[g + 1]
    p_lo, p_hi = tables.pk_off[g], tables.pk_off[g + 1]
    n, n_classes = states.shape
    n_dep = parents.shape[1]
    state_of = _position_map(state_keys, s_lo, s_hi, n_classes * n_combos, n)
    parent_of = _position_map(pk_keys, p_lo, p_hi, n_combos, n)
    for i in range(n):
        key = 0
        unseen = False
        for q in range(n_dep):
            p = parents[m, q]
            key += pcodes[lo + i, p] * strides[m, q]
            unseen |= punseen[lo + i, p] and not skip[p]
        if parent_of.shape[0]:
            pos = parent_of[key]
        else:
            pos = _find(pk_keys, p_lo, p_hi, key)
        freq = 0.0 if (pos < 0 or unseen) else pk_count[pos]
        act[i] = freq >= min_count or n_dep == 0
        for c in range(n_classes):
            if state_of.shape[0]:
                states[i, c] = state_of[c * n_combos + key]
            else:
                states[i, c] = _find(state_keys, s_lo, s_hi, c * n_combos + key)


@nb.njit(cache=True, inline="always")
def _sum_children(total, values, index, before, parents, m):
    """``total`` plus ``values[index[k]]`` of the children ``k`` of a sample
    that are not super-parents (sorted) of component ``m``, in order, given
    the number ``before[j]`` of children before every attribute ``j``.
    Unsigned indices: no check for negative ones at every read. Inlined: a
    call with that many arrays costs as much as the sum."""
    first = 0
    for q in range(parents.shape[1]):
        p = parents[m, q]
        for k in range(np.uintp(first), np.uintp(before[p])):
            total += values[np.uintp(index[k])]
        first = before[p + 1]
    for k in range(np.uintp(first), np.uintp(before[-1])):
        total += values[np.uintp(index[k])]
    return total


@nb.njit(**_INTERNAL)
def _add_discrete(m, tables, block, wanted, states, totals):
    """Add to ``totals`` the discrete children of every sample in ``wanted``
    and class whose state was seen."""
    parents, count, drow, loff = tables.parents, tables.count, tables.drow, tables.loff
    dense, rows, tcodes, lut = tables.dense, tables.rows, tables.tcodes, tables.lut
    dcol, grp = tables.dcol, tables.grp
    attr, column, before = block.attr, block.column, block.before
    sample_codes = block.sample_codes
    hits = np.empty(tcodes.shape[1], dtype=np.int64)
    estimates = np.empty(dcol.shape[0])
    any_light = False
    for i in range(states.shape[0]):
        for c in range(states.shape[1]):
            s = states[i, c]
            if s < 0 or not wanted[i]:
                continue
            if drow[s] < 0:
                any_light = True
                continue
            totals[i, c] = _sum_children(
                totals[i, c], dense[drow[s]], column[i], before[i], parents, m
            )
    if not any_light:
        return
    for i in range(states.shape[0]):
        for c in range(states.shape[1]):
            s = states[i, c]
            if s < 0 or drow[s] >= 0 or not wanted[i]:
                continue
            _count_hits(s, count, loff, rows, tcodes, sample_codes[i], hits)
            for k in range(before[i, before.shape[1] - 1]):
                j = attr[i, k]
                estimates[j] = lut[int(count[s]), grp[j], hits[dcol[j]]]
            totals[i, c] = _sum_children(
                totals[i, c], estimates, attr[i], before[i], parents, m
            )


@nb.njit(**_INTERNAL, error_model="numpy")
def _add_gaussian(lo, m, xg, tables, block, wanted, states, totals):
    """Add to ``totals`` the Gaussian children of every sample in ``wanted``
    and class whose state was seen: the densities of every Gaussian
    attribute, with vector instructions, and then the sum of those that are
    not parents. The densities multiply by the inverse of the variance, taken
    once per state and block, because a division costs more than the rest."""
    parents, mean, var, logn = tables.parents, tables.mean, tables.var, tables.logn
    gauss, before = block.gauss, block.gauss_before
    terms = np.empty(xg.shape[1])
    group = tables.group[m]
    first = tables.state_off[group]
    n_states = tables.state_off[group + 1] - first
    inverse = np.empty((n_states, xg.shape[1]))
    known = np.zeros(n_states, dtype=np.bool_)
    for i in range(states.shape[0]):
        if not wanted[i]:
            continue
        x = xg[lo + i]
        for c in range(states.shape[1]):
            s = states[i, c]
            if s < 0:
                continue
            mu, inv, norm = mean[s], inverse[s - first], logn[s]
            if not known[s - first]:
                known[s - first] = True
                for k in range(terms.shape[0]):
                    inv[k] = 1.0 / var[s, k]
            for k in range(terms.shape[0]):
                terms[k] = _gaussian_ll_inverse(x[k], mu[k], inv[k], norm[k])
            totals[i, c] = _sum_children(totals[i, c], terms, gauss, before, parents, m)


@nb.njit(**_INTERNAL)
def _add_unseen(r, c, m, inputs, tables, backoff, factors):
    """Log-joint of sample ``r`` and class ``c`` under component ``m`` when
    their state was never seen in training: the uninformed estimates of the
    children, or those of the class-level Naive Bayes with ``backoff``. The
    attributes with a single value add exactly 0 as children, so that every
    component of a group gets the same. The root and every child go to
    ``factors`` unless it is empty."""
    parents, nonzero = tables.parents, tables.nonzero
    n_dep = parents.shape[1]
    total = tables.log_prior_unseen[tables.group[m]]
    if factors.shape[0]:
        factors[0] = total
    q = 0
    for a in range(nonzero.shape[0]):
        j = nonzero[a]
        while q < n_dep and parents[m, q] < j:
            q += 1
        if q < n_dep and parents[m, q] == j:
            continue
        ll = inputs.uninf[r, j]
        if backoff:
            ll = _backoff_log_likelihood(r, c, j, inputs, tables)
        total += ll
        if factors.shape[0]:
            factors[1 + j - q] = ll
    return total


@nb.njit(cache=True, inline="always")
def _parent_density(r, m, inputs, tables):
    """What turns the probability of the bins of the super-parents of
    component ``m`` that hold sample ``r`` into a density, in logarithms."""
    total = 0.0
    for q in range(tables.parents.shape[1]):
        p = tables.parents[m, q]
        b = inputs.pcodes[r, p]
        # Only a discrete attribute can have more values than there are bins
        if b < tables.log_width.shape[1]:
            total -= tables.log_width[p, b]
    return total


@nb.njit(**_INTERNAL)
def _component_totals(
    lo,
    m,
    inputs,
    tables,
    block,
    skip,
    min_count,
    backoff,
    inactive,
    act,
    states,
    totals,
):
    """Log-joint ``log P_m(y, x)`` of the samples of a block, from ``lo`` on,
    under component ``m``, in ``totals``, shape (n, n_classes), with ``act``
    and ``states`` as :func:`_find_states` fills them. The samples that are
    not in ``act`` get nothing, unless ``inactive``: they then get the joint
    of the classes whose state was seen, and 0 for the others.

    A state adds the root, its discrete children and its Gaussian ones, each
    in the order of the attributes. Every pass is a function that goes over
    the block, so that the tables, passed whole, are read once per block; a
    single loop with every case runs several times slower.
    """
    root = tables.root
    _find_states(lo, m, inputs, tables, skip, min_count, act, states)
    wanted = act | inactive
    for i in range(states.shape[0]):
        if not wanted[i]:
            continue
        for c in range(states.shape[1]):
            if states[i, c] >= 0:
                totals[i, c] = root[states[i, c]]
            elif act[i]:
                totals[i, c] = _add_unseen(
                    lo + i, c, m, inputs, tables, backoff, np.empty(0)
                )
            else:
                totals[i, c] = 0.0
        if tables.log_width.shape[0]:
            shift = _parent_density(lo + i, m, inputs, tables)
            for c in range(states.shape[1]):
                if states[i, c] >= 0 or act[i]:
                    totals[i, c] += shift
    if tables.tcodes.shape[1]:
        _add_discrete(m, tables, block, wanted, states, totals)
    if block.gauss.shape[0]:
        _add_gaussian(lo, m, inputs.xg, tables, block, wanted, states, totals)


@nb.njit(**_INTERNAL)
def _component_factors(
    lo, m, inputs, tables, block, skip, min_count, backoff, act, states, out
):
    """:func:`_component_totals` with the factors apart, in ``out``, of zeros
    and shape (n, n_classes, 1 + n_children): the root, and then the children
    in the order of the attributes. The states seen get them in the samples
    that are not in ``act`` too."""
    parents, root, mean = tables.parents, tables.root, tables.mean
    var, logn, kind, gidx = tables.var, tables.logn, tables.kind, tables.gidx
    count, drow, loff, dense = tables.count, tables.drow, tables.loff, tables.dense
    rows, tcodes, lut, attrs = tables.rows, tables.tcodes, tables.lut, tables.attrs
    dcol, grp, doff = tables.dcol, tables.grp, tables.doff
    codes, xg = inputs.codes, inputs.xg
    n_dep = parents.shape[1]
    hits = np.empty(tcodes.shape[1], dtype=np.int64)
    factors = np.zeros(out.shape[2])
    _find_states(lo, m, inputs, tables, skip, min_count, act, states)
    for i in range(states.shape[0]):
        r = lo + i
        for c in range(states.shape[1]):
            s = states[i, c]
            if s < 0:
                if act[i]:
                    _add_unseen(r, c, m, inputs, tables, backoff, factors)
                    for t in range(factors.shape[0]):
                        out[i, c, t] = factors[t]
                continue
            out[i, c, 0] = root[s]
            if drow[s] < 0:
                _count_hits(s, count, loff, rows, tcodes, block.sample_codes[i], hits)
            q = 0
            for a in range(attrs.shape[0]):
                j = attrs[a]
                while q < n_dep and parents[m, q] < j:
                    q += 1
                if q < n_dep and parents[m, q] == j:
                    continue
                if kind[j] == GAUSSIAN:
                    g = gidx[j]
                    ll = _gaussian_ll(xg[r, g], mean[s, g], var[s, g], logn[s, g])
                elif codes[r, j] < 0:
                    continue
                elif drow[s] >= 0:
                    ll = dense[drow[s], doff[j] + codes[r, j]]
                else:
                    ll = lut[int(count[s]), grp[j], hits[dcol[j]]]
                out[i, c, 1 + j - q] = ll
        if tables.log_width.shape[0]:
            shift = _parent_density(r, m, inputs, tables)
            for c in range(states.shape[1]):
                if states[i, c] >= 0 or act[i]:
                    out[i, c, 0] += shift


@nb.njit(**_INTERNAL)
def _naive_bayes_joint(r, inputs, tables, out):
    """Naive Bayes joint of sample ``r`` for every class, in ``out``: the
    prediction of the samples with no active component."""
    for c in range(out.shape[0]):
        total = tables.b_root[c]
        for a in range(tables.nonzero.shape[0]):
            total += _backoff_log_likelihood(r, c, tables.nonzero[a], inputs, tables)
        out[c] = total


@_Kernel
def component_scores(inputs, tables, min_count, backoff, per_factor):
    """Log-joint ``log P_m(y, x)`` of every sample, class and component, from
    the :class:`EvaluationInputs` of the samples and the
    :class:`SPnDETables` of the ensemble.

    Returns ``out`` of shape (n, n_classes, n_models), or with
    ``per_factor`` of shape (n, n_classes, n_models, 1 + n_children) holding
    the root and child factors; ``active`` of shape (n, n_models); and the
    Naive Bayes joint of the samples with no active component (zero for the
    others).
    """
    n, n_features = inputs.codes.shape
    n_models, n_dep = tables.parents.shape
    n_classes = tables.b_root.shape[0]
    n_factors = 1 + n_features - n_dep if per_factor else 1
    out = np.zeros((n, n_classes, n_models, n_factors))
    active = np.empty((n, n_models), dtype=np.bool_)
    nb_jll = np.zeros((n, n_classes))
    inactive = not per_factor  # Not a literal: it would be compiled apart
    no_skip = np.zeros(n_features, dtype=np.bool_)
    n_blocks = (n + _BLOCK_ROWS - 1) // _BLOCK_ROWS
    for b in nb.prange(n_blocks):
        lo, hi = b * _BLOCK_ROWS, min(n, (b + 1) * _BLOCK_ROWS)
        children = _block_children(
            lo,
            hi,
            inputs.codes,
            tables.dcol,
            tables.doff,
            tables.gidx,
            tables.attrs,
            tables.tcodes.shape[1],
        )
        act = np.empty(hi - lo, dtype=np.bool_)
        states = np.empty((hi - lo, n_classes), dtype=np.int64)
        totals = np.empty((hi - lo, n_classes))
        for m in range(n_models):
            if per_factor:
                _component_factors(
                    lo,
                    m,
                    inputs,
                    tables,
                    children,
                    no_skip,
                    min_count,
                    backoff,
                    act,
                    states,
                    out[lo:hi, :, m],
                )
            else:
                _component_totals(
                    lo,
                    m,
                    inputs,
                    tables,
                    children,
                    no_skip,
                    min_count,
                    backoff,
                    inactive,
                    act,
                    states,
                    totals,
                )
            for r in range(lo, hi):
                active[r, m] = act[r - lo]
                if not per_factor:
                    for c in range(n_classes):
                        out[r, c, m, 0] = totals[r - lo, c]
        for r in range(lo, hi):
            if not active[r].any():
                _naive_bayes_joint(r, inputs, tables, nb_jll[r])
    return out, active, nb_jll


@_Kernel
def pooled_scores(inputs, tables, min_count, backoff, geometric, scale, shift):
    """Pooled score of every sample and class, shape (n, n_classes), from the
    :class:`EvaluationInputs` of the samples and the :class:`SPnDETables` of
    the ensemble.

    The arithmetic pool is ``log mean_m P_m(y, x)`` and the geometric one
    ``scale * mean_m (log P_m(y, x) + shift[y, m])``, over the active
    components (an empty ``shift`` stands for zeros); samples with no active
    component get the Naive Bayes joint. Equals pooling the output of
    :func:`component_scores` without materialising it.

    The components of a group (``group[m]``) differ only in which attributes
    with a single value (``const``) are among their parents, and give the
    same score to every sample. The score is computed once per group, by its
    first component ``rep[g]``, and pooled for every component, in their
    order; a component is left out of the pool of a sample whose value of
    one of its constant parents was never seen.
    """
    parents, group, rep = tables.parents, tables.group, tables.rep
    const, punseen = tables.const, inputs.punseen
    n = punseen.shape[0]
    n_models, n_dep = parents.shape
    n_groups = rep.shape[0]
    n_classes = tables.b_root.shape[0]
    scores = np.empty((n, n_classes))
    # With groups, the arithmetic pool keeps the term exp(score - peak) of
    # every group and sample (see below)
    reuse = n_groups < n_models and not geometric
    inactive = n < 0  # Never; a literal would be compiled apart
    shifted = shift.shape[0] > 0
    # Samples per block, so that the scores (and terms) of the groups stay
    # within 32 MB
    size = n_groups * n_classes * (3 if reuse else 1)
    block = max(1, min(_BLOCK_ROWS, (1 << 22) // size))
    n_blocks = (n + block - 1) // block
    for b in nb.prange(n_blocks):
        lo, hi = b * block, min(n, (b + 1) * block)
        group_score = np.empty((n_groups, hi - lo, n_classes))
        group_active = np.empty((n_groups, hi - lo), dtype=np.bool_)
        children = _block_children(
            lo,
            hi,
            inputs.codes,
            tables.dcol,
            tables.doff,
            tables.gidx,
            tables.attrs,
            tables.tcodes.shape[1],
        )
        states = np.empty((hi - lo, n_classes), dtype=np.int64)
        for g in range(n_groups):
            _component_totals(
                lo,
                rep[g],
                inputs,
                tables,
                children,
                const,
                min_count,
                backoff,
                inactive,
                group_active[g],
                states,
                group_score[g],
            )
        # Pool the components in their order. The term exp(score - peak) of
        # a group is kept until the peak moves, for the other components of
        # the group: the same operands give the same term
        shape = (n_groups, hi - lo, n_classes) if reuse else (0, 0, 0)
        term = np.empty(shape)
        stamp = np.full(shape, -1, dtype=np.int64)
        moves = np.zeros((hi - lo, n_classes), dtype=np.int64)
        peak = np.full((hi - lo, n_classes), -np.inf)
        acc = np.zeros((hi - lo, n_classes))
        n_active = np.zeros(hi - lo, dtype=np.int64)
        for m in range(n_models):
            grp_m = group[m]
            for r in range(lo, hi):
                i = r - lo
                if not group_active[grp_m, i]:
                    continue
                unseen = False
                for q in range(n_dep):
                    unseen |= const[parents[m, q]] and punseen[r, parents[m, q]]
                if unseen:
                    continue
                n_active[i] += 1
                for c in range(n_classes):
                    total = group_score[grp_m, i, c]
                    if geometric:
                        acc[i, c] += total + shift[c, m] if shifted else total
                    elif total > peak[i, c]:
                        # Running log-sum-exp, rescaled to the largest term
                        acc[i, c] = acc[i, c] * np.exp(peak[i, c] - total) + 1.0
                        peak[i, c] = total
                        moves[i, c] += 1
                    elif total > -np.inf:
                        if not reuse:
                            acc[i, c] += np.exp(total - peak[i, c])
                        else:
                            if stamp[grp_m, i, c] != moves[i, c]:
                                term[grp_m, i, c] = np.exp(total - peak[i, c])
                                stamp[grp_m, i, c] = moves[i, c]
                            acc[i, c] += term[grp_m, i, c]
        for r in range(lo, hi):
            i = r - lo
            if n_active[i] == 0:
                _naive_bayes_joint(r, inputs, tables, scores[r])
                continue
            for c in range(n_classes):
                if geometric:
                    scores[r, c] = scale * (acc[i, c] / n_active[i])
                else:
                    scores[r, c] = peak[i, c] + np.log(acc[i, c]) - np.log(n_active[i])
    return scores
