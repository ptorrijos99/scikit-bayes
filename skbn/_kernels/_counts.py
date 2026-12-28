"""Compiled kernels of the AnDE ensembles of discrete attributes, from one
table of counts per set of attributes.

The components of an AnDE with ``n`` super-parents share their statistics:
the counts ``N(x_i, x_j, x_k, y)`` of three attributes give the child ``k``
of the parents ``(i, j)``, the child ``j`` of ``(i, k)`` and the child ``i``
of ``(j, k)``. Kept once per set of attributes instead of once per component,
as the ``XA2DE`` engine of BayesNet (R. Montanana) and the AnDE of Weka do,
they take less memory and are read once for the three. The tables here have
the values of all the attributes ``i < j`` of a pair ``(j, k)`` in the same
row, with the class last, so that a sample adds to, or reads, one contiguous
row per pair; and the evaluation multiplies the smoothed counts themselves,
four at a time, with their logarithms taken at the end and only when a
product could leave the range of a double.

They hold for unweighted training data without missing values. The scores
are those of :mod:`._spnde`, to rounding.
"""

# Authors: scikit-bayes developers
# SPDX-License-Identifier: BSD-3-Clause

from typing import NamedTuple

import numba as nb
import numpy as np

from ._runtime import _INTERNAL, _Kernel

# Training rows counted together, pair by pair, so that their codes stay in
# cache
_COUNT_ROWS = 4096

# Binary exponent that a product of smoothed counts can reach before its
# logarithm is taken, and the one below which a joint is computed again from
# the logarithms
_MAX_EXPONENT = 960
_MIN_JOINT = 2.0**-900


class JointCounts(NamedTuple):
    """The counts of an ensemble of discrete attributes.

    The ``a`` attributes with more than one value, ``attrs``, are numbered
    ``0..a-1``. The value ``v`` of attribute ``i`` is ``u = first[i] + v``
    among those of all the attributes, and its cell of class ``c`` in a row
    of counts is ``u * n_classes + c``.
    """

    # The attributes with more than one value, sorted
    attrs: np.ndarray
    # Those with a single one, which add nothing as children
    const: np.ndarray
    # Number of values of every attribute of ``attrs``
    cards: np.ndarray
    # First value of every attribute, and their total at the end
    first: np.ndarray
    # Training samples of every class
    class_count: np.ndarray
    # ``N(x_i, y)``, a row
    single: np.ndarray
    # ``N(x_i, x_j, y)``, ``i < j``: the row of ``x_j = v``, with the values
    # of the attributes before ``j``, starts at
    # ``pair_off[j] + v * first[j] * n_classes``
    pair: np.ndarray
    pair_off: np.ndarray
    # ``N(x_i, x_j, x_k, y)``, ``i < j < k``: the row of ``x_j = v`` and
    # ``x_k = w`` starts at ``triple_off[k * (k - 1) // 2 + j]
    # + (v * cards[k] + w) * first[j] * n_classes``. Empty with one parent
    triple: np.ndarray
    triple_off: np.ndarray
    # What a state adds to its component whatever its children, in logarithms:
    # the root and the denominators of the children, each over ``scale``. In
    # the cells of ``single`` and ``pair``
    single_log: np.ndarray
    pair_log: np.ndarray
    # Their exponentials; empty when ``flush`` is not 0
    single_joint: np.ndarray
    pair_joint: np.ndarray
    # Training frequency of the values of ``single`` and ``pair``
    single_freq: np.ndarray
    pair_freq: np.ndarray
    # The component whose parents all have a single value: its root for every
    # class and the estimates of its children, in the cells of ``single``
    none_root: np.ndarray
    none_child: np.ndarray
    alpha: float
    # Divides the smoothed counts, so that their products stay near 1
    scale: float
    # Number of children after which the logarithm of a product is taken; 0
    # when no product can overflow
    flush: int
    # The class-level Naive Bayes: log-prior and log-conditionals of the value
    # ``v`` of the attribute ``j`` of the data, at ``voff[j] + v``
    b_root: np.ndarray
    b_disc: np.ndarray
    voff: np.ndarray


def pair_offsets(cards, first, n_classes):
    """``pair_off`` of :class:`JointCounts`, with the number of cells last."""
    return np.concatenate([[0], np.cumsum(cards * first[:-1] * n_classes)])


def triple_offsets(cards, first, n_classes):
    """``triple_off`` of :class:`JointCounts`, with the number of cells last."""
    k, j = np.tril_indices(len(cards), -1)
    return np.concatenate([[0], np.cumsum(cards[j] * cards[k] * first[j] * n_classes)])


@nb.njit(**_INTERNAL)
def _row_cells(codes_t, y, first, n_classes, lo, hi):
    """Cell of the value of every attribute of the samples ``lo:hi`` in a row
    of counts, by sample."""
    cells = np.empty((hi - lo, codes_t.shape[0]), dtype=np.int32)
    for i in range(codes_t.shape[0]):
        column = codes_t[i]
        for r in range(lo, hi):
            cells[r - lo, i] = (first[i] + column[r]) * n_classes + y[r]
    return cells


@_Kernel
def count_joint_pairs(codes_t, y, first, pair_off, n_classes):
    """``single`` and ``pair`` of :class:`JointCounts`, from the codes of the
    attributes, shape (n_attrs, n)."""
    n_attrs, n = codes_t.shape
    single = np.zeros(first[-1] * n_classes, dtype=np.int64)
    pair = np.zeros(pair_off[-1], dtype=np.int32)
    for lo in range(0, n, _COUNT_ROWS):
        hi = min(n, lo + _COUNT_ROWS)
        cells = _row_cells(codes_t, y, first, n_classes, lo, hi)
        for r in range(hi - lo):
            for i in range(n_attrs):
                single[cells[r, i]] += 1
        for j in nb.prange(1, n_attrs):
            column = codes_t[j]
            width = first[j] * n_classes
            for r in range(hi - lo):
                row = pair_off[j] + np.int64(column[lo + r]) * width
                sample = cells[r]
                for i in range(np.uintp(j)):
                    pair[np.uintp(row + sample[i])] += 1
    return single, pair


@_Kernel
def count_joint_triples(codes_t, y, cards, first, triple_off, n_classes, triple):
    """Add the training samples to ``triple`` of :class:`JointCounts`."""
    n_attrs, n = codes_t.shape
    n_pairs = n_attrs * (n_attrs - 1) // 2
    upper = np.empty(n_pairs, dtype=np.int64)
    for k in range(1, n_attrs):
        upper[k * (k - 1) // 2 : k * (k + 1) // 2] = k
    for lo in range(0, n, _COUNT_ROWS):
        hi = min(n, lo + _COUNT_ROWS)
        cells = _row_cells(codes_t, y, first, n_classes, lo, hi)
        for p in nb.prange(n_pairs):
            k = upper[p]
            j = p - k * (k - 1) // 2
            xj, xk = codes_t[j], codes_t[k]
            width = first[j] * n_classes
            for r in range(hi - lo):
                state = np.int64(xj[lo + r]) * cards[k] + xk[lo + r]
                row = triple_off[p] + state * width
                sample = cells[r]
                for i in range(np.uintp(j)):
                    triple[np.uintp(row + sample[i])] += 1


@nb.njit(**_INTERNAL, error_model="numpy")
def _state_constants(count, out, norm, n_children, log_hits, denominators):
    """In ``out``, for states with ``count`` training samples, the logarithm
    of the root ``P(y, x_p)``, ``log_hits[count] - norm``, minus those of the
    denominators of the children: ``denominators[g, count]`` for
    ``n_children[g]`` of them."""
    for s in range(count.shape[0]):
        out[s] = log_hits[count[s]] - norm
        for g in range(n_children.shape[0]):
            out[s] -= n_children[g] * denominators[g, count[s]]


@nb.njit(cache=True, error_model="numpy")
def joint_constants(
    order, single, pair, pair_off, cards, first, card_group, denominators, n, alpha
):
    """``single_log`` and ``pair_log`` of :class:`JointCounts`, and the
    number of states seen in training of the component of every attribute and
    of every pair, in the order of ``triple_off``. With one parent, only
    those of the attributes. ``denominators[g, k]`` is
    ``log((k + alpha * card) / scale)`` for the attributes of the group
    ``card_group[i] = g``, with as many values."""
    n_attrs = cards.shape[0]
    n_classes = single.shape[0] // first[-1]
    single_log, pair_log = (
        np.empty(single.shape[0]),
        np.empty(pair.shape[0] if order == 2 else 0),
    )
    log_hits = np.log(np.arange(n + 1) + alpha)
    seen_one = np.zeros(n_attrs, dtype=np.int64)
    seen_two = np.zeros(n_attrs * (n_attrs - 1) // 2, dtype=np.int64)
    n_children = np.zeros(denominators.shape[0], dtype=np.int64)
    for i in range(n_attrs):
        n_children[card_group[i]] += 1
    for k in range(n_attrs):
        n_children[card_group[k]] -= 1
        lo, hi = first[k] * n_classes, first[k + 1] * n_classes
        _state_constants(
            single[lo:hi],
            single_log[lo:hi],
            np.log(n + alpha * n_classes * cards[k]),
            n_children,
            log_hits,
            denominators,
        )
        seen_one[k] = np.count_nonzero(single[lo:hi])
        for j in range(k if order == 2 else 0):
            n_children[card_group[j]] -= 1
            norm = np.log(n + alpha * n_classes * cards[j] * cards[k])
            for v in range(cards[k]):
                row = pair_off[k] + v * first[k] * n_classes
                lo, hi = row + first[j] * n_classes, row + first[j + 1] * n_classes
                _state_constants(
                    pair[lo:hi],
                    pair_log[lo:hi],
                    norm,
                    n_children,
                    log_hits,
                    denominators,
                )
                seen_two[k * (k - 1) // 2 + j] += np.count_nonzero(pair[lo:hi])
            n_children[card_group[j]] += 1
        n_children[card_group[k]] += 1
    return single_log, pair_log, seen_one, seen_two


@nb.njit(cache=True, inline="always")
def _smoothed_row(row, sample, n_attrs, n_classes, inverse, shift, out):
    """Smoothed counts of the first ``n_attrs`` attributes in a row, over the
    scale, in ``out[i, c]``, flat; ``sample[i]`` is the cell of the value of
    ``i`` and the first class."""
    t = np.uintp(0)
    for i in range(np.uintp(n_attrs)):
        cell = np.uintp(sample[i])
        for c in range(np.uintp(n_classes)):
            out[t] = row[cell + c] * inverse + shift
            t += np.uintp(1)


@nb.njit(cache=True, inline="always")
def _multiply(target, factors, size):
    for t in range(np.uintp(size)):
        target[t] *= factors[t]


@nb.njit(cache=True, inline="always")
def _multiply_columns(target, factors, n_rows, n_classes):
    """``target[c] *= prod_i factors[i, c]``, with ``factors`` flat."""
    if n_classes == 2:
        a, b = target[0], target[1]
        for i in range(np.uintp(n_rows)):
            a *= factors[np.uintp(2) * i]
            b *= factors[np.uintp(2) * i + np.uintp(1)]
        target[0], target[1] = a, b
        return
    for i in range(np.uintp(n_rows)):
        for c in range(np.uintp(n_classes)):
            target[c] *= factors[i * np.uintp(n_classes) + c]


@nb.njit(cache=True, inline="always")
def _take_logs(product, logs, lo, hi):
    """Move the products ``lo:hi`` of a sample to their logarithms."""
    for t in range(lo, hi):
        logs[t] += np.log(product[t])
        product[t] = 1.0


@nb.njit(cache=True, inline="always")
def _multiply_own(product, logs, lo, factors, n_rows, n_classes, flush):
    """Multiply the ``n_rows`` children in ``factors`` into the component at
    ``lo``, taking logarithms every ``flush`` of them."""
    if not flush:
        own = product[lo : lo + n_classes]
        _multiply_columns(own, factors, n_rows, n_classes)
        return
    for i in range(0, n_rows, flush):
        own = product[lo : lo + n_classes]
        part = factors[i * n_classes :]
        _multiply_columns(own, part, min(flush, n_rows - i), n_classes)
        _take_logs(product, logs, lo, lo + n_classes)


@nb.njit(**_INTERNAL, error_model="numpy")
def _pair_products(lo, codes, cells, tables, products, logs, factors):
    """Product of the numerators of the children of every component with one
    parent, for the samples of a block, in ``products[r]``, of shape
    (n_attrs, n_classes) flat, and the part already in ``logs[r]``."""
    n_classes = tables.class_count.shape[0]
    inverse, flush = 1.0 / tables.scale, tables.flush
    shift = tables.alpha * inverse
    for j in range(1, tables.attrs.shape[0]):
        width = tables.first[j] * n_classes
        size = j * n_classes
        for b in range(products.shape[0]):
            start = tables.pair_off[j] + codes[lo + b, j] * width
            row = tables.pair[start : start + width]
            _smoothed_row(row, cells[b], j, n_classes, inverse, shift, factors)
            _multiply(products[b], factors, size)
            _multiply_own(products[b], logs[b], size, factors, j, n_classes, flush)
            if flush and j % flush == 0:
                _take_logs(products[b], logs[b], 0, size)


@nb.njit(**_INTERNAL, error_model="numpy")
def _triple_products(lo, codes, cells, tables, products, logs, factors):
    """:func:`_pair_products` of the components with two parents, the pair
    ``j < k`` in the position ``k * (k - 1) // 2 + j``."""
    n_classes = tables.class_count.shape[0]
    inverse, flush = 1.0 / tables.scale, tables.flush
    shift = tables.alpha * inverse
    n = products.shape[0]
    for k in range(1, tables.attrs.shape[0]):
        pk = k * (k - 1) // 2
        n_values = tables.cards[k]
        for j in range(1, k):
            pj = j * (j - 1) // 2
            width = tables.first[j] * n_classes
            size = j * n_classes
            for b in range(n):
                state = codes[lo + b, j] * n_values + codes[lo + b, k]
                start = tables.triple_off[pk + j] + state * width
                row = tables.triple[start : start + width]
                _smoothed_row(row, cells[b], j, n_classes, inverse, shift, factors)
                product = products[b]
                _multiply(product[pj * n_classes :], factors, size)
                _multiply(product[pk * n_classes :], factors, size)
                own = (pk + j) * n_classes
                _multiply_own(product, logs[b], own, factors, j, n_classes, flush)
                if flush and j % flush == 0:
                    _take_logs(product, logs[b], pk * n_classes, own)
        if flush:
            # The pairs of k have multiplied all their children below k; those
            # before k, one more for every k
            begin = 0 if k % flush == 0 else pk * n_classes
            for b in range(n):
                _take_logs(products[b], logs[b], begin, (pk + k) * n_classes)


@nb.njit(cache=True, inline="always")
def _pair_count(i, vi, j, vj, c, tables):
    """``N(x_i = vi, x_j = vj, y = c)``."""
    if i > j:
        i, vi, j, vj = j, vj, i, vi
    n_classes = tables.class_count.shape[0]
    row = tables.pair_off[j] + vj * tables.first[j] * n_classes
    return tables.pair[row + (tables.first[i] + vi) * n_classes + c]


@nb.njit(cache=True, inline="always")
def _triple_count(i, vi, j, vj, k, vk, c, tables):
    """``N(x_i = vi, x_j = vj, x_k = vk, y = c)``, with ``i < j``."""
    if k < j:
        j, vj, k, vk = k, vk, j, vj
        if j < i:
            i, vi, j, vj = j, vj, i, vi
    n_classes = tables.class_count.shape[0]
    row = tables.triple_off[k * (k - 1) // 2 + j]
    row += (vj * tables.cards[k] + vk) * tables.first[j] * n_classes
    return tables.triple[row + (tables.first[i] + vi) * n_classes + c]


@nb.njit(**_INTERNAL)
def _state_count(a, b, pcodes, c, tables):
    """Training samples of class ``c`` with the values of the parents ``a``
    and ``b`` (-1 for a parent with a single value, or for none)."""
    if a < 0 and b < 0:
        return tables.class_count[c]
    if a >= 0 and b >= 0:
        return np.int64(_pair_count(a, pcodes[a], b, pcodes[b], c, tables))
    p = max(a, b)
    n_classes = tables.class_count.shape[0]
    return np.int64(tables.single[(tables.first[p] + pcodes[p]) * n_classes + c])


@nb.njit(**_INTERNAL)
def _joint_factors(a, b, codes, pcodes, c, tables, out):
    """Logarithms of the root, in ``out[0]``, and of the child ``i`` of
    ``attrs``, in ``out[1 + i]``, of the component of parents ``a`` and ``b``
    (see :func:`_state_count`) for a sample and the class ``c``. A child with
    code -1 adds nothing. Returns their sum."""
    n_classes = tables.class_count.shape[0]
    cards, alpha = tables.cards, tables.alpha
    count = _state_count(a, b, pcodes, c, tables)
    grid = n_classes
    grid *= cards[a] if a >= 0 else 1
    grid *= cards[b] if b >= 0 else 1
    out[0] = np.log((count + alpha) / (tables.class_count.sum() + alpha * grid))
    total = out[0]
    for i in range(cards.shape[0]):
        out[1 + i] = 0.0
        v = codes[i]
        if i == a or i == b or v < 0:
            continue
        if a < 0 and b < 0:
            hits = tables.single[(tables.first[i] + v) * n_classes + c]
        elif a < 0 or b < 0:
            p = max(a, b)
            hits = _pair_count(p, pcodes[p], i, v, c, tables)
        else:
            hits = _triple_count(a, pcodes[a], b, pcodes[b], i, v, c, tables)
        out[1 + i] = np.log(hits + alpha) - np.log(count + alpha * cards[i])
        total += out[1 + i]
    return total


@nb.njit(**_INTERNAL)
def _backoff_joint(codes, tables, out):
    """Class-level Naive Bayes joint of a sample."""
    for c in range(out.shape[0]):
        out[c] = tables.b_root[c]
        for i in range(codes.shape[0]):
            if codes[i] >= 0:
                out[c] += tables.b_disc[c, tables.voff[tables.attrs[i]] + codes[i]]


@nb.njit(cache=True, inline="always")
def _add_exp(value, weight, c, peak, total):
    """Add ``weight * exp(value)`` to ``total[c] * exp(peak[c])``."""
    if value > peak[c]:
        total[c] = total[c] * np.exp(peak[c] - value) + weight
        peak[c] = value
    elif value > -np.inf:
        total[c] += weight * np.exp(value - peak[c])


@nb.njit(**_INTERNAL, error_model="numpy")
def _add_component(a, b, codes, pcodes, punseen, weight, least, tables, peak, total):
    """Add a component, counted ``weight`` times, to the pool of a sample;
    returns ``weight``, or 0 when the values of its parents were seen fewer
    than ``least`` times."""
    if weight == 0 or (a >= 0 and punseen[a]) or (b >= 0 and punseen[b]):
        return 0
    freq = 0
    for c in range(peak.shape[0]):
        freq += _state_count(a, b, pcodes, c, tables)
    if freq < least:
        return 0
    factors = np.empty(1 + codes.shape[0])
    for c in range(peak.shape[0]):
        value = _joint_factors(a, b, codes, pcodes, c, tables, factors)
        _add_exp(value, weight, c, peak, total)
    return weight


@nb.njit(**_INTERNAL, error_model="numpy")
def _pool_one_by_one(codes, pcodes, punseen, n_const, order, least, tables, out):
    """Pooled score of a sample, a component at a time: the samples with a
    value never seen in training."""
    n_attrs, n_classes = codes.shape[0], out.shape[0]
    peak, total = np.full(n_classes, -np.inf), np.zeros(n_classes)
    n_active = 0
    # The components without, with one and with two parents of several values
    weight = n_const if order == 1 else n_const * (n_const - 1) // 2
    n_active += _add_component(
        -1, -1, codes, pcodes, punseen, weight, least, tables, peak, total
    )
    weight = 1 if order == 1 else n_const
    for a in range(n_attrs):
        n_active += _add_component(
            a, -1, codes, pcodes, punseen, weight, least, tables, peak, total
        )
        for b in range(a + 1, n_attrs if order == 2 else 0):
            n_active += _add_component(
                a, b, codes, pcodes, punseen, 1, least, tables, peak, total
            )
    if n_active == 0:
        _backoff_joint(codes, tables, out)
        return
    for c in range(n_classes):
        out[c] = peak[c] + np.log(total[c]) - np.log(n_active)


@nb.njit(cache=True, inline="always")
def _component_cells(order, codes, tables, out):
    """Index among the values of ``single`` (one parent) or ``pair`` (two) of
    the parents of every component, for a sample."""
    m = 0
    for k in range(tables.cards.shape[0]):
        if order == 1:
            out[k] = tables.first[k] + codes[k]
            continue
        row = tables.pair_off[k] // tables.class_count.shape[0]
        row += codes[k] * tables.first[k]
        for j in range(k):
            out[m] = row + tables.first[j] + codes[j]
            m += 1


@nb.njit(**_INTERNAL, error_model="numpy")
def _add_products(freq, constants, cells, products, weight, least, total):
    """Add to ``total`` the joints of the components of a sample, whose
    parents have the values ``cells``, each counted ``weight`` times. Returns
    the number of components added."""
    n_classes = total.shape[0]
    n_active = 0
    for m in range(cells.shape[0]):
        if freq[cells[m]] >= least:
            n_active += weight
            for c in range(n_classes):
                joint = products[m * n_classes + c]
                joint *= constants[cells[m] * n_classes + c]
                total[c] += weight * joint
    return n_active


@nb.njit(**_INTERNAL, error_model="numpy")
def _add_log_products(
    freq, constants, cells, products, logs, weight, least, peak, total
):
    """:func:`_add_products` in logarithms, in ``peak`` and ``total`` as in
    :func:`_add_exp`."""
    n_classes = total.shape[0]
    n_active = 0
    for m in range(cells.shape[0]):
        if freq[cells[m]] >= least:
            n_active += weight
            for c in range(n_classes):
                t = m * n_classes + c
                value = np.log(products[t]) + logs[t]
                value += constants[cells[m] * n_classes + c]
                _add_exp(value, weight, c, peak, total)
    return n_active


@_Kernel
def joint_pooled_scores(codes, pcodes, punseen, n_const, order, least, tables):
    """Pooled score ``log mean_m P_m(y, x)`` of every sample and class, shape
    (n, n_classes), over the components with ``order`` parents (1 or 2) whose
    parent values were seen at least ``least`` times in training, from the
    :class:`JointCounts` ``tables``. Equals the arithmetic pool of
    :func:`~skbn._kernels._spnde.pooled_scores`.

    ``codes``, ``pcodes`` and ``punseen`` are the fields of
    :class:`~skbn._kernels._states.EvaluationInputs`, only with the columns
    of ``tables.attrs``, and ``n_const`` the number of attributes of
    ``tables.const`` with their value in every sample: a component with them
    among its parents is that of the other parents.
    """
    n, n_attrs = codes.shape
    n_classes = tables.class_count.shape[0]
    n_pairs = n_attrs * (n_attrs - 1) // 2 if order == 2 else 0
    scores = np.empty((n, n_classes))
    n_cells = (n_attrs + n_pairs) * n_classes
    # The products of a block stay within 512 KB
    size = max(1, min(256, (1 << 16) // max(n_cells, 1)))
    # With two parents, those of one parent only count with constant ones
    singles = order == 1 or tables.const.shape[0] > 0
    for block in nb.prange((n + size - 1) // size):
        lo, hi = block * size, min(n, (block + 1) * size)
        cells = np.empty((hi - lo, n_attrs), dtype=np.int64)
        complete = True
        for r in range(lo, hi):
            for i in range(n_attrs):
                if codes[r, i] < 0 or punseen[r, i]:
                    complete = False
                cells[r - lo, i] = (tables.first[i] + pcodes[r, i]) * n_classes
        one = np.ones((hi - lo, n_attrs * n_classes))
        two = np.ones((hi - lo, n_pairs * n_classes))
        logs_one = np.zeros(one.shape if tables.flush else (hi - lo, 0))
        logs_two = np.zeros(two.shape if tables.flush else (hi - lo, 0))
        factors = np.empty(n_attrs * n_classes)
        if singles:
            _pair_products(lo, pcodes, cells, tables, one, logs_one, factors)
        if order == 2:
            _triple_products(lo, pcodes, cells, tables, two, logs_two, factors)
        single_cells = np.empty(n_attrs, dtype=np.int64)
        pair_cells = np.empty(n_pairs, dtype=np.int64)
        for r in range(lo, hi):
            i = r - lo
            if not complete:
                skip = False
                for j in range(n_attrs):
                    skip |= codes[r, j] < 0 or punseen[r, j]
                if skip:
                    _pool_one_by_one(
                        codes[r],
                        pcodes[r],
                        punseen[r],
                        n_const[r],
                        order,
                        least,
                        tables,
                        scores[r],
                    )
                    continue
            weight = 1 if order == 1 else n_const[r]
            n_none = n_const[r] if order == 1 else weight * (weight - 1) // 2
            if weight:
                _component_cells(1, pcodes[r], tables, single_cells)
            if order == 2:
                _component_cells(2, pcodes[r], tables, pair_cells)
            total = np.zeros(n_classes)
            if not tables.flush:
                n_active = _add_products(
                    tables.single_freq,
                    tables.single_joint,
                    single_cells[: n_attrs if weight else 0],
                    one[i],
                    weight,
                    least,
                    total,
                )
                n_active += _add_products(
                    tables.pair_freq,
                    tables.pair_joint,
                    pair_cells,
                    two[i],
                    1,
                    least,
                    total,
                )
                if n_none and tables.class_count.sum() >= least:
                    n_active += n_none
                    for c in range(n_classes):
                        joint = n_none * tables.none_root[c]
                        for j in range(n_attrs):
                            joint *= tables.none_child[cells[i, j] + c]
                        total[c] += joint
                if n_active and total.min() > _MIN_JOINT:
                    for c in range(n_classes):
                        scores[r, c] = np.log(total[c]) - np.log(n_active)
                    continue
                total[:] = 0.0
            peak = np.full(n_classes, -np.inf)
            no_logs = np.zeros(0 if tables.flush else n_cells)
            n_active = _add_component(
                -1,
                -1,
                pcodes[r],
                pcodes[r],
                punseen[r],
                n_none,
                least,
                tables,
                peak,
                total,
            )
            n_active += _add_log_products(
                tables.single_freq,
                tables.single_log,
                single_cells[: n_attrs if weight else 0],
                one[i],
                logs_one[i] if tables.flush else no_logs,
                weight,
                least,
                peak,
                total,
            )
            n_active += _add_log_products(
                tables.pair_freq,
                tables.pair_log,
                pair_cells,
                two[i],
                logs_two[i] if tables.flush else no_logs,
                1,
                least,
                peak,
                total,
            )
            if n_active == 0:
                _backoff_joint(codes[r], tables, scores[r])
                continue
            for c in range(n_classes):
                scores[r, c] = peak[c] + np.log(total[c]) - np.log(n_active)
    return scores


@_Kernel
def joint_component_scores(
    codes, pcodes, punseen, const_unseen, parents, least, tables, per_factor
):
    """:func:`~skbn._kernels._spnde.component_scores` from the
    :class:`JointCounts` ``tables``, one component after another.

    ``parents[m, q]`` is a position of ``tables.attrs``, or ``-1 - i`` for
    the attribute ``tables.const[i]``, whose value in a sample is not that of
    training where ``const_unseen[r, i]``."""
    n, n_attrs = codes.shape
    n_models, order = parents.shape
    n_features = n_attrs + tables.const.shape[0]
    n_classes = tables.class_count.shape[0]
    n_factors = 1 + n_features - order if per_factor else 1
    out = np.zeros((n, n_classes, n_models, n_factors))
    active = np.zeros((n, n_models), dtype=np.bool_)
    fallback = np.zeros((n, n_classes))
    for r in nb.prange(n):
        factors = np.empty(1 + n_attrs)
        for m in range(n_models):
            a, b = parents[m, 0], parents[m, order - 1] if order == 2 else -1
            unseen = const_unseen[r, -1 - a] if a < 0 else punseen[r, a]
            if order == 2:
                unseen |= const_unseen[r, -1 - b] if b < 0 else punseen[r, b]
            freq = 0
            for c in range(n_classes):
                freq += _state_count(a, b, pcodes[r], c, tables)
            active[r, m] = freq >= least and not unseen
            for c in range(n_classes):
                count = _state_count(a, b, pcodes[r], c, tables)
                if count == 0 and not active[r, m]:
                    continue
                total = _joint_factors(a, b, codes[r], pcodes[r], c, tables, factors)
                if not per_factor:
                    out[r, c, m, 0] = total
                    continue
                out[r, c, m, 0] = factors[0]
                for i in range(n_attrs):
                    j = tables.attrs[i]
                    if i == a or i == b:
                        continue
                    t = 1 + j
                    for q in range(order):
                        p = parents[m, q]
                        t -= (tables.const[-1 - p] if p < 0 else tables.attrs[p]) < j
                    out[r, c, m, t] = factors[1 + i]
        if not active[r].any():
            _backoff_joint(codes[r], tables, fallback[r])
    return out, active, fallback
