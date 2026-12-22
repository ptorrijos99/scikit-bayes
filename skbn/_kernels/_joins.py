"""Compiled kernels of the n-joins (AnJE and ALR).

The cells of the n-joins live in one key space: key 0 is the class prior and
join ``j`` owns the keys ``join_off[j] + sum_q codes[a_q] * strides[j, q]``.
``codes_t`` holds the attribute codes transposed, shape (n_features, n), so
that the codes of a join are read contiguously. The table holds a row per
cell seen in training (in the order of the sorted ``cell_keys``), then the
empty row ``n_seen + j`` shared by the unseen cells of join ``j``. The row of
a key comes from the dense map ``row_of_cell`` or, when the key space is too
large for it (``row_of_cell`` is empty), from a binary search in
``cell_keys``.
"""

# Authors: scikit-bayes developers
# SPDX-License-Identifier: BSD-3-Clause

import numba as nb
import numpy as np

from ._runtime import _BLOCK_ROWS, _find, _Kernel


@nb.njit(cache=True, inline="always")
def _join_key(codes_t, r, j, joins, strides, join_off):
    key = join_off[j]
    for q in range(joins.shape[1]):
        v = codes_t[joins[j, q], r]
        if v < 0:
            return -1
        key += v * strides[j, q]
    return key


@nb.njit(cache=True, inline="always")
def _join_row(key, j, row_of_cell, cell_keys):
    if row_of_cell.shape[0]:
        return row_of_cell[key]
    row = _find(cell_keys, 0, cell_keys.shape[0], key)
    return row if row >= 0 else cell_keys.shape[0] + j


@_Kernel
def join_cells_seen(codes_t, joins, strides, join_off, n_keys):
    """Mask of the keys that occur in ``codes_t`` (key 0 always does).
    Rows with a negative (missing) code in a join are skipped for that join."""
    seen = np.zeros(n_keys, dtype=np.bool_)
    seen[0] = True
    n = codes_t.shape[1]
    for j in nb.prange(joins.shape[0]):  # joins own disjoint keys
        if joins.shape[1] == 2:
            first, second = codes_t[joins[j, 0]], codes_t[joins[j, 1]]
            s0, s1, off = strides[j, 0], strides[j, 1], join_off[j]
            for r in range(n):
                a, b = first[r], second[r]
                if a >= 0 and b >= 0:
                    seen[off + a * s0 + b * s1] = True
        else:
            for r in range(n):
                key = _join_key(codes_t, r, j, joins, strides, join_off)
                if key >= 0:
                    seen[key] = True
    return seen


@_Kernel
def join_key_counts(codes_t, y, joins, strides, join_off, n_keys, n_classes):
    """Training count of every key and class, shape (n_keys, n_classes); key 0
    (the class prior) counts every sample."""
    n = codes_t.shape[1]
    counts = np.zeros((n_keys, n_classes), dtype=np.int32)
    for r in range(n):
        counts[0, y[r]] += 1
    flat = counts.reshape(-1)
    for j in nb.prange(joins.shape[0]):  # joins own disjoint keys
        # The constants of the join read once (pairs, the common case, have
        # their own loop): about three times faster than reading them per row
        if joins.shape[1] == 2:
            first, second = codes_t[joins[j, 0]], codes_t[joins[j, 1]]
            s0, s1, off = strides[j, 0], strides[j, 1], join_off[j]
            for r in range(n):
                flat[(off + first[r] * s0 + second[r] * s1) * n_classes + y[r]] += 1
        else:
            for r in range(n):
                key = _join_key(codes_t, r, j, joins, strides, join_off)
                flat[key * n_classes + y[r]] += 1
    return counts


@_Kernel
def join_keys(codes_t, joins, strides, join_off):
    """Key of every sample and join, shape (n, n_joins); 0 when a join
    contains a missing (negative) code."""
    n = codes_t.shape[1]
    keys = np.empty((n, joins.shape[0]), dtype=np.int64)
    for r in nb.prange(n):
        for j in range(joins.shape[0]):
            key = _join_key(codes_t, r, j, joins, strides, join_off)
            keys[r, j] = key if key >= 0 else 0
    return keys


@_Kernel
def join_counts(
    codes_t, y, joins, strides, join_off, row_of_cell, cell_keys, n_classes, sw
):
    """Weighted count of every table row and class, shape (n_rows, n_classes),
    and the valid weight per join and class, shape (n_joins, n_classes).
    Row 0 (the class prior) counts every sample; rows with a negative
    (missing) code in a join are skipped for that join."""
    n = codes_t.shape[1]
    n_joins = joins.shape[0]
    weighted = sw.shape[0] > 0
    counts = np.zeros((cell_keys.shape[0] + n_joins, n_classes))
    join_class = np.zeros((n_joins, n_classes))
    for r in range(n):
        counts[0, y[r]] += sw[r] if weighted else 1.0
    for j in nb.prange(n_joins):  # joins own disjoint rows
        if joins.shape[1] == 2:
            first, second = codes_t[joins[j, 0]], codes_t[joins[j, 1]]
            s0, s1, off = strides[j, 0], strides[j, 1], join_off[j]
            for r in range(n):
                a, b = first[r], second[r]
                if a < 0 or b < 0:
                    continue
                w = sw[r] if weighted else 1.0
                key = off + a * s0 + b * s1
                yr = y[r]
                counts[_join_row(key, j, row_of_cell, cell_keys), yr] += w
                join_class[j, yr] += w
        else:
            for r in range(n):
                key = _join_key(codes_t, r, j, joins, strides, join_off)
                if key < 0:
                    continue
                w = sw[r] if weighted else 1.0
                yr = y[r]
                counts[_join_row(key, j, row_of_cell, cell_keys), yr] += w
                join_class[j, yr] += w
    return counts, join_class


@nb.njit(cache=True, inline="always")
def _block_rows(
    lo, hi, j0, j1, codes_t, joins, strides, join_off, row_of_cell, cell_keys, rows
):
    """Table row of the joins ``j0:j1`` (axis 0, from 0) for the samples
    ``lo:hi`` (axis 1)."""
    m = hi - lo
    for j in range(j0, j1):
        keys = rows[j - j0, :m]
        keys[:] = join_off[j]
        for q in range(joins.shape[1]):
            a, s = joins[j, q], strides[j, q]
            for i in range(m):
                keys[i] += codes_t[a, lo + i] * s
        if row_of_cell.shape[0]:
            for i in range(m):
                keys[i] = row_of_cell[keys[i]]
        else:
            for i in range(m):
                keys[i] = _join_row(keys[i], j, row_of_cell, cell_keys)


@nb.njit(cache=True, inline="always")
def _block_scores(rows, off, m, table):
    """Scores ``sum_rows table[row]`` of ``m`` samples whose rows are
    ``rows[:, off:off + m]``."""
    n_classes = table.shape[1]
    scores = np.empty((m, n_classes))
    for i in range(m):
        for c in range(n_classes):
            scores[i, c] = table[0, c]
    for j in range(rows.shape[0]):
        for i in range(m):
            row = rows[j, off + i]
            for c in range(n_classes):
                scores[i, c] += table[row, c]
    return scores


@nb.njit(cache=True)
def _block_size(n_joins):
    """Samples per block of :func:`_block_rows`, so that its buffer of
    ``n_joins`` rows per sample stays within about four million entries (32 MB)."""
    return max(1, min(_BLOCK_ROWS, (1 << 22) // max(n_joins, 1)))


@_Kernel
def join_rows(codes_t, joins, strides, join_off, row_of_cell, cell_keys, by_sample):
    """Table row of every join and sample, shape (n_joins, n), or (n, n_joins)
    with ``by_sample``."""
    n = codes_t.shape[1]
    n_joins = joins.shape[0]
    shape = (n, n_joins) if by_sample else (n_joins, n)
    rows = np.empty(shape, dtype=np.int32)
    block = _block_size(n_joins)
    n_blocks = (n + block - 1) // block
    for b in nb.prange(n_blocks):
        lo, hi = b * block, min(n, (b + 1) * block)
        buf = np.empty((n_joins, block), dtype=np.int64)
        _block_rows(
            lo,
            hi,
            0,
            n_joins,
            codes_t,
            joins,
            strides,
            join_off,
            row_of_cell,
            cell_keys,
            buf,
        )
        for j in range(n_joins):
            for i in range(hi - lo):
                if by_sample:
                    rows[lo + i, j] = buf[j, i]
                else:
                    rows[j, lo + i] = buf[j, i]
    return rows


@_Kernel
def join_scores(codes_t, joins, strides, join_off, row_of_cell, cell_keys, table):
    """Score of every sample and class: the sum of the table rows of its
    cells, shape (n, n_classes). Blocks of samples go over the joins in
    chunks, so that the buffer of their rows stays within 32 MB."""
    n = codes_t.shape[1]
    n_joins = joins.shape[0]
    n_classes = table.shape[1]
    scores = np.empty((n, n_classes))
    chunk = max(1, min(n_joins, (1 << 22) // _BLOCK_ROWS))
    n_blocks = (n + _BLOCK_ROWS - 1) // _BLOCK_ROWS
    for b in nb.prange(n_blocks):
        lo, hi = b * _BLOCK_ROWS, min(n, (b + 1) * _BLOCK_ROWS)
        buf = np.empty((chunk, _BLOCK_ROWS), dtype=np.int64)
        for i in range(lo, hi):
            for c in range(n_classes):
                scores[i, c] = table[0, c]
        for j0 in range(0, n_joins, chunk):
            j1 = min(n_joins, j0 + chunk)
            _block_rows(
                lo,
                hi,
                j0,
                j1,
                codes_t,
                joins,
                strides,
                join_off,
                row_of_cell,
                cell_keys,
                buf,
            )
            for j in range(j1 - j0):
                for i in range(hi - lo):
                    row = buf[j, i]
                    for c in range(n_classes):
                        scores[lo + i, c] += table[row, c]
    return scores


@nb.njit(cache=True)
def _binary_scores(rows, start, k, table, sums):
    """Two-class scores ``table[0] + sum_j table[rows[i, j]]`` of the ``k <= 4``
    samples ``start:start + k`` into ``sums``, each summed in join order."""
    n_joins = rows.shape[1]
    if k == 4:
        a, b, c, d = rows[start], rows[start + 1], rows[start + 2], rows[start + 3]
        a0 = b0 = c0 = d0 = table[0, 0]
        a1 = b1 = c1 = d1 = table[0, 1]
        for j in range(n_joins):
            a0 += table[a[j], 0]
            a1 += table[a[j], 1]
            b0 += table[b[j], 0]
            b1 += table[b[j], 1]
            c0 += table[c[j], 0]
            c1 += table[c[j], 1]
            d0 += table[d[j], 0]
            d1 += table[d[j], 1]
        sums[0, 0], sums[0, 1] = a0, a1
        sums[1, 0], sums[1, 1] = b0, b1
        sums[2, 0], sums[2, 1] = c0, c1
        sums[3, 0], sums[3, 1] = d0, d1
        return
    for i in range(k):
        sample = rows[start + i]
        s0, s1 = table[0, 0], table[0, 1]
        for j in range(n_joins):
            s0 += table[sample[j], 0]
            s1 += table[sample[j], 1]
        sums[i, 0], sums[i, 1] = s0, s1


@nb.njit(cache=True)
def _binary_residuals(s0, s1, y, w):
    """Softmax residuals ``w * (P(c | x) - [c == y])`` of the two scores of a
    sample, and its weighted log-loss."""
    peak = max(s0, s1)
    log_norm = peak + np.log(np.exp(s0 - peak) + np.exp(s1 - peak))
    loss = w * ((s0 if y == 0 else s1) - log_norm)
    r0 = np.exp(s0 - log_norm)
    r1 = np.exp(s1 - log_norm)
    if y == 0:
        r0 -= 1.0
    else:
        r1 -= 1.0
    return r0 * w, r1 * w, loss


@nb.njit(cache=True)
def _softmax_residuals(scores, y, w):
    """:func:`_binary_residuals` of any number of classes, in place; returns
    the log-loss."""
    peak = scores.max()
    total = 0.0
    for c in range(scores.shape[0]):
        total += np.exp(scores[c] - peak)
    log_norm = peak + np.log(total)
    loss = w * (scores[y] - log_norm)
    for c in range(scores.shape[0]):
        scores[c] = np.exp(scores[c] - log_norm)
    scores[y] -= 1.0
    for c in range(scores.shape[0]):
        scores[c] *= w
    return loss


@_Kernel
def join_objective(
    codes_t,
    y,
    joins,
    strides,
    join_off,
    row_of_cell,
    cell_keys,
    cached_rows,
    table,
    n_pieces,
    n_threads,
    sw,
):
    """Conditional negative log-likelihood of the scores of :func:`join_scores`
    and its derivative with respect to every table entry, shape
    (n_rows, n_classes).

    ``cached_rows`` holds the output of :func:`join_rows` for ``codes_t``
    (``by_sample`` with two classes), or is empty and the rows are computed
    block by block. ``sw`` holds per-sample weights (empty when unweighted).

    The result is the same to the last bit whatever the number of threads. The
    samples are split in ``n_pieces``, which must not depend on it, each with a
    gradient of its own. When a table too large for that leaves one piece,
    several threads share the samples to compute the residuals, and then the
    joins, which own disjoint rows of the gradient, to add them up: every entry
    sums the same terms in the same order as with one thread.
    """
    n = codes_t.shape[1]
    n_joins = joins.shape[0]
    n_rows, n_classes = table.shape
    weighted = sw.shape[0] > 0
    binary = n_classes == 2
    cached = cached_rows.shape[0 if binary else 1] == n
    block = _block_size(n_joins)
    grads = np.zeros((n_pieces, n_rows, n_classes))
    split = n_pieces == 1 and n_threads > 1
    resid = np.empty((n if split else 0, n_classes))
    loss = np.empty(n if split else 0)
    n_parts = n_threads if split else n_pieces
    nll = np.zeros(n_parts)
    size = (n + n_parts - 1) // n_parts
    for t in nb.prange(n_parts):
        buf = np.empty((0 if cached else n_joins, block), dtype=np.int64)
        local = np.empty((block if binary and not cached else 0, n_joins), np.int32)
        sums = np.empty((4, 2))
        # With split the residuals are kept, and the gradient added up later
        grad = grads[0 if split else np.int64(t)]
        for lo in range(t * size, min(n, (t + 1) * size), block):
            hi = min(n, (t + 1) * size, lo + block)
            m = hi - lo
            if not cached:
                _block_rows(
                    lo,
                    hi,
                    0,
                    n_joins,
                    codes_t,
                    joins,
                    strides,
                    join_off,
                    row_of_cell,
                    cell_keys,
                    buf,
                )
            if binary:
                if cached:
                    rows, off = cached_rows, lo
                else:
                    for j in range(n_joins):
                        for i in range(m):
                            local[i, j] = buf[j, i]
                    rows, off = local, 0
                for i0 in range(0, m, 4):
                    k = min(4, m - i0)
                    # The scores of four samples at once: each one is still
                    # summed in the order of the joins, but the four sums
                    # do not wait on each other
                    _binary_scores(rows, off + i0, k, table, sums)
                    for i in range(i0, i0 + k):
                        r0, r1, part = _binary_residuals(
                            sums[i - i0, 0],
                            sums[i - i0, 1],
                            y[lo + i],
                            sw[lo + i] if weighted else 1.0,
                        )
                        if split:
                            resid[lo + i, 0], resid[lo + i, 1] = r0, r1
                            loss[lo + i] = part
                            continue
                        nll[t] -= part
                        grad[0, 0] += r0
                        grad[0, 1] += r1
                        sample = rows[off + i]
                        for j in range(n_joins):
                            grad[sample[j], 0] += r0
                            grad[sample[j], 1] += r1
                continue
            if cached:
                scores = _block_scores(cached_rows, lo, m, table)
            else:
                scores = _block_scores(buf, 0, m, table)
            for i in range(m):
                part = _softmax_residuals(
                    scores[i], y[lo + i], sw[lo + i] if weighted else 1.0
                )
                if split:
                    loss[lo + i] = part
                    for c in range(n_classes):
                        resid[lo + i, c] = scores[i, c]
                    continue
                nll[t] -= part
                for c in range(n_classes):
                    grad[0, c] += scores[i, c]
            if split:
                continue
            for j in range(n_joins):
                for i in range(m):
                    row = cached_rows[j, lo + i] if cached else buf[j, i]
                    for c in range(n_classes):
                        grad[row, c] += scores[i, c]
    # A loop: the threads would share nll.sum(), and add up their parts in the
    # order in which they finish
    total = 0.0
    for t in range(n_parts):
        total += nll[t]
    if n_pieces > 1:
        return total, grads.sum(axis=0)
    grad = grads[0]
    if not split:
        return total, grad

    for i in range(n):
        total -= loss[i]
        for c in range(n_classes):
            grad[0, c] += resid[i, c]
    # The joins of the samples with missing values share the last row, which
    # the caller adds and drops: no join owns it
    n_own = cell_keys.shape[0] + n_joins
    n_parts = min(n_threads, n_joins)
    for t in nb.prange(n_parts):
        first, last = t * n_joins // n_parts, (t + 1) * n_joins // n_parts
        buf = np.empty((0 if cached else last - first, block), dtype=np.int64)
        for lo in range(0, n, block):
            hi = min(n, lo + block)
            if not cached:
                _block_rows(
                    lo,
                    hi,
                    first,
                    last,
                    codes_t,
                    joins,
                    strides,
                    join_off,
                    row_of_cell,
                    cell_keys,
                    buf,
                )
            if cached and binary:
                for i in range(lo, hi):
                    sample = cached_rows[i]
                    r0, r1 = resid[i, 0], resid[i, 1]
                    for j in range(first, last):
                        row = sample[j]
                        if row < n_own:
                            grad[row, 0] += r0
                            grad[row, 1] += r1
                continue
            for j in range(first, last):
                for i in range(lo, hi):
                    row = cached_rows[j, i] if cached else buf[j - first, i - lo]
                    if row < n_own:
                        for c in range(n_classes):
                            grad[row, c] += resid[i, c]
    return total, grad
