"""Fit of the ensembles of discrete attributes with one table of counts per
pair or triple of attributes (:class:`~skbn._kernels.JointCounts`)."""

# Authors: scikit-bayes developers
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np

from ._kernels import (
    _MAX_EXPONENT,
    _MAX_LIGHT,
    JointCounts,
    _threads,
    count_joint_pairs,
    count_joint_triples,
    joint_constants,
    pair_offsets,
    triple_offsets,
)

# Tables of counts up to this size, in bytes, are used even when those of the
# states seen in training would take less memory
_SMALL_COUNTS = 1 << 24
# And larger ones, up to this size, when counting the children of every
# component takes longer than going through the table
_LARGE_COUNTS = 1 << 28


def _count_budget(n, n_attrs, n_components):
    return min(_LARGE_COUNTS, 8 * n * n_attrs * n_components)


def max_light(n_values, n_children):
    """Most training rows of a light state (see :class:`SPnDETables`) of
    children with ``n_values`` values in all. A dense row of children with
    many values takes more memory than it saves in time, so it is left for the
    states with more rows, although not for so many that comparing a sample
    with all of them takes longer."""
    return max(_MAX_LIGHT, min(4 * _MAX_LIGHT, n_values // max(4 * n_children, 1)))


def _state_bytes(counts, n_values, n_children):
    """Memory of the estimates of the children, with ``n_values`` values in
    all, of the states with ``counts`` training rows (see SPnDETables)."""
    heavy = counts > max_light(n_values, n_children)
    return 8 * n_values * np.count_nonzero(heavy) + 4 * int(counts[~heavy].sum())


def fit_joint_counts(codes, y, cards, order, alpha, n_classes, backoff, voff, n_jobs):
    """The :class:`~skbn._kernels.JointCounts` of the ensemble with ``order``
    parents (1 or 2) of complete discrete data, and the number of augmented
    states seen in training of every component, or None when the ensemble is
    better kept state by state: when the counts of every combination of
    values take more memory than the estimates of the states seen, or when
    ``alpha`` is too small for the range of a double.

    ``codes`` are the values of the training samples, ``cards`` their numbers
    and ``backoff`` the log-prior and the log-conditionals of the class-level
    Naive Bayes, with those of the attribute ``j`` from column ``voff[j]``.
    """
    n = len(y)
    attrs, const = np.flatnonzero(cards > 1), np.flatnonzero(cards == 1)
    cards = cards[attrs].astype(np.int64)
    n_attrs = len(attrs)
    # Every smoothed count is at most 2**exponent times larger or smaller than
    # the scale
    scale = np.sqrt(alpha) * np.sqrt(n + alpha)
    exponent = 0.5 * np.log2(n / alpha + 1) if alpha > 0 else np.inf
    if n_attrs == 0 or 16 * exponent > _MAX_EXPONENT:
        return None
    flush = 0
    if n_attrs * exponent > _MAX_EXPONENT:
        flush = int(_MAX_EXPONENT / exponent)

    first = np.concatenate([[0], np.cumsum(cards)]).astype(np.int64)
    pair_off = pair_offsets(cards, first, n_classes)
    codes_t = np.ascontiguousarray(codes[:, attrs].T)
    y = y.astype(np.int64)
    needed = 4 * int(pair_off[-1])
    if needed > max(_SMALL_COUNTS, _count_budget(n, n_attrs, n_attrs)):
        if order == 2:
            return None
        # The codes have 16 bits
        counts = np.concatenate(
            [np.bincount(c.astype(np.int64) * n_classes + y) for c in codes_t]
        )
        if needed > _state_bytes(counts, int(first[-1]), n_attrs):
            return None
    triple, triple_off = np.zeros(0, dtype=np.uint16), np.zeros(1, dtype=np.int64)
    with _threads(n_jobs):
        single, pair = count_joint_pairs(codes_t, y, first, pair_off, n_classes)
        if order == 2:
            dtype = np.uint16 if n < 1 << 16 else np.int32
            triple_off = triple_offsets(cards, first, n_classes)
            needed = int(triple_off[-1]) * np.dtype(dtype).itemsize
            other = _state_bytes(pair, int(first[-1]), n_attrs)
            budget = _count_budget(n, n_attrs, n_attrs * (n_attrs - 1) // 2)
            if needed > max(_SMALL_COUNTS, budget, other):
                return None
            triple = np.zeros(triple_off[-1], dtype=dtype)
            count_joint_triples(codes_t, y, cards, first, triple_off, n_classes, triple)

    different, card_group = np.unique(cards, return_inverse=True)
    denominators = np.log(
        (np.arange(n + 1) + alpha * different[:, None].astype(float)) / scale
    )
    single_log, pair_log, seen_one, seen_two = joint_constants(
        order,
        single,
        pair,
        pair_off,
        cards,
        first,
        card_group,
        denominators,
        n,
        alpha,
    )
    class_count = np.bincount(y, minlength=n_classes)
    values = np.repeat(cards, cards)
    none_child = (single.reshape(-1, n_classes) + alpha) / (
        class_count + alpha * values[:, None]
    )
    empty = np.zeros(0)
    tables = JointCounts(
        attrs=attrs.astype(np.int64),
        const=const.astype(np.int64),
        cards=cards,
        first=first,
        class_count=class_count,
        single=single,
        pair=pair,
        pair_off=pair_off,
        triple=triple,
        triple_off=triple_off,
        single_log=single_log,
        pair_log=pair_log,
        single_joint=empty if flush else np.exp(single_log),
        pair_joint=empty if flush else np.exp(pair_log),
        single_freq=single.reshape(-1, n_classes).sum(axis=1),
        pair_freq=pair[: len(pair_log)]
        .reshape(-1, n_classes)
        .sum(axis=1, dtype=np.int64),
        none_root=(class_count + alpha) / (n + alpha * n_classes),
        none_child=none_child.ravel(),
        alpha=float(alpha),
        scale=float(scale),
        flush=flush,
        b_root=backoff[0],
        b_disc=backoff[1],
        voff=voff,
    )
    return tables, seen_one, seen_two, np.count_nonzero(class_count)


def components(parents, n_features, tables):
    """The parents of every component as positions in ``tables.attrs``, or
    ``-1 - i`` for the attribute ``tables.const[i]``."""
    position = np.empty(n_features, dtype=np.int64)
    position[tables.attrs] = np.arange(len(tables.attrs))
    position[tables.const] = -1 - np.arange(len(tables.const))
    return position[parents]


def states_seen(parents, seen_one, seen_two, seen_none):
    """Number of augmented states seen in training of every component, from
    those of the attributes and pairs with several values, for the parents
    given by :func:`components`."""
    low, high = parents.min(axis=1), parents.max(axis=1)
    out = np.full(len(parents), seen_none)
    one = (high >= 0) & ((low < 0) | (parents.shape[1] == 1))
    out[one] = seen_one[high[one]]
    two = (low >= 0) & ~one
    out[two] = seen_two[high[two] * (high[two] - 1) // 2 + low[two]]
    return out
