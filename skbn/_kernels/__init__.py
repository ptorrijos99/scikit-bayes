"""Compiled kernels of the estimators, compiled with Numba on first use and
cached on disk.

- :mod:`._runtime`: the dispatch to the serial or the parallel version of a
  kernel, the constants and the scalar helpers that all the kernels share;
- :mod:`._states`: the augmented states ``Y* = (y, x_p)`` of the training
  rows, shared by the SPnDEs and the conditionals of TAN and KDB, and the
  samples to evaluate (:class:`EvaluationInputs`);
- :mod:`._spnde`: the counts and scores of the SPnDEs of the AnDE family
  (:class:`SPnDETables`);
- :mod:`._counts`: the same scores from one table of counts per pair or triple
  of discrete attributes (:class:`JointCounts`);
- :mod:`._leave_one_out`: the SPnDEs evaluated on their training data without
  the sample they evaluate, and the weights learned from them;
- :mod:`._joins`: the n-joins of AnJE and ALR;
- :mod:`._weighted`: the scores and gradients of the discriminative weights;
- :mod:`._training`: the same objective from a compact form of the training
  samples (:class:`FactorCells`);
- :mod:`._conditional`: the conditionals of TAN and KDB
  (:class:`ConditionalTables`);
- :mod:`._encoding`: the encoding of the input columns, and the sufficient
  statistics and the log-likelihoods of MixedNB.

The evaluation kernels take the named tuples themselves and read their
fields by name, so the order of the fields does not matter.

The estimators import the kernels from this package, which re-exports them.
"""

# Authors: scikit-bayes developers
# SPDX-License-Identifier: BSD-3-Clause

from ._conditional import (
    ConditionalTables,
    conditional_mutual_info,
    conditional_scores,
    count_conditionals,
    count_states,
)
from ._counts import (
    _MAX_EXPONENT,
    JointCounts,
    count_joint_pairs,
    count_joint_triples,
    joint_component_scores,
    joint_constants,
    joint_pooled_scores,
    pair_offsets,
    triple_offsets,
)
from ._encoding import (
    _categorical_counts,
    _class_moments,
    _column_profiles,
    _column_ranges,
    _integer_codes,
    _naive_bayes_scores,
    _naive_bayes_terms,
    _table_codes,
)
from ._joins import (
    join_cells_seen,
    join_counts,
    join_key_counts,
    join_keys,
    join_objective,
    join_rows,
    join_scores,
)
from ._leave_one_out import (
    TrainingChildren,
    add_components,
    leave_one_out_joint,
    mixture_objective,
)
from ._runtime import (
    DISCRETE,
    GAUSSIAN,
    IGNORED,
    LOG_ZERO,
    _Kernel,
    _threads,
    gaussian_log_norms,
)
from ._spnde import (
    _MAX_LIGHT,
    SPnDETables,
    component_scores,
    count_pairs,
    count_tables,
    count_triples,
    dense_estimates,
    index_states,
    pooled_scores,
)
from ._states import EvaluationInputs, _state_index
from ._training import (
    JOINTS,
    OWN_JOINT,
    POSTERIORS,
    FactorCells,
    cells_objective,
    component_cells,
    expand_cells,
    store_cells,
    store_mixture,
    weigh_cells,
    weighted_mixture_objective,
)
from ._weighted import (
    _log_softmax,
    _pairwise_sum,
    _weighted_arithmetic_scores,
    _weighted_geometric_scores,
    _weighted_objective,
)

__all__ = [
    "DISCRETE",
    "GAUSSIAN",
    "IGNORED",
    "JOINTS",
    "LOG_ZERO",
    "_MAX_LIGHT",
    "_MAX_EXPONENT",
    "ConditionalTables",
    "EvaluationInputs",
    "FactorCells",
    "JointCounts",
    "OWN_JOINT",
    "POSTERIORS",
    "SPnDETables",
    "TrainingChildren",
    "_Kernel",
    "_categorical_counts",
    "_class_moments",
    "_column_profiles",
    "_column_ranges",
    "_integer_codes",
    "_log_softmax",
    "_naive_bayes_scores",
    "_naive_bayes_terms",
    "_pairwise_sum",
    "_state_index",
    "_table_codes",
    "_threads",
    "_weighted_arithmetic_scores",
    "_weighted_geometric_scores",
    "_weighted_objective",
    "add_components",
    "cells_objective",
    "component_scores",
    "conditional_mutual_info",
    "conditional_scores",
    "count_conditionals",
    "count_joint_pairs",
    "count_joint_triples",
    "count_pairs",
    "count_states",
    "count_tables",
    "count_triples",
    "dense_estimates",
    "gaussian_log_norms",
    "expand_cells",
    "index_states",
    "join_cells_seen",
    "join_counts",
    "join_key_counts",
    "join_keys",
    "join_objective",
    "join_rows",
    "join_scores",
    "joint_component_scores",
    "joint_constants",
    "joint_pooled_scores",
    "leave_one_out_joint",
    "mixture_objective",
    "pair_offsets",
    "pooled_scores",
    "triple_offsets",
    "component_cells",
    "store_cells",
    "weigh_cells",
    "store_mixture",
    "weighted_mixture_objective",
]
