"""
Averaged n-Dependence Estimators (AnDE) and their discriminative weighting.

This module implements ensembles of SuperParent n-Dependence Estimators
(SPnDEs) that support mixed data types (continuous, categorical, binary)
natively through the "Super-Class" strategy:

1.  **AnDE:** the generative AODE/A2DE ensemble [1]_ [2]_, pooled with the
    arithmetic mean (the standard model) or the geometric mean.
2.  **WeightedAnDE:** discriminative weights learned on top of AnDE, either
    one per component of the ensemble or one per factor of each component.

Both build on the generative fit of the ensemble in :mod:`skbn._spnde`.

The Averaged n-Join Estimators and ALR of Zaidi et al. [4]_ are built on
n-joins rather than SPnDEs and live in :mod:`skbn.anje`, together with their
extension to Gaussian children on the factors of the SPnDEs.

References
----------
.. [1] Webb, G. I., Boughton, J., & Wang, Z. (2005). Not so naive Bayes:
       Aggregating one-dependence estimators. Machine Learning, 58(1), 5-24.
.. [2] Webb, G. I., Boughton, J., Zheng, F., Ting, K. M., & Salem, H. (2011).
       Learning by extrapolation from marginal to full-multivariate probability
       distributions: Decreasingly naive Bayesian classification. Machine Learning, 86(2), 233-272.
.. [3] Zaidi, N. A., Webb, G. I., Carman, M. J., Petitjean, F., Buntine, W.,
       Hynes, M., & De Sterck, H. (2017). Efficient parameter learning of
       Bayesian network classifiers. Machine Learning, 106(9-10), 1289-1329.
.. [4] Zaidi, N. A., Webb, G. I., Carman, M. J., Petitjean, F., & Cerquides, J. (2016).
       ALR^n: Accelerated higher-order logistic regression. Machine Learning, 104(2-3), 151-194.
.. [5] Zheng, X., Lin, Z., Xu, H., Chen, C., & Ye, T. (2015). Efficient
       learning ensemble SuperParent-one-dependence estimator by maximizing
       conditional log likelihood. Expert Systems with Applications, 42,
       7732-7745.
"""

# Authors: scikit-bayes developers
# SPDX-License-Identifier: BSD-3-Clause

import warnings
from numbers import Integral, Real
from operator import attrgetter
from typing import NamedTuple, Optional

import numpy as np
from numba import get_num_threads
from sklearn.base import _fit_context
from sklearn.utils import Bunch
from sklearn.utils._param_validation import Interval, StrOptions
from sklearn.utils.validation import (
    check_is_fitted,
    column_or_1d,
)

from ._core import (
    _LEVEL_DIMS,
    _feature_name,
    _fit_weights,
    _fold_padding,
    _n_pieces,
    _pad_last,
    _resolve_feature,
    _row_chunks,
    _table_frame,
    _validate_input,
    _validate_sample_weight,
    _warn_not_converged,
)
from ._kernels import (
    GAUSSIAN,
    JOINTS,
    OWN_JOINT,
    POSTERIORS,
    FactorCells,
    _state_index,
    _threads,
    _weighted_arithmetic_scores,
    _weighted_geometric_scores,
    _weighted_objective,
    cells_objective,
    component_cells,
    component_scores,
    expand_cells,
    store_cells,
    store_mixture,
    weigh_cells,
    weighted_mixture_objective,
)

# _Ensemble, the class of ``ensemble_``, is also imported here so that the
# models pickled while it was defined in this module still load
from ._spnde import _BaseAnDE, _Ensemble  # noqa: F401

# =============================================================================
# 1. Generative model
# =============================================================================


class AnDE(_BaseAnDE):
    """
    Averaged n-Dependence Estimators (AnDE) [Generative].

    This is the generative model described by Webb et al. [1]_: an ensemble of
    SPnDEs whose joint probabilities are pooled with the **arithmetic mean**,

    .. math::
        P(y|x) \\propto \\frac{1}{|M|} \\sum_{m} P_m(y, x).

    With ``mean="geometric"`` the joints are pooled with the geometric mean
    instead, :math:`P(y|x) \\propto \\prod_m P_m(y, x)^{1/|M|}`. This
    logarithmic pool of SPnDEs is not the AnJE of Zaidi et al. [3]_, which
    pools n-joins :math:`P(x_\\alpha | y)` (see :class:`skbn.AnJE`); for
    ``n_dependence=1`` it equals
    :math:`P(y) \\prod_{i<j} P(x_i, x_j | y)^{2/a} \\prod_i P(x_i | y)^{-(a-2)/a}`
    on discrete data.

    This implementation extends the original AnDE by supporting **mixed data types**
    (Gaussian/Categorical) through the Super-Class strategy.

    When a test instance falls in an augmented state :math:`(y, \\mathbf{x}_p)`
    never seen in training, the child conditionals come from ``unseen_state``;
    a SPnDE whose parent instantiation occurred fewer than ``min_parent_count``
    times is left out of the pool for that instance, and the prediction falls
    back to Naive Bayes when no SPnDE qualifies.

    Parameters
    ----------
    n_dependence : int, default=1
        Order ``n`` of the dependence, the number of super-parent attributes of
        each SPnDE. It must satisfy ``0 <= n_dependence <= n_features``.

        - ``n=0``: Naive Bayes.
        - ``n=1``: AODE (Averaged One-Dependence Estimators).
        - ``n=2``: A2DE.

    n_bins : int, default=5
        Number of bins for discretizing continuous attributes when they act as
        super-parents (at least 2). Children remain continuous and are modeled
        by Gaussian distributions.

    strategy : {'uniform', 'quantile', 'kmeans', 'mdlp'}, default='quantile'
        Strategy used for the discretization of super-parents.
        ``'mdlp'`` places the cuts with the supervised entropy
        discretization of Fayyad and Irani (see :class:`MDLPDiscretizer`),
        which chooses the number of bins of each attribute, so ``n_bins`` is
        not used.

    alpha : float, default=1.0
        Non-negative Laplace smoothing of the estimates of the SPnDEs and of
        the augmented-class prior.

    n_jobs : int, default=None
        Number of threads used to count and evaluate the SPnDEs.
        ``None`` means 1 unless in a :obj:`joblib.parallel_backend` context.
        ``-1`` means using all processors.

    categorical_features : array-like of int or bool, default=None
        Indices (or a boolean mask) of the attributes to treat as categorical,
        passed to :class:`MixedNB`, which describes how the undeclared
        attributes are typed.

    bernoulli_features : array-like of int or bool, default=None
        Indices (or a boolean mask) of the attributes to treat as Bernoulli.
        See :class:`MixedNB`.

    gaussian_features : array-like of int or bool, default=None
        Indices (or a boolean mask) of the attributes to treat as Gaussian.
        See :class:`MixedNB`.

    var_prior_weight : float, default=1.0
        Pseudo-observations shrinking each Gaussian child variance towards the
        pooled variance of the feature (see :class:`MixedNB`). It applies to
        the SPnDEs with super-parents and to the class-level back-off model;
        ``0`` gives the variances of :class:`~sklearn.naive_bayes.GaussianNB`.

    min_parent_count : int, default=1
        Minimum training frequency of a parent instantiation for its SPnDE to
        take part in the prediction of an instance. ``0`` behaves as 1.

    unseen_state : {"laplace", "backoff"}, default="laplace"
        Child conditionals used for an augmented state never seen in training.
        ``"laplace"`` is the standard smoothed estimate of an empty cell
        (uniform for discrete children, the pooled Gaussian of the attribute
        for continuous ones); ``"backoff"`` reuses the class-level
        conditionals. An ablation over the benchmark found no practical
        difference between them.

    mean : {"arithmetic", "geometric"}, default="arithmetic"
        Pooling of the components' joint probabilities.

    continuous_children : {"gaussian", "discretized"}, default="gaussian"
        How a continuous attribute is modelled as a child. With
        ``"gaussian"`` it keeps its values and has a Gaussian conditional,
        and only its role as a parent uses the bins of ``n_bins`` and
        ``strategy``. With ``"discretized"`` every continuous attribute is
        replaced by its bin, as a categorical attribute, in both roles: the
        model on discretized data of the original works, without a
        discretizer in a pipeline. Values beyond the training range fall in
        the first or the last bin.

    continuous_parents : {"density", "probability"}, default="density"
        What the bin of a continuous super-parent adds to its components when
        the continuous children are Gaussian. With ``"density"`` it is the
        probability of the bin divided by its width, so that every component
        is a density of all the attributes, and the predictions do not depend
        on their units. The variances are smoothed with a fraction of the
        variance of each attribute. With ``"probability"`` it is the
        probability of the bin, as in HAODE and in the versions before 1.6.
        The components are then densities of different attributes, and the
        arithmetic mean gives them weights that depend on the units of the
        data; the variances are smoothed with a fraction of the largest one.
        It changes nothing without Gaussian children.

    average : {"joint", "posterior"}, default="joint"
        What the arithmetic mean pools: the joint probabilities
        :math:`P_m(y, x)` of the components, as in AnDE, or their posteriors
        :math:`P_m(y | x)`. Both give the same geometric mean. The mean of the
        joints gives more weight to the components that find the instance more
        probable; that of the posteriors gives the same to all.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels.

    class_count_ : ndarray of shape (n_classes,)
        Number of training samples of each class.

    n_features_in_ : int
        Number of features seen during :term:`fit`.

    feature_names_in_ : ndarray of shape (`n_features_in_`,)
        Names of features seen during :term:`fit`. Defined only when `X`
        has feature names that are all strings.

    ensemble_ : sequence of dict
        The fitted SPnDEs, one per set of ``n_dependence`` super-parents
        (a single one for ``n_dependence=0``). Each dict holds the
        ``"parent_indices"`` and ``"child_indices"`` of the component and the
        numbers of its parent instantiations (``"n_parent_combos"``) and of
        the augmented states :math:`Y^*` seen in training (``"n_states"``);
        the estimates of all the components are stored together in flat
        tables.

    cut_points_ : list of ndarray or None
        Cut-points of the continuous attributes that the model bins, and
        None for the other attributes: bin ``b`` of attribute ``i`` holds the
        values from ``cut_points_[i][b - 1]`` (included) to
        ``cut_points_[i][b]``.

    feature_types_ : dict
        Indices of the attributes of each type the model uses, under the keys
        ``"gaussian"``, ``"categorical"`` and ``"bernoulli"`` (those of
        ``backoff_``). An attribute that is constant in training is in none.

    backoff_ : MixedNB
        Naive Bayes on the original class, used for the class-level
        conditionals, to resolve the type of every attribute and as the
        fallback when no SPnDE qualifies.

    See Also
    --------
    WeightedAnDE : AnDE with discriminatively learned weights.
    AnJE : Averaged n-Join Estimators.
    MixedNB : Naive Bayes classifier for mixed data.

    References
    ----------
    .. [1] Webb, G. I., Boughton, J., & Wang, Z. (2005). Not so naive Bayes:
           Aggregating one-dependence estimators. Machine Learning, 58(1), 5-24.
    .. [2] Webb, G. I., Boughton, J., Zheng, F., Ting, K. M., & Salem, H. (2011).
           Learning by extrapolation from marginal to full-multivariate
           probability distributions: Decreasingly naive Bayesian
           classification. Machine Learning, 86(2), 233-272.
    .. [3] Zaidi, N. A., Webb, G. I., Carman, M. J., Petitjean, F., &
           Cerquides, J. (2016). ALR^n: Accelerated higher-order logistic
           regression. Machine Learning, 104(2-3), 151-194.

    Examples
    --------
    >>> import numpy as np
    >>> from skbn import AnDE, MixedNB
    >>> rng = np.random.RandomState(0)
    >>> x0 = rng.randint(0, 2, size=200)
    >>> x1 = rng.randint(0, 2, size=200)
    >>> x2 = rng.randint(0, 3, size=200)  # noise
    >>> y = x0 ^ x1  # exclusive or: no attribute is informative on its own
    >>> X = np.column_stack([x0, x1, x2])
    >>> MixedNB().fit(X, y).score(X, y) < 0.6
    True
    >>> clf = AnDE(n_dependence=1).fit(X, y)
    >>> clf.score(X, y)
    1.0
    """

    _parameter_constraints: dict = {
        **_BaseAnDE._parameter_constraints,
        "mean": [StrOptions({"arithmetic", "geometric"})],
        "continuous_children": [StrOptions({"gaussian", "discretized"})],
        "continuous_parents": [StrOptions({"density", "probability"})],
        "average": [StrOptions({"joint", "posterior"})],
    }

    def __init__(
        self,
        n_dependence=1,
        n_bins=5,
        strategy="quantile",
        alpha=1.0,
        n_jobs=None,
        categorical_features=None,
        bernoulli_features=None,
        gaussian_features=None,
        var_prior_weight=1.0,
        min_parent_count=1,
        unseen_state="laplace",
        mean="arithmetic",
        continuous_children="gaussian",
        continuous_parents="density",
        average="joint",
    ):
        super().__init__(
            n_dependence,
            n_bins,
            strategy,
            alpha,
            n_jobs,
            categorical_features,
            bernoulli_features,
            gaussian_features,
            var_prior_weight,
            min_parent_count,
            unseen_state,
        )
        self.mean = mean
        self.continuous_children = continuous_children
        self.continuous_parents = continuous_parents
        self.average = average

    @_fit_context(prefer_skip_nested_validation=True)
    def fit(self, X, y, sample_weight=None):
        """
        Fit the ensemble of SPnDEs by counting frequencies.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training vectors, where ``n_samples`` is the number of samples and
            ``n_features`` is the number of features. May contain missing
            values (``NaN`` or missing labels).

        y : array-like of shape (n_samples,)
            Target values.

        sample_weight : array-like of shape (n_samples,), default=None
            Non-negative weights applied to individual samples.

        Returns
        -------
        self : object
            Returns the instance itself.
        """
        return super().fit(X, y, sample_weight=sample_weight)

    def predict_log_proba(self, X):
        """
        Return log-probability estimates for the test vector X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples.

        Returns
        -------
        C : ndarray of shape (n_samples, n_classes)
            Log-probability of the samples for each class, in the order of
            ``classes_``. The estimates are normalised over the classes and
            bounded below by the logarithm of the smallest positive float.
        """
        check_is_fitted(self, attributes=["classes_", "ensemble_"])
        X = _validate_input(self, X, reset=False)
        if self.average == "posterior" and self.mean == "arithmetic":
            return self._normalize(self._posterior_scores(X))
        if self._uses_joint_counts():
            if self.mean != "arithmetic":
                raise ValueError("Fit the model again after changing `mean`.")
            return self._normalize(self._joint_pooled_scores(X))
        return self._normalize(self._pooled_scores(X, self.mean == "geometric"))

    def __setstate__(self, state):
        super().__setstate__(state)
        # What a model pickled by a version before 1.6, without them, was
        former = {"average": "joint", "continuous_parents": "probability"}
        for name in former.keys() & set(self._get_param_names()):
            self.__dict__.setdefault(name, former[name])

    def _posterior_scores(self, X):
        """Logarithm of the sum of the posteriors of the components for a
        validated ``X``, with the Naive Bayes fallback."""
        n_classes, n_models = len(self.classes_), len(self.ensemble_)
        out = np.empty((X.shape[0], n_classes))
        for rows in _row_chunks(X.shape[0], n_classes * n_models):
            scores, _, active, nb_jll = self._jll_per_model(X[rows])
            pooled = _weighted_arithmetic_scores(
                np.zeros(active.size, dtype=np.int32),  # One weight, of 1
                0,
                np.zeros(0),
                1,
                np.zeros(1),
                scores,
                active,
                n_classes,
                True,
            )
            fallback = ~active.any(axis=1)
            pooled[fallback] = nb_jll[fallback]
            out[rows] = pooled
        return out

    def _only_pools_joints(self):
        # Those of the posteriors are pooled from the same counts
        return self.mean == "arithmetic"


# =============================================================================
# 2. Discriminative weighting
# =============================================================================


# Values of the training samples up to which their design holds them all, which
# is the fastest: 128 MB
_FULL_DESIGN = 1 << 24

# Bytes that a sample and factor take in the index of the cells that occur, for
# the factors with a full grid of cells larger than that
_INDEX_BYTES = 4


class _Design(NamedTuple):
    """Linear map from the weights to the component scores.

    The score of component ``m`` for sample ``i`` and class ``c`` is
    ``u[i, c, m] = intercept[i, c, m] + sum_t values[i, c, m, t] *
    theta[index[i, m, t] + c * class_step]``. Each term is a log-term of the
    component times its weight (exponent weights), or, without ``values``,
    the weight alone (mixture weights, with the log-joint as intercept).

    The weights of the classes of a term are consecutive (``class_step`` 1)
    or one and the same (0), so ``index`` holds the weight of class 0 only:
    an index per class would repeat it ``n_classes`` times.
    """

    index: np.ndarray  # (n_samples, n_models, n_terms)
    class_step: int
    values: Optional[np.ndarray]  # (n_samples, n_classes, n_models, n_terms)
    intercept: Optional[np.ndarray]  # (n_samples, n_classes, n_models)
    active: np.ndarray  # (n_samples, n_models): takes part in the prediction

    def component(self, m_idx, mask, lo, hi):
        """Component ``m_idx`` alone, on the samples in ``mask``, with its
        weights ``lo:hi`` followed by that of the unseen keys, which the
        missing values of the training data have too."""

        def own(a):  # Its slice of an array with the models on the third axis
            return None if a is None else a[:, :, m_idx][mask][:, :, None]

        return _Design(
            np.minimum(self.index[:, m_idx][mask][:, None], hi) - lo,
            self.class_step,
            own(self.values),
            own(self.intercept),
            np.ones((int(mask.sum()), 1), dtype=bool),
        )

    def kernel_args(self):
        """Arguments of the compiled scores and gradients: the index, the
        class step, the values and the number of terms."""
        values = np.zeros(0) if self.values is None else self.values
        return (
            np.ascontiguousarray(self.index).reshape(-1),
            self.class_step,
            np.ascontiguousarray(values).reshape(-1),
            self.index.shape[2],
        )

    def objective(self, theta, Y, geometric, posterior):
        """Conditional negative log-likelihood of the targets ``Y``, shape
        (n, C), and its gradient. The last entry of ``theta``, the weight of the
        unseen keys, is repeated as :func:`_pad_last` does."""
        intercept = np.zeros((0, 0, 0)) if self.intercept is None else self.intercept
        return _weighted_objective(
            *self.kernel_args(),
            theta,
            intercept,
            self.active,
            Y,
            geometric,
            posterior,
            _n_pieces(len(Y), self.index.size * Y.shape[1], theta.size),
        )


class _CellsDesign(NamedTuple):
    """The factor weights on the training samples: a :class:`_Design` without
    an array of every sample, class, component and factor."""

    cells: FactorCells
    class_step: int
    active: np.ndarray

    def component(self, m_idx, mask, lo, hi):
        """Component ``m_idx`` alone, as :meth:`_Design.component`: a full
        design when it is small."""
        cells = self.cells
        own = slice(m_idx, m_idx + 1)
        first = cells.offset[m_idx, 0] - 1  # With its empty cell
        last = len(cells.weight)
        if m_idx + 1 < len(cells.offset):
            last = cells.offset[m_idx + 1, 0] - 1
        columns = np.flatnonzero(cells.slot[m_idx] >= 0)
        slot = np.full((1, cells.slot.shape[1]), -1, dtype=np.int64)
        slot[0, columns] = np.arange(len(columns))
        roots = slice(cells.first_state[m_idx], cells.first_state[m_idx + 1])
        cells = cells._replace(
            parents=cells.parents[own],
            strides=cells.strides[own],
            child=cells.child[own],
            term=cells.term[own],
            n_discrete=cells.n_discrete[own],
            offset=cells.offset[own] - first,
            card=cells.card[own],
            slot=slot,
            index=cells.index[cells.slot[m_idx, columns]],
            weight=np.maximum(cells.weight[first:last] - lo, 0),
            value=cells.value[first:last],
            first_state=np.array([0, roots.stop - roots.start]),
            state=cells.state[roots],
            gaussian_weight=np.maximum(cells.gaussian_weight[roots] - lo, 0),
            gaussian_scale=cells.gaussian_scale[own],
            intercept=np.ascontiguousarray(cells.intercept[:, own]),
        )
        rows = np.flatnonzero(mask)
        n_classes, n_terms = cells.value.shape[1], cells.child.shape[1]
        active = np.ones((len(rows), 1), dtype=bool)
        if len(rows) * n_classes * n_terms <= _FULL_DESIGN:
            values = np.empty((len(rows), n_classes, 1, n_terms))
            index = np.empty((len(rows), 1, n_terms), dtype=np.int64)
            expand_cells(cells, rows, values, index)
            intercept = None
            if len(cells.intercept):
                shape = (len(rows), n_classes, 1)
                intercept = np.broadcast_to(cells.intercept, shape).copy()
            return _Design(index, self.class_step, values, intercept, active)
        if len(rows) < len(mask):
            arrays = {
                name: np.ascontiguousarray(getattr(cells, name)[:, rows])
                for name in ("codes", "pcodes", "index")
            }
            cells = cells._replace(xg=cells.xg[rows], **arrays)
        return _CellsDesign(cells, self.class_step, active)

    def objective(self, theta, Y, geometric, posterior):
        """As :meth:`_Design.objective`."""
        n_values = self.cells.child.size * Y.size
        return cells_objective(
            self.cells,
            self.class_step,
            theta,
            self.active,
            Y,
            geometric,
            posterior,
            _n_pieces(
                len(Y),
                n_values,
                self.cells.value.size + self.cells.gaussian_weight.size * Y.shape[1],
            ),
            get_num_threads(),
        )


class _MixtureDesign(NamedTuple):
    """The weights of the components in the arithmetic mean on the training
    samples, from the arrays of :func:`weighted_mixture_objective`."""

    table: np.ndarray
    peaks: np.ndarray
    index: np.ndarray
    class_step: int
    y: np.ndarray
    kind: int
    active: np.ndarray

    def objective(self, theta, Y, geometric, posterior):
        """As :meth:`_Design.objective`."""
        return weighted_mixture_objective(
            theta,
            self.table,
            self.peaks,
            self.index,
            self.class_step,
            self.y,
            Y.sum(axis=1),
            self.kind,
            _n_pieces(len(Y), self.table.size, theta.size),
        )


class WeightedAnDE(AnDE):
    """
    Weighted Averaged n-Dependence Estimators (WeightedAnDE) [Hybrid].

    Discriminative weights learned on top of the generative AnDE by maximising
    the conditional log-likelihood with L-BFGS-B, pre-conditioned by the
    generative parameters (the weights start at, and are regularized towards,
    the generative model). ``weight_scope`` sets what each weight multiplies
    and ``mean`` how the components are pooled.

    **Component weights** (``weight_scope="component"``) weight each SPnDE as a
    whole. With the arithmetic mean they are mixture coefficients,

    .. math::
        s(y, x) = \\log \\sum_m w_m(y, x_p)\\, P_m(y, x),

    optimized in log-space (``w = exp(theta)``); since
    :math:`P_m = P(y, x_p) \\prod_i P(x_i | y, x_p)`, level 4 is a
    discriminative re-estimation of each component's root table
    :math:`P(y, x_p)`, and the lower levels tie its entries. Level 3 is the
    per-SPODE, per-class weighting of EODE-CLL [2]_ (without its attribute
    weights). With the geometric mean they scale each component's log-joint,
    :math:`s = \\frac{1}{|M|} \\sum_m w_m \\log P_m(y, x)`, with non-negative
    weights. Component weights do not change how a component combines its
    attributes, so they cannot correct a dependence between children shared
    by every component (e.g. a duplicated attribute).

    **Factor weights** (``weight_scope="factor"``) apply the weighted CCBN of
    Zaidi et al. [1]_ inside each SPnDE: every factor ``f`` of component ``m``
    gets its own exponent, :math:`P_m^w(y, x) = \\prod_f \\theta_f^{w_f}`, and
    the components are pooled as above. The root factor
    :math:`P(y, x_p)` is weighted as one factor whose value is the parent
    instantiation.

    With ``modular=True`` the weights of each SPnDE are fitted on that
    component's own conditional log-likelihood, a convex problem. Factor
    weights at level 4, fitted modularly and pooled with
    ``average="posterior"``, are the AnDE^w of FedAnDE [3]_: one wCCBN per
    SPnDE, whose posteriors are averaged. The joint fit of an arithmetic
    mixture is non-convex; the geometric mean gives a convex joint problem.

    Weight levels (variables indexing each weight, from coarsest to finest):

    ===== ======================================= ===================================
    Level ``weight_scope="component"``            ``weight_scope="factor"`` [1]_
    ===== ======================================= ===================================
    1     Component                               Factor
    2     Component x parent value                Factor x value
    3     Component x class                       Factor x value x class
    4     Component x class x parent value        Factor x value x class x parents
    ===== ======================================= ===================================

    The value of a Gaussian child is not discretized, so its factor weights
    ignore the "value" dimension. Only the combinations that occur in training
    get a weight; the others share one weight that keeps its generative value,
    so the number of weights is bounded by the data, not by the cardinalities
    of the attributes. The fit keeps every distinct factor of the training
    set in memory once, or, when they take less than about 200 MB, those of
    every sample, which is faster.

    Parameters
    ----------
    n_dependence : int, default=1
        Order ``n`` of the dependence, the number of super-parent attributes of
        each SPnDE. It must satisfy ``0 <= n_dependence <= n_features``; ``0``
        gives the Naive Bayes topology.

    n_bins : int, default=5
        Number of bins for discretizing continuous attributes when they act as
        super-parents (at least 2). Children remain continuous and are modeled
        by Gaussian distributions.

    strategy : {'uniform', 'quantile', 'kmeans', 'mdlp'}, default='quantile'
        Strategy used for the discretization of super-parents.
        ``'mdlp'`` places the cuts with the supervised entropy
        discretization of Fayyad and Irani (see :class:`MDLPDiscretizer`),
        which chooses the number of bins of each attribute, so ``n_bins`` is
        not used.

    alpha : float, default=1.0
        Non-negative additive (Laplace/Lidstone) smoothing parameter for the
        probabilities of the generative model.

    n_jobs : int, default=None
        Number of threads used to count and evaluate the SPnDEs and to
        evaluate the objective of the weights, which do not depend on it.
        ``None`` means 1 unless in a :obj:`joblib.parallel_backend` context.
        ``-1`` means using all processors.

    categorical_features : array-like of int or bool, default=None
        Indices (or a boolean mask) of the attributes to treat as categorical,
        passed to :class:`MixedNB`, which describes how the undeclared
        attributes are typed.

    bernoulli_features : array-like of int or bool, default=None
        Indices (or a boolean mask) of the attributes to treat as Bernoulli.
        See :class:`MixedNB`.

    gaussian_features : array-like of int or bool, default=None
        Indices (or a boolean mask) of the attributes to treat as Gaussian.
        See :class:`MixedNB`.

    var_prior_weight : float, default=1.0
        Pseudo-observations shrinking each Gaussian child variance towards the
        pooled variance of the feature (see :class:`MixedNB`). It applies to
        the SPnDEs with super-parents and to the class-level back-off model;
        ``0`` gives the variances of :class:`~sklearn.naive_bayes.GaussianNB`.

    min_parent_count : int, default=1
        Minimum training frequency of a parent instantiation for its SPnDE to
        take part in the prediction of an instance. ``0`` behaves as 1.

    unseen_state : {"laplace", "backoff"}, default="laplace"
        Child conditionals used for an augmented state never seen in training.
        ``"laplace"`` is the standard smoothed estimate of an empty cell
        (uniform for discrete children, the pooled Gaussian of the attribute
        for continuous ones); ``"backoff"`` reuses the class-level
        conditionals.

    mean : {"arithmetic", "geometric"}, default="arithmetic"
        Pooling of the (weighted) components.

    average : {"joint", "posterior"}, default="joint"
        What the arithmetic mean pools: the components' weighted joints
        :math:`P^w_m(y, x)`, as in AnDE, or their posteriors
        :math:`P^w_m(y | x)`. Both give the same geometric mean. With
        ``"posterior"`` a class-independent component weight cancels, so
        arithmetic component weights need a class-specific level (3 or 4).

    weight_scope : {"component", "factor"}, default="component"
        Whether a weight multiplies a whole component or one of its factors.

    weight_level : int, default=1
        Granularity of the weights, from 1 (coarsest) to 4 (finest); see the
        table above.

    l2_reg : float, default=1.0
        Non-negative L2 regularization towards the generative solution
        (``w = 1``), added to the summed conditional log-likelihood.

    max_iter : int, default=1000
        Maximum number of L-BFGS-B iterations (at least 1); with
        ``modular=True`` it applies to the fit of each component. A
        :class:`~sklearn.exceptions.ConvergenceWarning` is raised at the end of
        :meth:`fit` when L-BFGS-B stops at ``max_iter`` before converging;
        increase ``max_iter`` or ``tol`` in that case.

    tol : float or None, default=1e-6
        Stopping tolerance of L-BFGS-B on the relative reduction of the
        objective and on the projected gradient. None uses SciPy's defaults,
        which are stricter on the objective (about 2e-9): they take about
        twice as many iterations for the same predictions.

    modular : bool, default=False
        If True, the weights of each component are fitted independently on
        that component's own conditional log-likelihood, which is convex. With
        arithmetic component weights only the class-specific levels (3 and 4)
        are identifiable; levels 1 and 2 reduce to the generative AnDE, the
        weights stay at 1 and a :class:`UserWarning` is raised.

    continuous_children : {"gaussian", "discretized"}, default="gaussian"
        How a continuous attribute is modelled as a child. With
        ``"gaussian"`` it keeps its values and has a Gaussian conditional,
        and only its role as a parent uses the bins of ``n_bins`` and
        ``strategy``. With ``"discretized"`` every continuous attribute is
        replaced by its bin, as a categorical attribute, in both roles: the
        model on discretized data of the original works, without a
        discretizer in a pipeline. Values beyond the training range fall in
        the first or the last bin.

    continuous_parents : {"density", "probability"}, default="density"
        What the bin of a continuous super-parent adds to its components when
        the continuous children are Gaussian. With ``"density"`` it is the
        probability of the bin divided by its width, so that every component
        is a density of all the attributes, and the predictions do not depend
        on their units. The variances are smoothed with a fraction of the
        variance of each attribute. With ``"probability"`` it is the
        probability of the bin, as in HAODE and in the versions before 1.6.
        The components are then densities of different attributes, and the
        arithmetic mean gives them weights that depend on the units of the
        data; the variances are smoothed with a fraction of the largest one.
        It changes nothing without Gaussian children.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels.

    class_count_ : ndarray of shape (n_classes,)
        Number of training samples of each class.

    n_features_in_ : int
        Number of features seen during :term:`fit`.

    feature_names_in_ : ndarray of shape (`n_features_in_`,)
        Names of features seen during :term:`fit`. Defined only when `X`
        has feature names that are all strings.

    ensemble_ : sequence of dict
        The fitted SPnDEs of the generative phase, one per set of
        ``n_dependence`` super-parents (a single one for ``n_dependence=0``).
        Each dict holds the ``"parent_indices"`` and ``"child_indices"`` of the
        component and the numbers of its parent instantiations
        (``"n_parent_combos"``) and of the augmented states :math:`Y^*` seen in
        training (``"n_states"``); the estimates of all the components are
        stored together in flat tables.

    cut_points_ : list of ndarray or None
        Cut-points of the continuous attributes that the model bins, and
        None for the other attributes: bin ``b`` of attribute ``i`` holds the
        values from ``cut_points_[i][b - 1]`` (included) to
        ``cut_points_[i][b]``.

    feature_types_ : dict
        Indices of the attributes of each type the model uses, under the keys
        ``"gaussian"``, ``"categorical"`` and ``"bernoulli"`` (those of
        ``backoff_``). An attribute that is constant in training is in none.

    backoff_ : MixedNB
        Naive Bayes on the original class, used for the class-level
        conditionals, to resolve the type of every attribute and as the
        fallback when no SPnDE qualifies.

    coef_theta_ : ndarray of shape (n_weights,)
        Optimized parameters: ``log w`` for arithmetic component weights
        (``weight_scope="component"`` and ``mean="arithmetic"``), ``w``
        otherwise.

    learned_weights_ : ndarray of shape (n_weights,)
        Learned weights ``w``.

    n_weights_ : int
        Number of weights, including the shared one for unseen combinations.

    n_iter_ : int
        Total number of L-BFGS-B iterations (summed over the components when
        ``modular=True``).

    See Also
    --------
    AnDE : The generative model.
    GaussianALR : ALR^n on the factors of the SPnDEs.

    References
    ----------
    .. [1] Zaidi, N. A., Webb, G. I., Carman, M. J., Petitjean, F., Buntine, W.,
           Hynes, M., & De Sterck, H. (2017). Efficient parameter learning of
           Bayesian network classifiers. Machine Learning, 106(9-10), 1289-1329.
    .. [2] Zheng, X., Lin, Z., Xu, H., Chen, C., & Ye, T. (2015). Efficient
           learning ensemble SuperParent-one-dependence estimator by maximizing
           conditional log likelihood. Expert Systems with Applications, 42,
           7732-7745.
    .. [3] Torrijos, P., Gámez, J. A., & Puerta, J. M. Federated Averaged
           n-Dependence Estimators. Manuscript, 2026.

    Examples
    --------
    >>> import numpy as np
    >>> from skbn import WeightedAnDE
    >>> rng = np.random.RandomState(0)
    >>> x0 = rng.randint(0, 2, size=200)
    >>> x1 = rng.randint(0, 2, size=200)
    >>> x2 = rng.randint(0, 3, size=200)  # noise
    >>> y = x0 ^ x1  # exclusive or: no attribute is informative on its own
    >>> X = np.column_stack([x0, x1, x2])
    >>> clf = WeightedAnDE().fit(X, y)
    >>> clf.learned_weights_.shape  # a weight per SPnDE and a shared one
    (4,)
    >>> clf.score(X, y)
    1.0
    """

    _parameter_constraints: dict = {
        **AnDE._parameter_constraints,
        "average": [StrOptions({"joint", "posterior"})],
        "weight_scope": [StrOptions({"component", "factor"})],
        "weight_level": [Interval(Integral, 1, 4, closed="both")],
        "l2_reg": [Interval(Real, 0, None, closed="left")],
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "tol": [Interval(Real, 0, None, closed="left"), None],
        "modular": ["boolean"],
        "continuous_children": [StrOptions({"gaussian", "discretized"})],
        "continuous_parents": [StrOptions({"density", "probability"})],
    }

    def __init__(
        self,
        n_dependence=1,
        n_bins=5,
        strategy="quantile",
        alpha=1.0,
        n_jobs=None,
        categorical_features=None,
        bernoulli_features=None,
        gaussian_features=None,
        var_prior_weight=1.0,
        min_parent_count=1,
        unseen_state="laplace",
        mean="arithmetic",
        average="joint",
        weight_scope="component",
        weight_level=1,
        l2_reg=1.0,
        max_iter=1000,
        tol=1e-6,
        modular=False,
        continuous_children="gaussian",
        continuous_parents="density",
    ):
        super().__init__(
            n_dependence,
            n_bins,
            strategy,
            alpha,
            n_jobs,
            categorical_features,
            bernoulli_features,
            gaussian_features,
            var_prior_weight,
            min_parent_count,
            unseen_state,
            mean,
        )
        self.average = average
        self.weight_scope = weight_scope
        self.weight_level = weight_level
        self.l2_reg = l2_reg
        self.max_iter = max_iter
        self.tol = tol
        self.modular = modular
        self.continuous_children = continuous_children
        self.continuous_parents = continuous_parents

    # Projected-gradient tolerance (None: that of ``tol``) and number of
    # corrections of L-BFGS-B
    _gtol = None
    _maxcor = 10

    # --- Parameterization ---------------------------------------------------
    # The parameters of the weighting, read through these private names so
    # that a subclass that fixes them (GaussianALR) overrides them with
    # private class attributes rather than public ones that are no parameters
    _mean = property(attrgetter("mean"))
    _average = property(attrgetter("average"))
    _weight_scope = property(attrgetter("weight_scope"))
    _weight_level = property(attrgetter("weight_level"))
    _modular = property(attrgetter("modular"))

    def _only_pools_joints(self):
        # The weights apply to the components one by one
        return False

    @property
    def _offset(self):
        """Whether weights are mixture coefficients (added in log-space)
        rather than exponents of the log-terms."""
        return self._weight_scope == "component" and self._mean == "arithmetic"

    @property
    def _pools_posteriors(self):
        """Whether the arithmetic mean pools the components' posteriors (the
        geometric mean of posteriors equals that of joints)."""
        return self._average == "posterior" and self._mean == "arithmetic"

    def _to_weights(self, theta):
        return np.exp(theta) if self._offset else theta

    def _children(self):
        """Child attributes of every component, shape (n_models, n_children)."""
        return self.ensemble_.children()

    def _child_value_codes(self, X):
        """Value code of every attribute as a child: the category of a
        categorical attribute, the bit of a Bernoulli one and 0 for Gaussian
        (or ignored) attributes, whose values are not discretized. A missing
        or unseen discrete value gets code ``-1``."""
        types = self.backoff_.feature_types_
        codes = np.zeros(X.shape, dtype=np.int64)
        if types["categorical"]:
            cat, unseen = self.backoff_._categorical_codes(X)
            codes[:, types["categorical"]] = np.where(unseen, -1, cat)
        if types["bernoulli"]:
            X_b = X[:, types["bernoulli"]]
            bits = (X_b > self.backoff_.bernoulli_thresholds_).astype(np.int64)
            if np.issubdtype(X_b.dtype, np.floating):
                bits = np.where(np.isnan(X_b), -1, bits)
            codes[:, types["bernoulli"]] = bits
        return codes

    def _term_cardinalities(self):
        """Number of value and parent codes of every term, each of shape
        (n_models, n_terms)."""
        n_combos = np.array([info["n_parent_combos"] for info in self.ensemble_])
        if self._weight_scope == "component":
            # One term per component, valued by its parent instantiation
            return n_combos[:, None], np.ones((len(n_combos), 1), dtype=np.int64)
        types = self.backoff_.feature_types_
        child_cards = np.ones(self.n_features_in_, dtype=np.int64)
        if types["categorical"]:
            child_cards[types["categorical"]] = self.backoff_._cat_cardinalities
        child_cards[types["bernoulli"]] = 2
        # Term 0 is the root P(y, x_p): its value is the parent instantiation
        # and it has no parents. Terms 1.. are the children P(x_i | y, x_p).
        value_cards = np.column_stack([n_combos, child_cards[self._children()]])
        parent_cards = np.repeat(n_combos[:, None], value_cards.shape[1], axis=1)
        parent_cards[:, 0] = 1
        return value_cards, parent_cards

    def _term_codes(self, X, X_parents_disc, punseen=None):
        """Value and parent codes of every term, and a mask of terms with an
        unseen or missing value/parent (their weight key is ``-1``)."""
        parent_keys = self._parent_keys(X_parents_disc)[:, :, None]
        if punseen is not None and self.n_dependence > 0:
            p_miss = punseen[:, self._tables.parents].any(axis=2)[:, :, None]
        else:
            p_miss = np.zeros(parent_keys.shape, dtype=bool)
        dims = _LEVEL_DIMS[self._weight_scope][self._weight_level]
        if self._weight_scope == "component":
            unseen = p_miss if "value" in dims else np.zeros_like(p_miss)
            return parent_keys, np.zeros_like(parent_keys), unseen
        child_codes = self._child_value_codes(X)[:, self._children()]
        child_miss = child_codes < 0
        child_codes = np.where(child_miss, 0, child_codes)
        value_codes = np.concatenate([parent_keys, child_codes], axis=2)
        parent_codes = np.broadcast_to(parent_keys, value_codes.shape).copy()
        parent_codes[:, :, 0] = 0
        unseen = np.zeros(value_codes.shape, dtype=bool)
        if "value" in dims:
            unseen[:, :, 0] = p_miss[:, :, 0]
            unseen[:, :, 1:] |= child_miss
        if "parents" in dims:
            unseen[:, :, 1:] |= p_miss
        return value_codes, parent_codes, unseen

    def _setup_weights(self, X):
        """Lay out the weights on a validated training ``X``.

        Every term owns a block of keys, contiguous per component, indexed by
        the dimensions of the level, the class innermost. Only the keys that
        occur in training get a weight, so their number is bounded by the
        data rather than by the cardinalities; one extra weight, never
        trained, stands for every key unseen in training and keeps its
        generative value.

        A key that occurs is given a weight for every class, so the keys are
        collected for class 0 alone (``_base_keys``) and the weight of class
        ``c`` follows that of class 0 by ``c`` places.
        """
        dims = _LEVEL_DIMS[self._weight_scope][self._weight_level]
        n_classes = len(self.classes_)
        value_cards, parent_cards = self._term_cardinalities()
        self._class_step = int("class" in dims)
        per_key = n_classes if self._class_step else 1

        # Strides of the dimensions, innermost first: class, value, parents
        size = np.full_like(value_cards, per_key)
        self._value_stride = size * ("value" in dims)
        size = size * (value_cards if "value" in dims else 1)
        self._parent_stride = size * ("parents" in dims)
        size = size * (parent_cards if "parents" in dims else 1)
        self._term_offsets = np.cumsum(size.ravel()).reshape(size.shape) - size

        if self._weight_scope == "factor":
            self._base_keys = self._factor_keys(X, dims)
        else:
            self._base_keys = self._component_keys(X)
        self._n_seen = len(self._base_keys) * per_key
        self.n_weights_ = self._n_seen + 1
        self._component_bounds = np.append(
            np.searchsorted(self._base_keys, self._term_offsets[:, 0]) * per_key,
            self._n_seen,
        )

    def _component_keys(self, X):
        """The keys of the component weights that occur in ``X``."""
        seen = [np.zeros(0, dtype=np.int64)]
        for block in _row_chunks(len(X), 8 * X.shape[1]):
            Xb = X[block]
            X_parents_disc, punseen = self._encoder.transform(Xb)
            for rows in _row_chunks(len(Xb), self._term_offsets.size):
                keys = self._weight_base(Xb[rows], X_parents_disc[rows], punseen[rows])
                seen.append(np.unique(keys[keys >= 0]))
        return np.unique(np.concatenate(seen))

    def _factor_keys(self, X, dims):
        """The keys of the factor weights, of dimensions ``dims``, that occur in
        ``X``. The factors are ordered by key, and so are the cells of each one,
        so the keys are found factor by factor."""
        offsets = self._term_offsets
        if not dims or not len(X):
            return offsets.ravel() if len(X) else np.zeros(0, dtype=np.int64)
        codes, pcodes, punseen = self._training_codes(X)
        parents, strides = self._tables.parents, self._tables.strides
        n_combos = self._tables.n_combos
        child = np.insert(self._children(), 0, -1, axis=1).astype(np.int64)
        card = self._term_cardinalities()[0].astype(np.int64)
        card[:, 0] = 1
        by_parents = "parents" in dims
        if not by_parents:
            values = [np.unique(code[code >= 0]) for code in codes]
        seen = []
        for m, own in enumerate(parents):
            keys = strides[m] @ pcodes[own].astype(np.int64)
            keys[punseen[own].any(axis=0)] = -1
            n_terms = child.shape[1] if by_parents else 1
            with _threads(self.n_jobs):
                found, cells = component_cells(
                    keys, codes, child[m, :n_terms], card[m, :n_terms], int(n_combos[m])
                )
            if by_parents:
                # The class is innermost, then the value and then the parents
                cells *= self._value_stride[m, 0]
                cells += np.repeat(offsets[m], found)
                seen.append(cells)
                continue
            seen.append(offsets[m, 0] + cells * self._value_stride[m, 0])
            seen += [
                offsets[m, t] + values[j] * self._value_stride[m, t]
                for t, j in enumerate(child[m, 1:], start=1)
            ]
        return np.concatenate(seen)

    def _training_codes(self, X):
        """Codes of the values of ``X`` as attributes and as super-parents, and
        whether the latter are missing, with the samples in the columns."""
        codes, pcodes = np.empty((2, X.shape[1], len(X)), dtype=np.int32)
        punseen = np.empty(codes.shape, dtype=bool)
        for rows in _row_chunks(len(X), X.shape[1]):
            codes[:, rows] = self._child_value_codes(X[rows]).T
            parent_codes, missing = self._encoder.transform(X[rows])
            pcodes[:, rows], punseen[:, rows] = parent_codes.T, missing.T
        return codes, pcodes, punseen

    def _weight_base(self, X, X_parents_disc, punseen=None):
        """Key of the class-0 weight of every (sample, component, term);
        ``-1`` for unseen or missing combinations."""
        value_codes, parent_codes, unseen = self._term_codes(X, X_parents_disc, punseen)
        keys = (
            self._term_offsets
            + value_codes * self._value_stride
            + parent_codes * self._parent_stride
        )
        if unseen.any():
            keys = np.where(unseen, -1, keys)
        return keys

    def _weight_index(self, keys):
        """Class-0 weight of each class-0 key; the keys unseen in training
        share the last weight, whatever the class."""
        if not len(self._base_keys):
            return np.full(keys.shape, self._n_seen, dtype=np.int64)
        per_key = len(self.classes_) if self._class_step else 1
        largest = self._base_keys[-1]
        if largest < 2 * keys.size:
            # A table from keys to weights; key -1 and those above the largest
            # one read its last entry
            table = np.full(largest + 2, self._n_seen, dtype=np.int64)
            table[self._base_keys] = np.arange(len(self._base_keys)) * per_key
            return table[np.minimum(keys, largest + 1)]
        last = len(self._base_keys) - 1
        pos = np.minimum(np.searchsorted(self._base_keys, keys), last)
        return np.where(
            (keys >= 0) & (self._base_keys[pos] == keys), pos * per_key, self._n_seen
        )

    def _component_scores(self, inputs, own=None):
        """:func:`component_scores` of the ensemble, or of the components in the
        slice ``own``, with the factors apart when they have the weights."""
        tables = self._tables
        if own is not None:
            tables = tables._replace(
                parents=tables.parents[own],
                strides=tables.strides[own],
                n_combos=tables.n_combos[own],
                group=tables.group[own],
            )
        per_factor = self._weight_scope == "factor"
        with _threads(self.n_jobs):
            return component_scores(
                inputs,
                tables,
                max(self.min_parent_count, 1),
                self.unseen_state == "backoff",
                per_factor,
            )

    def _weight_indices(self, X, X_parents_disc, punseen):
        """Class-0 weight of every (sample, component, term), in int32 unless
        there are too many weights, built in row chunks."""
        n_models = len(self.ensemble_)
        n_terms = self._term_offsets.shape[1]
        wide = self.n_weights_ + len(self.classes_) >= 2**31
        index = np.empty(
            (len(X), n_models, n_terms), dtype=np.int64 if wide else np.int32
        )
        for rows in _row_chunks(len(X), n_models * n_terms):
            index[rows] = self._weight_index(
                self._weight_base(X[rows], X_parents_disc[rows], punseen[rows])
            )
        return index

    def _build_design(self, index, scores, active):
        # Exponent weights multiply the log-terms; mixture weights add to the
        # log-joint, which becomes the intercept
        if self._offset:
            return _Design(index, self._class_step, None, scores[..., 0], active)
        return _Design(index, self._class_step, scores, None, active)

    def _design(self, X):
        """Weighted-score design for a validated ``X``, and the NB fallback.

        The per-term log-likelihoods become the values of the design in
        place, and the weight indices are built in row chunks, so the design
        costs one float64 per (sample, class, component, term) and one int32
        per (sample, component, term).
        """
        inputs = self._evaluation_inputs(X)
        scores, active, nb_jll = self._component_scores(inputs)
        index = self._weight_indices(X, inputs.pcodes, inputs.punseen)
        return self._build_design(index, scores, active), nb_jll

    # --- Training design ----------------------------------------------------
    # The training samples are evaluated once per iteration, so the arrays with
    # which they are must be in memory: they are laid out to be small

    # What multiplies the Gaussian factors (see GaussianALR)
    _gaussian_scale = 1.0

    def _scale_factors(self, factors):
        """Change in place the factors that the weights multiply."""

    def _class_intercept(self):
        """Score that every class and component starts from, or an empty
        array."""
        return np.zeros((0, 0))

    def _training_design(self, X, y_idx):
        """The design of the training samples, of classes ``y_idx``: the
        smallest one with the objective of :meth:`_design`."""
        if self._weight_scope == "factor" and not self._fits_full_design(X):
            return self._cells_design(X)
        if self._offset and len(self.ensemble_) > 1:
            return self._mixture_design(X, y_idx)
        return self._design(X)[0]

    def _fits_full_design(self, X):
        n_values = len(X) * len(self.classes_) * self._term_offsets.size
        return n_values <= _FULL_DESIGN

    def _component_designs(self, X):
        """The samples in which every component takes part, and its design on
        them, one component at a time."""
        bounds = self._component_bounds
        if self._weight_scope == "factor" or self._fits_full_design(X):
            full = self._fits_full_design(X)
            design = self._design(X)[0] if full else self._cells_design(X)
            for m, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
                rows = design.active[:, m]
                if rows.any():
                    yield m, rows, design.component(m, rows, int(lo), int(hi))
            return
        inputs = self._evaluation_inputs(X)
        index = self._weight_indices(X, inputs.pcodes, inputs.punseen)
        # The components share part of the evaluation, so as many as fit in the
        # size of a full design are evaluated together
        n_models = len(self.ensemble_)
        size = max(1, _FULL_DESIGN // (len(X) * len(self.classes_)))
        for first in range(0, n_models, size):
            own = slice(first, min(first + size, n_models))
            scores, active, _ = self._component_scores(inputs, own)
            design = self._build_design(index[:, own], scores, active)
            for m in range(own.start, own.stop):
                rows = active[:, m - first]
                if rows.any():
                    lo, hi = int(bounds[m]), int(bounds[m + 1])
                    yield m, rows, design.component(m - first, rows, lo, hi)

    def _mixture_design(self, X, y_idx):
        n, n_classes, n_models = len(X), len(self.classes_), len(self.ensemble_)
        if self._class_step:
            kind = POSTERIORS if self._pools_posteriors else JOINTS
            n_rows = n_classes + int(self._pools_posteriors)
        else:
            kind, n_rows = OWN_JOINT, 2
        by_value = "value" in _LEVEL_DIMS["component"][self._weight_level]
        table = np.empty((n, n_rows, n_models), dtype=np.float32)
        peaks = np.empty((n, n_rows))
        active = np.empty((n, n_models), dtype=bool)
        index = []
        for rows in _row_chunks(n, n_classes * n_models):
            inputs = self._evaluation_inputs(X[rows])
            scores, active[rows], _ = self._component_scores(inputs)
            with _threads(self.n_jobs):
                store_mixture(
                    scores[..., 0], active[rows], y_idx, rows.start, kind, table, peaks
                )
            if by_value or not index:
                own = rows if by_value else slice(1)
                index.append(
                    self._weight_indices(
                        X[own], inputs.pcodes[: len(X[own])], inputs.punseen
                    )[..., 0]
                )
        index = np.concatenate(index)
        return _MixtureDesign(
            table, peaks, index, self._class_step, y_idx, kind, active
        )

    def _cell_layout(self, X):
        """The fields of :class:`FactorCells` that place the factors of the
        training ``X`` among its cells, still without values."""
        tables, n = self._tables, len(X)
        n_classes = len(self.classes_)
        child = np.insert(self._children(), 0, -1, axis=1).astype(np.int64)
        gaussian = (tables.kind[child] == GAUSSIAN) & (child >= 0)
        term = np.argsort(gaussian, axis=1, kind="stable")
        child = np.take_along_axis(child, term, axis=1)
        gaussian = np.take_along_axis(gaussian, term, axis=1)
        card = np.take_along_axis(self._term_cardinalities()[0], term, axis=1)
        card = card.astype(np.int64)
        card[:, 0] = 1
        codes, pcodes, punseen = self._training_codes(X)

        # A grid of parent instantiations and values, or, when it takes more
        # than an index per sample, only the cells that occur
        size = tables.n_combos[:, None].astype(np.int64) * card
        size[gaussian] = 0  # They have no cells
        n_bytes = 8.0 * (n_classes + 1) * size
        sparse = n_bytes > _INDEX_BYTES * n
        if n_bytes.sum() <= _INDEX_BYTES * n * size.size:
            sparse[:] = False
        slot = np.full(size.shape, -1, dtype=np.int64)
        slot[sparse] = np.arange(sparse.sum())
        index = np.empty((int(sparse.sum()), n), dtype=np.int32)
        states = [np.zeros(0, dtype=np.int64)]
        for m in np.flatnonzero(sparse.any(axis=1)):
            own = tables.parents[m]
            keys = tables.strides[m] @ pcodes[own].astype(np.int64)
            missing = punseen[own].any(axis=0)
            for t in np.flatnonzero(sparse[m]):
                code = codes[child[m, t]] if t else np.zeros(n, dtype=np.int32)
                cell = np.where(missing | (code < 0), -1, keys * card[m, t] + code)
                own_states, index[slot[m, t]] = _state_index(cell, int(size[m, t]))
                size[m, t] = len(own_states)
                states.append(own_states)

        n_cells = int(size.sum()) + len(size)
        value = np.zeros((n_cells, n_classes))
        offset = np.cumsum(size).reshape(size.shape) - size
        offset += np.arange(1, len(size) + 1)[:, None]  # The empty cells
        n_gauss = len(self.backoff_.feature_types_["gaussian"])
        scale = np.zeros((len(size), n_gauss))
        m, t = np.nonzero(gaussian)
        scale[m, tables.gidx[child[m, t]]] = self._gaussian_scale
        n_roots = size[:, 0] if gaussian.any() else np.zeros(len(size), dtype=np.int64)
        first_state = np.concatenate([[0], np.cumsum(n_roots)])
        layout = {
            "codes": codes,
            "pcodes": pcodes,
            "parents": tables.parents,
            "strides": tables.strides,
            "child": child,
            "term": term.astype(np.int64),
            "n_discrete": (~gaussian).sum(axis=1).astype(np.int64),
            "offset": offset,
            "card": card,
            "slot": slot,
            "index": index,
            "weight": np.zeros(n_cells, dtype=np.int64),
            "value": value,
            "first_state": first_state,
            "state": np.zeros((first_state[-1], n_classes), dtype=np.int64),
            "gaussian_weight": np.zeros((first_state[-1], n_gauss), dtype=np.int64),
            "gaussian_scale": scale,
        }
        return layout, size, states

    def _cells_design(self, X):
        """The :class:`_CellsDesign` of the training ``X``."""
        tables, n_classes = self._tables, len(self.classes_)
        gaussian = self.backoff_.feature_types_["gaussian"]
        backoff = self.unseen_state == "backoff"
        if backoff:
            unseen = (tables.b_mean, tables.b_var, tables.b_logn)
        else:
            var = self._pooled_var
            unit = 2.0 * getattr(self, "_log_unit", np.zeros(len(gaussian)))
            unseen = (self._pooled_mean, var, np.log(2.0 * np.pi * var) - unit)

        def per_class(a):
            return np.broadcast_to(a, (n_classes, len(gaussian)))

        layout, size, states = self._cell_layout(X)
        cells = FactorCells(
            **layout,
            gidx=np.asarray(tables.gidx, dtype=np.int64),
            xg=np.ascontiguousarray(X[:, gaussian], dtype=np.float64),
            mean=np.vstack([tables.mean, per_class(unseen[0])]),
            var=np.vstack([tables.var, per_class(unseen[1])]),
            logn=np.vstack([tables.logn, per_class(unseen[2])]),
            intercept=self._class_intercept(),
        )
        bounds = np.searchsorted(self._base_keys, self._term_offsets)
        bounds = np.column_stack(
            [bounds, np.append(bounds[1:, 0], len(self._base_keys))]
        )
        with _threads(self.n_jobs):
            weigh_cells(
                cells,
                size,
                np.concatenate(states),
                np.cumsum([len(s) for s in states]),
                self._base_keys,
                bounds,
                self._term_offsets,
                self._value_stride,
                self._parent_stride,
                n_classes if self._class_step else 1,
            )
        active = np.empty((len(X), len(self.ensemble_)), dtype=bool)
        min_count = max(self.min_parent_count, 1)
        for rows in _row_chunks(len(X), n_classes * cells.child.size):
            inputs = self._evaluation_inputs(X[rows])
            factors, active[rows], _ = self._component_scores(inputs)
            self._scale_factors(factors)
            store_cells(
                rows.start,
                factors,
                active[rows],
                cells,
                inputs,
                tables,
                min_count,
                backoff,
            )
        return _CellsDesign(cells, self._class_step, active)

    # --- Objective ----------------------------------------------------------
    def _sums_components(self, design):
        """Whether the pool is a sum of the component scores: that of the
        geometric mean, and any pool of a single component (as the modular
        weights are fitted), whose posterior is the same."""
        return self._mean == "geometric" or design.active.shape[1] == 1

    def _kernel_args(self, theta, design):
        """The arguments that the compiled scores and objective share."""
        intercept = design.intercept
        if intercept is None:
            intercept = np.zeros((0, 0, 0))
        n_extra = design.class_step * (len(self.classes_) - 1)
        return (
            *design.kernel_args(),
            _pad_last(theta, n_extra),
            intercept,
            design.active,
        )

    def _scores(self, theta, design):
        """Pooled scores of the samples of ``design``, shape (n, C).

        The geometric pool is ``sum_m share[i, m] * u[i, c, m]`` over the
        active components, the arithmetic one ``log sum_m exp(u[i, c, m])``
        (of the components' posteriors with ``average="posterior"``), with
        ``u`` as in :class:`_Design`. Samples without an active component
        score 0 for every class; they do not depend on the weights and are
        predicted by the NB fallback. Compiled kernels compute them sample by
        sample, without arrays of every sample, class and component, with the
        operations of a sparse product, NumPy's sums and SciPy's
        ``logsumexp`` (from SciPy 1.15) in the same order.
        """
        args = (*self._kernel_args(theta, design), len(self.classes_))
        if self._sums_components(design):
            return _weighted_geometric_scores(*args)
        return _weighted_arithmetic_scores(*args, self._pools_posteriors)

    def _nll_and_grad(self, theta, design, Y):
        """Conditional negative log-likelihood and its gradient. Rows of ``Y``
        set to zero leave their samples out of the objective."""
        n_extra = design.class_step * (len(self.classes_) - 1)
        nll, grad = design.objective(
            _pad_last(theta, n_extra),
            Y,
            self._sums_components(design),
            self._pools_posteriors,
        )
        return nll, _fold_padding(grad, theta.size)

    def _optimize(self, theta, design, Y):
        bounds = (
            [(0.0, None)] * theta.size
            if self._weight_scope == "component" and self._mean == "geometric"
            else None
        )
        with _threads(self.n_jobs):
            theta, n_iter, converged = _fit_weights(
                lambda t: self._nll_and_grad(t, design, Y),
                theta,
                self.l2_reg,
                self.max_iter,
                log_space=self._offset,
                bounds=bounds,
                tol=self.tol,
                gtol=self._gtol,
                maxcor=self._maxcor,
            )
        self.n_iter_ += n_iter
        self._n_problems += 1
        self._n_failed += not converged
        return theta

    @_fit_context(prefer_skip_nested_validation=True)
    def fit(self, X, y, sample_weight=None):
        """
        Fit the generative ensemble, then learn the discriminative weights.

        The SPnDEs are fitted by counting frequencies and the weights are
        optimized with L-BFGS-B on the conditional log-likelihood, starting at
        the generative model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training vectors, where ``n_samples`` is the number of samples and
            ``n_features`` is the number of features. May contain missing
            values (``NaN`` or missing labels).

        y : array-like of shape (n_samples,)
            Target values.

        sample_weight : array-like of shape (n_samples,), default=None
            Non-negative weights applied to individual samples.

        Returns
        -------
        self : object
            Returns the instance itself.
        """
        # 1. Generative phase (pre-conditioning)
        super().fit(X, y, sample_weight=sample_weight)

        # 2. Weight layout and design on the training set
        X = _validate_input(self, X, reset=False)
        sw = _validate_sample_weight(sample_weight, X)
        y_idx = np.searchsorted(self.classes_, column_or_1d(y))
        if sw is not None and np.any(sw == 0):
            pos = sw > 0
            X, y_idx, sw = X[pos], y_idx[pos], sw[pos]
        self._setup_weights(X)
        Y = np.eye(len(self.classes_))[y_idx]
        if sw is not None:
            Y *= sw[:, None]

        theta = np.zeros(self.n_weights_) if self._offset else np.ones(self.n_weights_)
        self.n_iter_ = 0
        self._n_problems = self._n_failed = 0

        # 3. Discriminative phase. Samples with no active component are
        # predicted by the NB fallback, do not depend on the weights and are
        # left out.
        cancels = self._offset and not self._class_step
        if cancels and self._modular:
            warnings.warn(
                (
                    "Modular WeightedAnDE with arithmetic component weights at"
                    f" weight_level {self._weight_level} is equivalent to the"
                    " generative AnDE: a class-independent weight cancels in the"
                    " per-component softmax, so it is not identifiable from that"
                    " component's conditional likelihood. Weights are fixed to 1."
                ),
                UserWarning,
            )
        elif cancels and self._pools_posteriors:
            pass  # The weights cancel in the posterior of every component too
        elif not self._modular:
            design = self._training_design(X, y_idx)
            Y *= design.active.any(axis=1)[:, None]
            theta = self._optimize(theta, design, Y)
        else:
            for m_idx, rows, design in self._component_designs(X):
                lo, hi = self._component_bounds[m_idx : m_idx + 2]
                theta[lo:hi] = self._optimize(
                    np.append(theta[lo:hi], theta[-1]), design, Y[rows]
                )[:-1]

        _warn_not_converged(self._n_failed, self._n_problems, self.max_iter)
        self.coef_theta_ = theta
        self.learned_weights_ = self._to_weights(theta)
        return self

    def predict_log_proba(self, X):
        """
        Return log-probability estimates for the test vector X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples.

        Returns
        -------
        C : ndarray of shape (n_samples, n_classes)
            Log-probability of the samples for each class, in the order of
            ``classes_``, from the weighted components. The estimates are
            normalised over the classes and bounded below by the logarithm of
            the smallest positive float.
        """
        check_is_fitted(self, attributes=["classes_", "ensemble_", "coef_theta_"])
        X = _validate_input(self, X, reset=False)
        n_classes, n_models = len(self.classes_), len(self.ensemble_)
        n_terms = 1
        if self._weight_scope == "factor":
            n_terms += self.n_features_in_ - self.n_dependence
        out = np.empty((X.shape[0], n_classes))
        for rows in _row_chunks(X.shape[0], n_classes * n_models * n_terms):
            design, nb_jll = self._design(X[rows])
            scores = self._scores(self.coef_theta_, design)
            fallback = ~design.active.any(axis=1)
            scores[fallback] = nb_jll[fallback]
            out[rows] = self._normalize(scores)
        return out

    @property
    def component_weights_(self):
        """Weights of every SPnDE component, a list with one array per
        component of shape (n_keys, n_classes) when class-specific and
        (n_keys, 1) otherwise."""
        check_is_fitted(self, attributes=["learned_weights_"])
        n_cols = len(self.classes_) if self._class_step else 1
        bounds = self._component_bounds
        return [
            self.learned_weights_[lo:hi].reshape(-1, n_cols)
            for lo, hi in zip(bounds[:-1], bounds[1:])
        ]

    def _resolve_component(self, component):
        """Index of an SPnDE component from its integer index, a feature name
        (when ``n_dependence == 1``) or a tuple of parent indices/names."""
        n_models = len(self.ensemble_)
        if isinstance(component, Integral):
            if 0 <= component < n_models:
                return int(component)
            raise ValueError(
                f"component must be in [0, {n_models - 1}], got {component!r}."
            )
        if isinstance(component, str):
            if self.n_dependence != 1:
                raise ValueError(
                    "Passing a feature name as component requires n_dependence=1;"
                    " pass an integer component index or a tuple of parent features."
                )
            target = (_resolve_feature(self, component),)
        elif isinstance(component, (tuple, list)):
            target = tuple(sorted(_resolve_feature(self, p) for p in component))
        else:
            raise ValueError(
                "component must be an integer index, a feature name (for"
                " n_dependence=1) or a tuple of parent features."
            )
        for m, info in enumerate(self.ensemble_):
            if info["parent_indices"] == target:
                return m
        raise ValueError(f"No component has super-parents {target}.")

    def _decode_parent_keys(self, m, parent_keys):
        """Values of the super-parents of component ``m`` for ``parent_keys``."""
        info = self.ensemble_[m]
        parents = list(info["parent_indices"])
        values = np.empty((len(parent_keys), len(parents)), dtype=object)
        strides = info["parent_strides"]
        cards = info["parent_cards"]
        for q, p in enumerate(parents):
            codes = parent_keys // strides[q] % cards[q]
            values[:, q] = self._parent_values(p)[codes]
        return parents, values

    def _term_key_slice(self, m, t):
        """Base keys and reshaped weights of component ``m``, term ``t``."""
        flat = self._term_offsets.ravel()
        pos = m * self._term_offsets.shape[1] + t
        start_key = flat[pos]
        end_key = flat[pos + 1] if pos + 1 < len(flat) else None
        lo = int(np.searchsorted(self._base_keys, start_key))
        hi = (
            len(self._base_keys)
            if end_key is None
            else int(np.searchsorted(self._base_keys, end_key))
        )
        per_key = len(self.classes_) if self._class_step else 1
        keys = self._base_keys[lo:hi] - start_key
        weights = self.learned_weights_[lo * per_key : hi * per_key].reshape(
            -1, per_key
        )
        return keys, weights

    def weight_table(self, component=None, feature=None, as_frame=False):
        """Return the learned weights with the combinations they belong to.

        With ``weight_scope="component"``, returns the weights of one
        component or of every component (when ``component=None``). With
        ``weight_scope="factor"``, returns the weights of the root factor
        (``feature=None``) or of a child attribute inside ``component``
        (which defaults to 0 when ``n_dependence=0``).

        Parameters
        ----------
        component : int, str, tuple or None, default=None
            Component index, parent feature name (for ``n_dependence=1``), or
            tuple of parent features. With ``weight_scope="component"``,
            ``None`` returns all components together.

        feature : int, str or None, default=None
            Child attribute (for ``weight_scope="factor"``), by index or by
            name in ``feature_names_in_``. ``None`` selects the root factor
            :math:`P(y, \\mathbf{x}_P)`.

        as_frame : bool, default=False
            If True, return a pandas DataFrame.

        Returns
        -------
        table : :class:`~sklearn.utils.Bunch` or DataFrame
            Dictionary-like object holding the decoded weights and labels.
        """
        check_is_fitted(self, attributes=["learned_weights_"])
        dims = _LEVEL_DIMS[self._weight_scope][self._weight_level]
        classes = self.classes_ if self._class_step else None
        columns = ["weight"] if classes is None else classes

        if self._weight_scope == "component":
            if feature is not None:
                raise ValueError("feature is only used when weight_scope='factor'.")
            if component is None:
                comp_ids, parent_labels, pval_rows, weight_blocks = [], [], [], []
                for m in range(len(self.ensemble_)):
                    keys, w = self._term_key_slice(m, 0)
                    parents = list(self.ensemble_[m]["parent_indices"])
                    label = (
                        ", ".join(_feature_name(self, p) for p in parents)
                        if parents
                        else "all"
                    )
                    comp_ids.extend([m] * len(keys))
                    parent_labels.extend([label] * len(keys))
                    weight_blocks.append(w)
                    if "value" in dims and parents:
                        vstride = self._value_stride[m, 0]
                        vcodes = keys // vstride if vstride else np.zeros_like(keys)
                        _, pv = self._decode_parent_keys(m, vcodes)
                        pval_rows.append(pv[:, 0] if len(parents) == 1 else pv)
                weights = (
                    np.vstack(weight_blocks)
                    if weight_blocks
                    else np.empty((0, len(columns)))
                )
                pvals = np.concatenate(pval_rows) if pval_rows else None
                table = Bunch(
                    component=np.asarray(comp_ids, dtype=np.int64),
                    parents=parent_labels,
                    parent_values=pvals,
                    weights=weights,
                    classes=classes,
                )
                if not as_frame:
                    return table
                idx_vals = [table.parents]
                idx_names = ["parents"]
                if pvals is not None:
                    if pvals.ndim == 2:
                        # A tuple per row, in an array of one dimension
                        rows = np.empty(len(pvals), dtype=object)
                        rows[:] = [tuple(row) for row in pvals]
                        pvals = rows
                    idx_vals.append(pvals)
                    idx_names.append("parent_value")
                return _table_frame(weights, idx_vals, idx_names, columns)

            m = self._resolve_component(component)
            keys, weights = self._term_key_slice(m, 0)
            parents = list(self.ensemble_[m]["parent_indices"])
            if "value" in dims and parents:
                vstride = self._value_stride[m, 0]
                vcodes = keys // vstride if vstride else np.zeros_like(keys)
                _, pvals = self._decode_parent_keys(m, vcodes)
            else:
                pvals = np.empty((len(keys), 0), dtype=object)
            table = Bunch(
                component=m,
                parents=parents,
                parent_values=pvals,
                weights=weights,
                classes=classes,
            )
            if not as_frame:
                return table
            idx_vals = list(pvals.T) if pvals.shape[1] else []
            idx_names = [_feature_name(self, p) for p in parents] if idx_vals else []
            return _table_frame(weights, idx_vals, idx_names, columns)

        # weight_scope == "factor"
        if component is None:
            if self.n_dependence == 0:
                m = 0
            else:
                raise ValueError(
                    "component must be specified when weight_scope='factor' and"
                    " n_dependence > 0."
                )
        else:
            m = self._resolve_component(component)
        info = self.ensemble_[m]
        parents = list(info["parent_indices"])
        children = info["child_indices"]
        if feature is None:
            t = 0
            feat_idx = None
        else:
            feat_idx = _resolve_feature(self, feature)
            if feat_idx not in children:
                raise ValueError(
                    f"Feature {feat_idx} is a super-parent of component {m}, not a"
                    " child."
                )
            t = 1 + children.index(feat_idx)

        keys, weights = self._term_key_slice(m, t)
        pstride = self._parent_stride[m, t]
        vstride = self._value_stride[m, t]
        if pstride:
            pcodes, rem = np.divmod(keys, pstride)
        else:
            pcodes, rem = np.zeros_like(keys), keys
        vcodes = rem // vstride if vstride else np.zeros_like(keys)

        feature_values = None
        if t == 0:
            if "value" in dims and parents:
                _, parent_values = self._decode_parent_keys(m, vcodes)
                used_parents = parents
            else:
                parent_values = np.empty((len(keys), 0), dtype=object)
                used_parents = []
        else:
            child_vals = self._child_values(feat_idx)
            if "value" in dims and child_vals is not None:
                feature_values = child_vals[vcodes]
            if "parents" in dims and parents:
                _, parent_values = self._decode_parent_keys(m, pcodes)
                used_parents = parents
            else:
                parent_values = np.empty((len(keys), 0), dtype=object)
                used_parents = []

        table = Bunch(
            component=m,
            parents=used_parents,
            feature=feat_idx,
            weights=weights,
            feature_values=feature_values,
            parent_values=parent_values,
            classes=classes,
        )
        if not as_frame:
            return table
        idx_vals = ([] if feature_values is None else [feature_values]) + list(
            parent_values.T
        )
        idx_names = [] if feature_values is None else [_feature_name(self, feat_idx)]
        idx_names += [_feature_name(self, p) for p in used_parents]
        return _table_frame(weights, idx_vals, idx_names, columns)
