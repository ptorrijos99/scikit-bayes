"""
K-Dependence Bayesian classifier (KDB).

This module implements the KDB classifier of Sahami [1], which relaxes the
independence assumption of Naive Bayes by letting every attribute depend on
the class and on at most ``k`` other attributes. The attributes are added to
the network in decreasing order of their mutual information with the class,
and each one takes as parents the (at most ``k``) previously added attributes
with which it has the highest conditional mutual information given the class.

Mixed data types (continuous, categorical, binary) are supported with the
same strategy as the AnDE family and TAN: continuous attributes are
discretized only to learn the structure and when they act as parents, while
as children they remain continuous and are modelled by Gaussian distributions.

References
----------
.. [1] Sahami, M. (1996). Learning limited dependence Bayesian classifiers.
       In Proceedings of the Second International Conference on Knowledge
       Discovery and Data Mining (KDD-96), 335-338.
"""

# Authors: scikit-bayes developers
# SPDX-License-Identifier: BSD-3-Clause

import numbers
from numbers import Integral, Real

import numpy as np
from sklearn.base import _fit_context
from sklearn.utils._param_validation import Interval, StrOptions

from ._augmented import (
    _TIE_RTOL,
    _BaseAugmentedNB,
    _conditional_mutual_info,
    _snap_ties,
    _WeightedAugmentedNB,
)


def _mutual_info_with_class(codes, y_idx, cards, n_classes, sample_weight=None):
    """Empirical mutual information I(A_i; C) (in nats), supporting sample
    weights and missing values (negative codes).

    Parameters
    ----------
    codes : ndarray of shape (n_samples, n_features)
        Integer codes of the (discretized) attributes, in ``[0, cards[j])``
        (``-1`` for missing values).
    y_idx : ndarray of shape (n_samples,)
        Class indices in ``[0, n_classes)``.
    cards : ndarray of shape (n_features,)
        Number of values of each attribute.
    n_classes : int
        Number of classes.
    sample_weight : ndarray of shape (n_samples,) or None, default=None
        Per-sample weights.

    Returns
    -------
    mi : ndarray of shape (n_features,)
    """
    n_samples, n_features = codes.shape
    mi = np.zeros(n_features)
    for i in range(n_features):
        col = codes[:, i]
        valid = col >= 0
        if not valid.any():
            continue
        if np.all(valid):
            y_v, col_v, w_v = y_idx, col, sample_weight
        else:
            y_v, col_v = y_idx[valid], col[valid]
            w_v = None if sample_weight is None else sample_weight[valid]
        total_w = float(len(y_v)) if w_v is None else float(w_v.sum())
        if total_w <= 0.0:
            continue
        ci = int(cards[i])
        key = y_v.astype(np.int64) * ci + col_v
        n_ca = (
            np.bincount(key, weights=w_v, minlength=n_classes * ci)
            .reshape(n_classes, ci)
            .astype(np.float64)
        )
        n_c = n_ca.sum(axis=1, keepdims=True)
        n_a = n_ca.sum(axis=0, keepdims=True)
        # sum_{c,a} P(a,c) log[ P(a,c) / (P(a) P(c)) ]
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = n_ca * np.log(n_ca * total_w / (n_c * n_a))
        mi[i] = max(np.sum(terms[n_ca > 0]) / total_w, 0.0)
    return mi


def _kdb_structure(mi, cmi, k):
    """Structure of the KDB network (Sahami, 1996).

    Attributes are placed in decreasing order of ``mi``; each one takes as
    parents the ``min(k, n_placed)`` already placed attributes with the
    highest ``cmi``. Ties are broken deterministically: the attribute with the
    lowest index is placed first, and among candidate parents the one placed
    first is preferred. Values within ``_TIE_RTOL`` of the largest one count
    as tied.

    Parameters
    ----------
    mi : ndarray of shape (n_features,)
        Mutual information of every attribute with the class.
    cmi : ndarray of shape (n_features, n_features)
        Conditional mutual information between attributes given the class.
    k : int
        Maximum number of attribute parents.

    Returns
    -------
    order : ndarray of shape (n_features,)
        Attributes in the order in which they are placed.
    parents : list of ndarray
        Attribute parents of every attribute, by decreasing ``cmi``.
    """
    mi_tol = _TIE_RTOL * np.max(np.abs(mi), initial=0.0)
    cmi_tol = _TIE_RTOL * np.max(np.abs(cmi), initial=0.0)
    order = np.argsort(-_snap_ties(mi, mi_tol), kind="stable").astype(np.int64)
    parents = [None] * len(order)
    for t, i in enumerate(order):
        placed = order[:t]
        weights = _snap_ties(cmi[i, placed], cmi_tol)
        parents[i] = placed[np.argsort(-weights, kind="stable")[: min(k, t)]]
    return order, parents


class KDB(_BaseAugmentedNB):
    """
    K-Dependence Bayesian (KDB) classifier.

    KDB [1]_ extends Naive Bayes with dependencies between the attributes:
    each attribute has the class and at most ``k`` other attributes as
    parents.

    .. math::
        P(y, \\mathbf{x}) = P(y) \\prod_{i} P(x_i \\mid y, \\mathbf{x}_{\\Pi(i)}),
        \\qquad |\\Pi(i)| \\leq k

    where :math:`\\Pi(i)` is the set of attribute parents of attribute
    :math:`i`. With ``k=0`` the model is Naive Bayes.

    **Structure.** The attributes are sorted by decreasing empirical mutual
    information with the class :math:`I(A_i; C)` and added to the network in
    that order. Each attribute takes as parents the :math:`\\min(k, t)`
    attributes, among the :math:`t` already added, with the highest empirical
    conditional mutual information :math:`I(A_i; A_j \\mid C)`. Continuous
    attributes are discretized (``n_bins``, ``strategy``) to compute these
    quantities.

    **Parameters.** Every conditional
    :math:`P(x_i \\mid y, \\mathbf{x}_{\\Pi(i)})` with at least one attribute
    parent is estimated as Naive Bayes on the augmented class
    :math:`Y^* = (y, \\mathbf{x}_{\\Pi(i)})`, the strategy used by the AnDE
    family and :class:`TAN`: discrete children use Laplace smoothing with
    ``alpha``, continuous children are Gaussian (shrunk towards the pooled
    variance with ``var_prior_weight``), and continuous parents are
    discretized. When a test instance falls in a state
    :math:`(y, \\mathbf{x}_{\\Pi(i)})` never observed in training, the child
    conditional is the uninformed estimate that Laplace smoothing gives an
    empty cell: uniform for discrete children, the pooled Gaussian of the
    attribute for continuous ones. The class prior and the conditionals of the
    attributes without attribute parents are those of a :class:`MixedNB`
    fitted on the original class.

    Parameters
    ----------
    k : int, default=1
        Maximum number of attribute parents of every attribute, in addition
        to the class. An attribute placed when fewer than ``k`` attributes are
        in the network takes all of them as parents. ``k=0`` gives Naive
        Bayes. :meth:`fit` raises a :class:`ValueError` when the joint states
        of the class and the parents of an attribute exceed a 64-bit index,
        which calls for a smaller ``k`` or fewer bins.

    n_bins : int, default=5
        Number of bins used to discretize continuous attributes for the
        structure learning and when they act as parents. Continuous children
        remain continuous.

    strategy : {'uniform', 'quantile', 'kmeans', 'mdlp'}, default='quantile'
        Strategy used for the discretization of continuous attributes.
        ``'mdlp'`` places the cuts with the supervised entropy
        discretization of Fayyad and Irani (see :class:`MDLPDiscretizer`),
        which chooses the number of bins of each attribute, so ``n_bins`` is
        not used.

    alpha : float, default=1.0
        Non-negative additive (Laplace/Lidstone) smoothing parameter for the
        discrete conditional probability tables.

    categorical_features : array-like of int or bool, default=None
        Indices (or a boolean mask) of the features to treat as categorical,
        passed to :class:`MixedNB`, which describes how the undeclared
        features are typed.

    bernoulli_features : array-like of int or bool, default=None
        Indices (or a boolean mask) of the features to treat as Bernoulli.
        See :class:`MixedNB`.

    gaussian_features : array-like of int or bool, default=None
        Indices (or a boolean mask) of the features to treat as Gaussian.
        See :class:`MixedNB`.

    var_prior_weight : float, default=1.0
        Non-negative number of pseudo-observations shrinking each Gaussian
        variance towards the pooled variance of the feature (see
        :class:`MixedNB`).

    n_jobs : int, default=None
        Number of threads used to compute the conditional mutual information
        and to count and evaluate the conditionals. ``None`` means 1 and
        ``-1`` all the processors.

    continuous_children : {"gaussian", "discretized"}, default="gaussian"
        How a continuous attribute is modelled as a child. With
        ``"gaussian"`` it keeps its values and has a Gaussian conditional,
        and only its role as a parent uses the bins of ``n_bins`` and
        ``strategy``. With ``"discretized"`` every continuous attribute is
        replaced by its bin, as a categorical attribute, in both roles: the
        model on discretized data of the original works, without a
        discretizer in a pipeline. Values beyond the training range fall in
        the first or the last bin.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels known to the classifier.

    n_features_in_ : int
        Number of features seen during :term:`fit`.

    feature_names_in_ : ndarray of shape (`n_features_in_`,)
        Names of features seen during :term:`fit`. Defined only when `X`
        has feature names that are all strings.

    mutual_info_ : ndarray of shape (n_features,)
        Empirical mutual information :math:`I(A_i; C)` (in nats) between every
        (discretized) attribute and the class.

    conditional_mutual_info_ : ndarray of shape (n_features, n_features)
        Empirical conditional mutual information :math:`I(A_i; A_j \\mid C)`
        (in nats) between every pair of (discretized) attributes.

    feature_order_ : ndarray of shape (n_features,)
        Attributes in the order in which they were added to the network
        (decreasing ``mutual_info_``).

    parents_ : list of ndarray
        ``parents_[i]`` holds the attribute parents of attribute ``i``, by
        decreasing ``conditional_mutual_info_``; it is empty for the
        attributes that depend only on the class.

    edges_ : list of tuple of int
        Arcs between attributes, as ``(parent, child)`` pairs of feature
        indices: ``parents_`` in the form :class:`TAN` and :class:`KDB`
        share. :meth:`to_dot` gives the whole network, class included.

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
        Naive Bayes on the original class. Provides the class prior, the
        conditionals of the attributes without attribute parents and the
        detected feature types (``feature_types_``).

    See Also
    --------
    MixedNB : Naive Bayes classifier for mixed data.
    TAN : Tree Augmented Naive Bayes.
    AnDE : Averaged n-Dependence Estimators.

    References
    ----------
    .. [1] Sahami, M. (1996). Learning limited dependence Bayesian
           classifiers. In Proceedings of the Second International Conference
           on Knowledge Discovery and Data Mining (KDD-96), 335-338.

    Examples
    --------
    >>> import numpy as np
    >>> from skbn import KDB
    >>> rng = np.random.RandomState(0)
    >>> x0 = rng.randint(0, 2, size=200)
    >>> x1 = rng.randint(0, 2, size=200)
    >>> x2 = rng.randint(0, 2, size=200)
    >>> y = x0 ^ x1 ^ x2  # parity: no pair of attributes is informative
    >>> X = np.column_stack([x0, x1, x2])
    >>> clf = KDB(k=2).fit(X, y)
    >>> [p.tolist() for p in clf.parents_]
    [[], [0], [0, 1]]
    >>> clf.score(X, y)
    1.0
    >>> KDB(k=1).fit(X, y).score(X, y) < 0.7
    True
    """

    _parameter_constraints: dict = {
        "k": [Interval(Integral, 0, None, closed="left")],
        "n_bins": [Interval(Integral, 2, None, closed="left")],
        "strategy": [StrOptions({"uniform", "quantile", "kmeans", "mdlp"})],
        "alpha": [Interval(Real, 0, None, closed="left")],
        "categorical_features": ["array-like", None],
        "bernoulli_features": ["array-like", None],
        "gaussian_features": ["array-like", None],
        "var_prior_weight": [Interval(Real, 0, None, closed="left")],
        "n_jobs": [Integral, None],
        "continuous_children": [StrOptions({"gaussian", "discretized"})],
    }

    def __init__(
        self,
        k=1,
        n_bins=5,
        strategy="quantile",
        alpha=1.0,
        categorical_features=None,
        bernoulli_features=None,
        gaussian_features=None,
        var_prior_weight=1.0,
        n_jobs=None,
        continuous_children="gaussian",
    ):
        self.k = k
        self.n_bins = n_bins
        self.strategy = strategy
        self.alpha = alpha
        self.categorical_features = categorical_features
        self.bernoulli_features = bernoulli_features
        self.gaussian_features = gaussian_features
        self.var_prior_weight = var_prior_weight
        self.n_jobs = n_jobs
        self.continuous_children = continuous_children

    @_fit_context(prefer_skip_nested_validation=True)
    def fit(self, X, y, sample_weight=None):
        """
        Fit the KDB classifier according to X, y.

        Learns the network structure from the mutual information between
        attributes and class and the conditional mutual information between
        attributes, and estimates the conditional probability tables by
        counting frequencies.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training vectors. May contain missing values (``NaN`` or missing
            labels).

        y : array-like of shape (n_samples,)
            Target values.

        sample_weight : array-like of shape (n_samples,), default=None
            Non-negative weights applied to individual samples.

        Returns
        -------
        self : object
            Returns the instance itself.
        """
        self._fit(X, y, sample_weight=sample_weight)
        return self

    def _check_structure_params(self):
        if (
            not isinstance(self.k, numbers.Integral)
            or isinstance(self.k, bool)
            or self.k < 0
        ):
            raise ValueError(f"k must be a non-negative integer, got {self.k!r}")

    def _learn_structure(self, codes, y_idx, cards, n_classes, sample_weight=None):
        """Order by I(A_i; C), parents by I(A_i; A_j | C)."""
        self.mutual_info_ = _mutual_info_with_class(
            codes, y_idx, cards, n_classes, sample_weight=sample_weight
        )
        self.conditional_mutual_info_ = _conditional_mutual_info(
            codes, y_idx, cards, n_classes, sample_weight=sample_weight
        )
        self.feature_order_, self.parents_ = _kdb_structure(
            self.mutual_info_, self.conditional_mutual_info_, self.k
        )
        return self.parents_


class WeightedKDB(_WeightedAugmentedNB, KDB):
    """
    Discriminatively weighted K-Dependence Bayesian classifier.

    The weighted conditionally Bayesian network (wCCBN) of Zaidi et al. [1]_
    on the structure and the conditionals of :class:`KDB` [2]_: every
    parameter of the network gets an exponent weight,

    .. math::
        P^w(y \\mid \\mathbf{x}) \\propto P(y)^{w_y}
        \\prod_{i} P(x_i \\mid y, \\mathbf{x}_{\\Pi(i)})^{
        w_{i, x_i, y, \\mathbf{x}_{\\Pi(i)}}},

    and the weights maximise the conditional log-likelihood of the training
    set, penalized by ``l2_reg * ||w - 1||^2``, with L-BFGS-B and analytic
    gradients. The structure and the probabilities are those of :class:`KDB`
    and stay fixed: the weights start at, and are regularized towards, the
    generative model (``w = 1``). The objective is convex in the weights.
    With ``k=0`` the network is Naive Bayes and the model is the weighted
    Naive Bayes of [1]_.

    The weights correct what the generative fit gets wrong when the data
    break the independence assumptions of the network, for instance
    attributes that are correlated or duplicated beyond what ``k`` parents
    explain: they scale down the conditionals that count the same evidence
    twice.

    Weight levels (variables indexing each weight, from coarsest to finest),
    the nested parameterizations of [1]_:

    ===== ===================================
    Level Variables
    ===== ===================================
    1     Factor
    2     Factor x value
    3     Factor x value x class
    4     Factor x value x class x parents
    ===== ===================================

    A factor is the class prior :math:`P(y)` or the conditional of an
    attribute; the class prior has a single value and no parents, so it gets
    one weight per class at levels 3 and 4. Level 4 (the default), one weight
    per parameter of the network, is the wCCBN of [1]_: a reparameterization
    of the discriminative learning of the parameters of that network, which
    [1]_ found faster to optimize. The value of a Gaussian child is not discretized, so its
    weights ignore the "value" dimension. Only the combinations that occur in
    training get a weight; the others share one weight that keeps its
    generative value, so the number of weights is bounded by the data. This is
    :class:`WeightedAnDE` with ``weight_scope="factor"`` and
    ``mean="geometric"`` applied to the single network of KDB. A test instance
    in a parent state never seen in training gets the uninformed conditional
    of :class:`KDB`. The fit keeps the per-factor log-likelihoods of the
    training set in memory, about ``12 * n_samples * n_classes * (n_features +
    1)`` bytes, and each evaluation of the objective costs as much.

    Parameters
    ----------
    k : int, default=1
        Maximum number of attribute parents of every attribute, in addition
        to the class. ``k=0`` gives Naive Bayes. :meth:`fit` raises a
        :class:`ValueError` when the joint states of the class and the parents
        of an attribute (with the values of the attribute, at
        ``weight_level=4``) exceed a 64-bit index, which calls for a smaller
        ``k`` or fewer bins.

    n_bins : int, default=5
        Number of bins used to discretize continuous attributes for the
        structure learning and when they act as parents. Continuous children
        remain continuous.

    strategy : {'uniform', 'quantile', 'kmeans', 'mdlp'}, default='quantile'
        Strategy used for the discretization of continuous attributes.
        ``'mdlp'`` places the cuts with the supervised entropy
        discretization of Fayyad and Irani (see :class:`MDLPDiscretizer`),
        which chooses the number of bins of each attribute, so ``n_bins`` is
        not used.

    alpha : float, default=1.0
        Non-negative additive (Laplace/Lidstone) smoothing parameter for the
        discrete conditional probability tables.

    categorical_features : array-like of int or bool, default=None
        Indices (or a boolean mask) of the features to treat as categorical,
        passed to :class:`MixedNB`, which describes how the undeclared
        features are typed.

    bernoulli_features : array-like of int or bool, default=None
        Indices (or a boolean mask) of the features to treat as Bernoulli.
        See :class:`MixedNB`.

    gaussian_features : array-like of int or bool, default=None
        Indices (or a boolean mask) of the features to treat as Gaussian.
        See :class:`MixedNB`.

    var_prior_weight : float, default=1.0
        Non-negative number of pseudo-observations shrinking each Gaussian
        variance towards the pooled variance of the feature (see
        :class:`MixedNB`).

    n_jobs : int, default=None
        Number of threads used to compute the conditional mutual information,
        to count and evaluate the conditionals and to evaluate the objective
        of the weights, which do not depend on it. ``None`` means 1 and
        ``-1`` all the processors.

    weight_level : int, default=4
        Granularity of the weights, from 1 (coarsest) to 4 (finest); see the
        table above.

    l2_reg : float, default=1.0
        Non-negative L2 regularization towards the generative solution
        (``w = 1``), added to the summed conditional log-likelihood.

    max_iter : int, default=1000
        Maximum number of L-BFGS-B iterations (at least 1). A
        :class:`~sklearn.exceptions.ConvergenceWarning` is raised at the end of
        :meth:`fit` when L-BFGS-B stops at ``max_iter`` before converging;
        increase ``max_iter`` or ``tol`` in that case.

    tol : float or None, default=1e-6
        Stopping tolerance of L-BFGS-B on the relative reduction of the
        objective and on the projected gradient. None uses SciPy's defaults,
        which are stricter on the objective (about 2e-9): they take about
        twice as many iterations for the same predictions.

    continuous_children : {"gaussian", "discretized"}, default="gaussian"
        How a continuous attribute is modelled as a child. With
        ``"gaussian"`` it keeps its values and has a Gaussian conditional,
        and only its role as a parent uses the bins of ``n_bins`` and
        ``strategy``. With ``"discretized"`` every continuous attribute is
        replaced by its bin, as a categorical attribute, in both roles: the
        model on discretized data of the original works, without a
        discretizer in a pipeline. Values beyond the training range fall in
        the first or the last bin.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels known to the classifier.

    n_features_in_ : int
        Number of features seen during :term:`fit`.

    feature_names_in_ : ndarray of shape (`n_features_in_`,)
        Names of features seen during :term:`fit`. Defined only when `X`
        has feature names that are all strings.

    mutual_info_ : ndarray of shape (n_features,)
        Empirical mutual information :math:`I(A_i; C)` (in nats) between every
        (discretized) attribute and the class.

    conditional_mutual_info_ : ndarray of shape (n_features, n_features)
        Empirical conditional mutual information :math:`I(A_i; A_j \\mid C)`
        (in nats) between every pair of (discretized) attributes.

    feature_order_ : ndarray of shape (n_features,)
        Attributes in the order in which they were added to the network
        (decreasing ``mutual_info_``).

    parents_ : list of ndarray
        ``parents_[i]`` holds the attribute parents of attribute ``i``, by
        decreasing ``conditional_mutual_info_``; it is empty for the
        attributes that depend only on the class.

    edges_ : list of tuple of int
        Arcs between attributes, as ``(parent, child)`` pairs of feature
        indices: ``parents_`` in the form :class:`TAN` and :class:`KDB`
        share. :meth:`to_dot` gives the whole network, class included.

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
        Naive Bayes on the original class. Provides the class prior, the
        conditionals of the attributes without attribute parents and the
        detected feature types (``feature_types_``).

    learned_weights_ : ndarray of shape (n_weights,)
        Learned weights ``w``.

    n_weights_ : int
        Number of weights, including the shared one for unseen combinations.

    prior_weights_ : ndarray of shape (n_classes,) or (1,)
        Weights of the class prior, taken from ``learned_weights_``.

    feature_weights_ : list of ndarray
        Weights of the conditional of every attribute, taken from
        ``learned_weights_``: a row per combination that ``weight_level``
        tells apart and a column per class when it has one. At level 1
        ``feature_weights_[i]`` is the single weight of attribute ``i``.

    n_iter_ : int
        Number of L-BFGS-B iterations.

    See Also
    --------
    KDB : The generative model.
    WeightedTAN : The same weighting on a TAN network.
    WeightedAnDE : Factor weights inside the SPnDEs of an AnDE ensemble.

    References
    ----------
    .. [1] Zaidi, N. A., Webb, G. I., Carman, M. J., Petitjean, F., Buntine, W.,
           Hynes, M., & De Sterck, H. (2017). Efficient parameter learning of
           Bayesian network classifiers. Machine Learning, 106(9-10), 1289-1329.
    .. [2] Sahami, M. (1996). Learning limited dependence Bayesian
           classifiers. In Proceedings of the Second International Conference
           on Knowledge Discovery and Data Mining (KDD-96), 335-338.

    Examples
    --------
    >>> import numpy as np
    >>> from sklearn.metrics import log_loss
    >>> from skbn import KDB, WeightedKDB
    >>> rng = np.random.RandomState(0)
    >>> y = rng.randint(0, 2, size=300)
    >>> x = rng.normal(size=300) + y
    >>> X = np.column_stack([x, x, x, rng.normal(size=300) + y])  # x three times
    >>> clf = WeightedKDB(k=2, weight_level=1).fit(X, y)
    >>> [p.tolist() for p in clf.parents_]
    [[], [0], [0, 1], [0, 1]]
    >>> clf.learned_weights_.round(1)  # the copies of x count less
    array([1. , 1.1, 0.3, 0.3, 1. , 1. ])
    >>> kdb = KDB(k=2).fit(X, y)
    >>> bool(log_loss(y, clf.predict_proba(X)) < log_loss(y, kdb.predict_proba(X)))
    True
    """

    _parameter_constraints: dict = {
        **KDB._parameter_constraints,
        **_WeightedAugmentedNB._weight_constraints,
    }

    def __init__(
        self,
        k=1,
        n_bins=5,
        strategy="quantile",
        alpha=1.0,
        categorical_features=None,
        bernoulli_features=None,
        gaussian_features=None,
        var_prior_weight=1.0,
        n_jobs=None,
        weight_level=4,
        l2_reg=1.0,
        max_iter=1000,
        tol=1e-6,
        continuous_children="gaussian",
    ):
        super().__init__(
            k=k,
            n_bins=n_bins,
            strategy=strategy,
            alpha=alpha,
            categorical_features=categorical_features,
            bernoulli_features=bernoulli_features,
            gaussian_features=gaussian_features,
            var_prior_weight=var_prior_weight,
            n_jobs=n_jobs,
            continuous_children=continuous_children,
        )
        self.weight_level = weight_level
        self.l2_reg = l2_reg
        self.max_iter = max_iter
        self.tol = tol
