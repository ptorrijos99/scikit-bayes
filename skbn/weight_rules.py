"""
AnDE with the component weights of published rules.

Several models weight the components of AODE with a formula on the training
data or with the posterior of the weights, instead of the discriminative fit
of :class:`~skbn.WeightedAnDE`. They differ in the rule and in what they pool,
so :class:`RuleWeightedAnDE` has one class for all of them, at any order and
with any type of attribute.
"""

# Authors: scikit-bayes developers
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
from scipy.special import log_softmax, xlogy
from sklearn.base import _fit_context
from sklearn.utils._param_validation import StrOptions
from sklearn.utils.validation import column_or_1d

from ._core import (
    _VAR_SMOOTHING,
    _fit_weights,
    _n_pieces,
    _row_chunks,
    _validate_input,
    _validate_sample_weight,
    _warn_not_converged,
    _weighted_moments,
)
from ._kernels import (
    TrainingChildren,
    _threads,
    add_components,
    component_scores,
    leave_one_out_joint,
    mixture_objective,
)
from ._spnde import _BaseAnDE
from .ande import AnDE, WeightedAnDE

# Log-weight of a component of weight 0: it only counts where no other does
_LOG_ZERO_WEIGHT = -1e5

# Weight kept for the model without attributes in the "compression" rule
_NULL_WEIGHT = 0.01

# Leave-one-out joints held at a time, in values of 8 bytes
_BLOCK_VALUES = 1 << 23


class RuleWeightedAnDE(WeightedAnDE):
    """
    AnDE with component weights set by a published rule.

    The components are the SPnDEs of :class:`AnDE` and the prediction is their
    weighted mean. ``rule`` sets the weights, and ``average`` what the mean
    pools: the joints :math:`P_m(y, x)` or the posteriors :math:`P_m(y | x)`.
    The published models, all of them for ``n_dependence=1`` and discrete
    attributes, are these:

    ==============  ===================  =================
    Model           ``rule``             ``average``
    ==============  ===================  =================
    MAPLMG          ``"map"``            ``"joint"``
    MAPLMD          ``"map"``            ``"posterior"``
    WAODE           ``"mutual_info"``    ``"joint"``
    AVWAODE-KL      ``"kl"``             ``"joint"``
    COMP-AODE       ``"compression"``    ``"posterior"``
    ==============  ===================  =================

    MAPLMG and MAPLMD come from [1]_, WAODE from [2]_, AVWAODE-KL from [3]_ and
    COMP-AODE from [4]_. The estimates are smoothed as in :class:`AnDE`. MAPLMG
    and MAPLMD smooth theirs in the same way with ``alpha=1``. The others use a
    weaker smoothing, so on small samples the predictions can differ from those
    of the original programs.
    Every other combination of the options is also a model.

    The rules are

    - ``"map"``: the weights of a mixture, positive and adding up to one, of
      maximum posterior probability, with the conditional likelihood of the
      training data and the prior :math:`\\prod_m w_m`. Every sample is
      evaluated by the components fitted without it.
    - ``"mutual_info"``: the mutual information of the super-parents of the
      component and the class.
    - ``"kl"``: a weight for every value :math:`x_p` of the super-parents, the
      Kullback-Leibler divergence of :math:`P(y | x_p)` from :math:`P(y)`.
    - ``"compression"``: how much the component compresses the classes of the
      training data with respect to their entropy, and 0 when it does not.

    Parameters
    ----------
    n_dependence : int, default=1
        Order ``n`` of the dependence, the number of super-parent attributes of
        each SPnDE. It must satisfy ``0 <= n_dependence <= n_features``.

    rule : {"map", "mutual_info", "kl", "compression"}, default="map"
        How the weights are set. ``"map"`` is not defined for the geometric
        mean.

    n_bins : int, default=5
        Number of bins for discretizing continuous attributes when they act as
        super-parents (at least 2). The rules see those bins too.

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
        Number of threads used to count and evaluate the SPnDEs and to set the
        weights, which do not depend on it. ``None`` means 1 unless in a
        :obj:`joblib.parallel_backend` context. ``-1`` means using all
        processors.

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
        pooled variance of the feature (see :class:`MixedNB`).

    min_parent_count : int, default=1
        Minimum training frequency of a parent instantiation for its SPnDE to
        take part in the prediction of an instance. ``0`` behaves as 1.

    unseen_state : {"laplace", "backoff"}, default="laplace"
        Child conditionals used for an augmented state never seen in training,
        as in :class:`AnDE`.

    mean : {"arithmetic", "geometric"}, default="arithmetic"
        Pooling of the components. With the geometric mean the weights are
        exponents, divided by their mean.

    average : {"joint", "posterior"}, default="joint"
        What the arithmetic mean pools: the components' joints
        :math:`P_m(y, x)` or their posteriors :math:`P_m(y | x)`, which are
        weighted after normalizing them. Both give the same geometric mean.

    continuous_children : {"gaussian", "discretized"}, default="gaussian"
        How a continuous attribute is modelled as a child, as in
        :class:`AnDE`.

    continuous_parents : {"density", "probability"}, default="density"
        What the bin of a continuous super-parent adds to its components when
        the continuous children are Gaussian, as in :class:`AnDE`.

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
        The fitted SPnDEs, as in :class:`AnDE`.

    cut_points_ : list of ndarray or None
        Cut-points of the continuous attributes that the model bins, and
        None for the other attributes: bin ``b`` of attribute ``i`` holds the
        values from ``cut_points_[i][b - 1]`` (included) to
        ``cut_points_[i][b]``.

    feature_types_ : dict
        Indices of the attributes of each type the model uses, under the keys
        ``"gaussian"``, ``"categorical"`` and ``"bernoulli"``.

    backoff_ : MixedNB
        Naive Bayes on the original class, used for the class-level
        conditionals, to resolve the type of every attribute and as the
        fallback when no SPnDE qualifies.

    coef_theta_ : ndarray of shape (n_weights,)
        ``log w`` with the arithmetic mean, ``w`` with the geometric one.

    learned_weights_ : ndarray of shape (n_weights,)
        Weights ``w``: one per component, or one per value of its super-parents
        seen in training with ``rule="kl"``, and a last one that is not used.
        :meth:`weight_table` returns them with what they weight.

    n_weights_ : int
        Number of weights, including the last one.

    n_iter_ : int
        Number of L-BFGS-B iterations of ``rule="map"``, 0 for the others.

    See Also
    --------
    AnDE : The model without weights.
    WeightedAnDE : AnDE with discriminatively learned weights.

    Notes
    -----
    ``rule="map"`` keeps two numbers of four bytes per training sample and
    component (one, and one byte, with ``average="posterior"``). The estimates
    of a sample are those of the model fitted without it, except for the
    cut-points of the super-parents and the overall mean and variance of every
    continuous attribute, which are always those of all the samples.

    References
    ----------
    .. [1] Cerquides, J., & López de Mántaras, R. (2005). Robust Bayesian
           linear classifier ensembles. In Machine Learning: ECML 2005, 72-83.
    .. [2] Jiang, L., & Zhang, H. (2006). Weightily averaged one-dependence
           estimators. In PRICAI 2006: Trends in Artificial Intelligence,
           970-974.
    .. [3] Yu, L., Jiang, L., Wang, D., & Zhang, L. (2017). Attribute value
           weighted average of one-dependence estimators. Entropy, 19(9), 501.
    .. [4] Corani, G., & Antonucci, A. (2014). Credal ensembles of classifiers.
           Computational Statistics & Data Analysis, 71, 818-831.

    Examples
    --------
    >>> import numpy as np
    >>> from skbn import RuleWeightedAnDE
    >>> rng = np.random.RandomState(0)
    >>> x0 = rng.randint(0, 2, size=200)
    >>> x1 = rng.randint(0, 2, size=200)
    >>> x2 = rng.randint(0, 3, size=200)  # noise
    >>> y = x0 ^ x1  # exclusive or: no attribute is informative on its own
    >>> X = np.column_stack([x0, x1, x2])
    >>> clf = RuleWeightedAnDE(rule="map").fit(X, y)  # MAPLMG
    >>> int(clf.learned_weights_[:3].argmin())  # the component of the noise
    2
    >>> clf.score(X, y)
    1.0
    """

    # The configuration of WeightedAnDE that this model fixes. The posteriors
    # are normalized before the weights, in _design, and not by its kernels
    _average = "joint"
    _weight_scope = "component"
    _modular = False

    @property
    def _weight_level(self):
        return 2 if self.rule == "kl" else 1

    _parameter_constraints: dict = {
        **AnDE._parameter_constraints,
        "rule": [StrOptions({"map", "mutual_info", "kl", "compression"})],
    }

    def __init__(
        self,
        n_dependence=1,
        rule="map",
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
        continuous_children="gaussian",
        continuous_parents="density",
    ):
        _BaseAnDE.__init__(
            self,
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
        self.rule = rule
        self.mean = mean
        self.average = average
        self.continuous_children = continuous_children
        self.continuous_parents = continuous_parents

    @_fit_context(prefer_skip_nested_validation=True)
    def fit(self, X, y, sample_weight=None):
        """
        Fit the generative ensemble, then set the weights of its components.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training vectors, where ``n_samples`` is the number of samples and
            ``n_features`` is the number of features. May contain missing
            values (``NaN`` or missing labels).

        y : array-like of shape (n_samples,)
            Target values.

        sample_weight : array-like of shape (n_samples,), default=None
            Non-negative weights applied to individual samples. A weight of 2
            is the same as repeating the sample.

        Returns
        -------
        self : object
            Returns the instance itself.
        """
        if self.rule == "map" and self.mean == "geometric":
            raise ValueError("rule='map' is not defined for mean='geometric'.")
        AnDE.fit(self, X, y, sample_weight=sample_weight)

        X = _validate_input(self, X, reset=False)
        sw = _validate_sample_weight(sample_weight, X)
        y_idx = np.searchsorted(self.classes_, column_or_1d(y))
        if sw is not None and np.any(sw == 0):
            pos = sw > 0
            X, y_idx, sw = X[pos], y_idx[pos], sw[pos]
        self._setup_weights(X)
        self.n_iter_ = 0
        if len(self.ensemble_) == 1 and self.rule != "kl":
            w = np.ones(1)
        else:
            w = getattr(self, f"_{self.rule}_weights")(X, y_idx, sw)
        if w.max(initial=0.0) <= 1e-12:  # No component is better than none
            w = np.ones(len(w))
        w = np.append(w, 0.0)
        if self._offset:
            with np.errstate(divide="ignore"):
                self.coef_theta_ = np.where(w > 1e-12, np.log(w), _LOG_ZERO_WEIGHT)
        else:
            self.coef_theta_ = w / w[:-1].mean()
        self.learned_weights_ = self._to_weights(self.coef_theta_)
        return self

    def _design(self, X):
        """The design of :class:`WeightedAnDE`, with the posteriors of the
        components in place of their joints when they are averaged."""
        design, nb_jll = super()._design(X)
        if self.average == "posterior" and self._offset:
            scores = design.intercept
            peak = scores.max(axis=1, keepdims=True)
            with np.errstate(invalid="ignore"):  # Only in those not active
                total = np.exp(scores - peak).sum(axis=1, keepdims=True)
            scores -= peak + np.log(total)
        return design, nb_jll

    # --- Rules --------------------------------------------------------------
    # The weights of the components, or of the values of their super-parents
    # in the order of the keys, from the training data

    def _parent_divergences(self, X, y, sw):
        """``P(x_p)`` and the divergence of ``P(y | x_p)`` from ``P(y)`` for
        the values of the super-parents that occur, a pair of arrays per
        component."""
        n_classes = len(self.classes_)
        codes = self._training_codes(X, parents=True)
        prior = self.class_count_ / self.class_count_.sum()
        for own, stride in zip(self._tables.parents, self._tables.strides):
            keys, labels, weights = stride @ codes[own].astype(np.int64), y, sw
            missing = (codes[own] < 0).any(axis=0)
            if missing.any():
                keys, labels = keys[~missing], y[~missing]
                weights = None if sw is None else sw[~missing]
            values, at = np.unique(keys, return_inverse=True)
            joint = np.bincount(
                at.reshape(-1) * n_classes + labels,
                weights=weights,
                minlength=len(values) * n_classes,
            ).reshape(-1, n_classes)
            count = joint.sum(axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                posterior = joint / count[:, None]
                terms = np.where(joint > 0, posterior * np.log(posterior / prior), 0)
            yield count / max(count.sum(), 1e-300), np.maximum(terms.sum(axis=1), 0)

    def _mutual_info_weights(self, X, y, sw):
        return np.array([p @ kl for p, kl in self._parent_divergences(X, y, sw)])

    def _kl_weights(self, X, y, sw):
        return np.concatenate([kl for _, kl in self._parent_divergences(X, y, sw)])

    def _compression_weights(self, X, y, sw):
        """One minus the code length of the classes given the component over
        that of the model without attributes. The prior gives a weight to the
        latter and shares the rest among the components."""
        n_classes, n_models = len(self.classes_), len(self.ensemble_)
        code = np.full(n_models, np.log((1 - _NULL_WEIGHT) / n_models))
        for rows in _row_chunks(len(y), n_classes * n_models):
            scores, _, active, _ = self._jll_per_model(X[rows])
            peak = scores.max(axis=1)
            with np.errstate(invalid="ignore"):
                gain = scores[np.arange(len(scores)), y[rows]] - peak
                gain -= np.log(np.exp(scores - peak[:, None]).sum(axis=1))
            gain = np.where(active, np.nan_to_num(gain, nan=0.0), 0.0)
            code += gain.sum(axis=0) if sw is None else sw[rows] @ gain
        prior = self.class_count_ / self.class_count_.sum()
        null = xlogy(self.class_count_, prior).sum() + np.log(_NULL_WEIGHT)
        return np.maximum(1 - code / null, 0)

    def _map_weights(self, X, y, sw):
        """The mixture of maximum posterior probability, whose logarithm is
        ``sum_r log(A_r w / B_r w) + sum_m log w_m`` with the tables of
        :meth:`_leave_one_out`."""
        tables = self._leave_one_out(X, y, sw)
        weights = np.zeros(0) if sw is None else sw
        n_models = len(self.ensemble_)
        pieces = _n_pieces(len(y), len(y) * n_models, n_models)

        def loss(theta):
            log_w = log_softmax(theta)
            w = np.exp(log_w)
            value, grad = mixture_objective(w, *tables, weights, pieces)
            grad = w * grad - 1
            return value - log_w.sum(), grad - w * grad.sum()

        max_iter = 2000
        with _threads(self.n_jobs):
            theta, self.n_iter_, converged = _fit_weights(
                loss, np.zeros(n_models), 0.0, max_iter, tol=1e-11, gtol=1e-8
            )
        _warn_not_converged(int(not converged), 1, max_iter)
        return np.exp(log_softmax(theta))

    def _leave_one_out(self, X, y, sw):
        """Likelihood that every component gives to each training sample when
        it is fitted without it: the tables of :func:`add_components`."""
        n, n_models = len(y), len(self.ensemble_)
        n_classes, joints = len(self.classes_), self.average == "joint"
        parent_codes = self._training_codes(X, parents=True)
        codes = self._training_codes(X, parents=False)
        xg = X[:, self.backoff_.feature_types_["gaussian"]]
        xg = np.ascontiguousarray(xg, dtype=np.float64)
        weights = np.zeros(0) if sw is None else sw
        children = self._training_children(codes, xg, y, sw)
        options = (max(self.min_parent_count, 1), self.unseen_state == "backoff")

        true = np.zeros((n, n_models), dtype=np.float32)
        both = np.zeros((n, n_models) if joints else (0, 0), dtype=np.float32)
        takes_part = np.zeros((0, 0) if joints else (n, n_models), dtype=bool)
        peaks = np.full((n, 2), -np.inf)
        size = max(1, _BLOCK_VALUES // n)
        with _threads(self.n_jobs):
            for lo in range(0, n_models, size):
                own = slice(lo, min(lo + size, n_models))
                # The same tables with some of the components
                tables = self._tables._replace(
                    parents=self._tables.parents[own],
                    strides=self._tables.strides[own],
                    n_combos=self._tables.n_combos[own],
                    group=self._tables.group[own],
                )
                joint, active, total = leave_one_out_joint(
                    y,
                    parent_codes,
                    codes,
                    xg,
                    weights,
                    tables.parents,
                    tables.strides,
                    tables.n_combos,
                    n_classes,
                    float(self.alpha),
                    *options,
                    float(self.var_prior_weight),
                    self._variance_smoothing(tables.parents, children.pooled_var),
                    children,
                )
                cells = float(self.alpha) * n_classes * tables.n_combos
                for rows in _row_chunks(n, n_classes * len(cells) + 4 * X.shape[1]):
                    inputs = self._evaluation_inputs(X[rows])
                    scores = component_scores(inputs, tables, *options, False)[0]
                    add_components(
                        true,
                        both,
                        takes_part,
                        peaks,
                        rows.start,
                        lo,
                        scores[..., 0],
                        joint,
                        active,
                        y,
                        weights,
                        total,
                        cells,
                    )
        return true, both, takes_part

    def _training_codes(self, X, parents):
        """The codes of ``X`` as parents or as children, negative when
        missing, transposed and in as few bytes as they take."""
        cards = self._encoder.cards_ if parents else self._layout()[3]
        dtype = np.int16 if cards.max() < 2**15 else np.int32
        out = np.empty(X.shape[::-1], dtype=dtype)
        for rows in _row_chunks(len(X), 8 * X.shape[1]):
            if parents:
                codes, unseen = self._encoder.transform(X[rows])
                out[:, rows] = np.where(unseen, -1, codes).T
            else:
                out[:, rows] = self._value_codes(X[rows]).T
        return out

    def _variance_smoothing(self, parents, pooled):
        """What the fit of the components adds to the variances of their
        Gaussian children, shape (n_models, n_gaussian)."""
        if self._log_width.size or not len(pooled):
            return np.tile(_VAR_SMOOTHING * pooled, (len(parents), 1))
        gauss = np.asarray(self.backoff_.feature_types_["gaussian"])
        is_parent = (parents[:, :, None] == gauss).any(axis=1)
        largest = np.where(is_parent, 0.0, pooled).max(axis=1, keepdims=True)
        return np.tile(_VAR_SMOOTHING * largest, (1, len(gauss)))

    def _training_children(self, codes, xg, y, sw):
        """The :class:`~skbn._kernels.TrainingChildren` of the training data."""
        kind, voff, gidx, cards = self._layout()
        n_classes = len(self.classes_)
        pooled_mean, pooled_var = _weighted_moments(xg, sw)
        count = np.zeros((n_classes, int(cards.sum())))
        total = np.zeros((n_classes, len(kind)))
        moments = np.zeros((3, n_classes, xg.shape[1]))
        if self.unseen_state == "backoff":  # Only then are they used
            for j in np.flatnonzero(cards):
                valid = codes[j] >= 0
                table = np.bincount(
                    y[valid] * cards[j] + codes[j, valid],
                    weights=None if sw is None else sw[valid],
                    minlength=n_classes * cards[j],
                ).reshape(n_classes, cards[j])
                count[:, voff[j] : voff[j] + cards[j]] = table
                total[:, j] = table.sum(axis=1)
            for c in range(n_classes if xg.shape[1] else 0):
                own = y == c
                weights = np.ones(own.sum()) if sw is None else sw[own]
                moments[0, c] = weights @ ~np.isnan(xg[own])
                moments[1:, c] = _weighted_moments(xg[own], weights)
        epsilon = np.zeros(xg.shape[1])
        if xg.shape[1]:
            epsilon += self.backoff_.estimators_["gaussian"].epsilon_
        return TrainingChildren(
            kind=kind,
            cards=cards,
            gidx=gidx,
            log_width=self._log_width,
            pooled_mean=pooled_mean,
            pooled_var=pooled_var,
            log_unit=self._log_unit,
            voff=voff,
            class_count=count,
            class_total=total,
            class_weight=moments[0],
            class_mean=moments[1],
            class_var=moments[2],
            class_epsilon=epsilon,
        )
