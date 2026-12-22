"""Supervised discretizers of continuous attributes for scikit-learn pipelines."""

# Authors: scikit-bayes developers
# SPDX-License-Identifier: BSD-3-Clause

import heapq
from numbers import Integral, Real

import numpy as np
from sklearn.base import (
    BaseEstimator,
    OneToOneFeatureMixin,
    TransformerMixin,
    _fit_context,
)
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.utils._param_validation import Interval, StrOptions
from sklearn.utils.validation import _check_sample_weight, validate_data


def _validate_discretizer_sample_weight(sample_weight, X):
    """Validate optional per-sample weights for discretizers."""
    if sample_weight is None:
        return None
    sw = _check_sample_weight(sample_weight, X, dtype=np.float64)
    if np.any(sw < 0):
        raise ValueError("sample_weight must be non-negative.")
    if sw.sum() <= 0:
        raise ValueError("sample_weight must have a positive sum.")
    return sw


class DecisionTreeDiscretizer(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """
    Supervised discretizer that uses decision trees to find bin boundaries.

    A decision tree is fitted independently for each feature using the target
    variable ``y``.  The internal split thresholds of each tree are used as
    cut-points, providing a supervised alternative to equal-width or
    equal-frequency binning and serving as a practical proxy for MDL-based
    discretization (Fayyad & Irani, 1993).

    When a tree finds no beneficial split for a feature, the behaviour is
    controlled by ``fallback``:

    * ``"single"`` — assign all samples to bin 0 (the supervised criterion
      found no signal; downstream models see a constant column).
    * ``"quantile"`` — fall back to unsupervised equal-frequency binning via
      :class:`~sklearn.preprocessing.KBinsDiscretizer`.  Useful when the
      feature may carry signal through interactions not visible marginally.
    * ``"uniform"`` — fall back to unsupervised equal-width binning via
      :class:`~sklearn.preprocessing.KBinsDiscretizer`.

    .. warning::
        ``"quantile"`` and ``"uniform"`` mix supervised and unsupervised
        criteria within the same transformer.  This is intentional but should
        be noted when interpreting feature importances or model explanations.

    Missing values (``NaN``) are imputed with the per-feature median, fitted on
    the training data with its sample weights, in :meth:`fit` and in
    :meth:`transform`. A feature without any observed value is mapped to a
    single interval.

    Parameters
    ----------
    n_bins : int, default=10
        Maximum number of bins (leaves) produced per feature.  Must be >= 2.
    criterion : {"gini", "entropy", "log_loss"}, default="entropy"
        Impurity criterion used to evaluate candidate splits.  ``"entropy"``
        (equivalent to ``"log_loss"``) is the closest analogue to the MDL
        criterion.
    min_samples_leaf : int or float, default=5
        Minimum number of samples required in a leaf node.  A float in
        ``(0, 1)`` is a fraction of the training samples.  Increasing this
        value prevents very fine-grained splits on small datasets.
    fallback : {"single", "quantile", "uniform"}, default="single"
        Strategy for features where the decision tree finds no split.

        ``"single"``
            All samples are assigned to bin 0.  The supervised criterion
            found no marginal signal; the column becomes constant.
        ``"quantile"``
            Fall back to equal-frequency binning using ``n_bins`` bins.
        ``"uniform"``
            Fall back to equal-width binning using ``n_bins`` bins.
    random_state : int, RandomState instance or None, default=None
        Controls the randomness of the decision tree estimator.  Pass an int
        for reproducible results across multiple function calls.

    Attributes
    ----------
    n_features_in_ : int
        Number of features seen during :meth:`fit`.
    feature_names_in_ : ndarray of shape (`n_features_in_`,)
        Names of features seen during :meth:`fit`.  Defined only when `X`
        has feature names that are all strings.
    thresholds_ : list of ndarray of shape (n_thresholds_i,)
        Sorted split thresholds for each feature ``i``.  An empty array
        indicates that the tree found no beneficial split; the ``fallback``
        strategy is applied for those features.
    imputers_ : list of SimpleImputer
        Median imputer of each feature.
    fallback_discretizers_ : list of KBinsDiscretizer or None
        Fitted fallback discretizers for features with no tree split.
        ``None`` for features that were successfully split by the tree, or
        when ``fallback="single"``.

    Examples
    --------
    >>> import numpy as np
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> disc = DecisionTreeDiscretizer(n_bins=5, random_state=0)
    >>> X_disc = disc.fit_transform(X, y)
    >>> X_disc.shape
    (150, 4)
    >>> disc_qnt = DecisionTreeDiscretizer(n_bins=5, fallback="quantile", random_state=0)
    >>> X_disc_qnt = disc_qnt.fit_transform(X, y)
    """

    _parameter_constraints: dict = {
        "n_bins": [Interval(Integral, 2, None, closed="left")],
        "criterion": [StrOptions({"gini", "entropy", "log_loss"})],
        "min_samples_leaf": [
            Interval(Integral, 1, None, closed="left"),
            Interval(Real, 0, 1, closed="neither"),
        ],
        "fallback": [StrOptions({"single", "quantile", "uniform"})],
        "random_state": ["random_state"],
    }

    def __init__(
        self,
        n_bins=10,
        criterion="entropy",
        min_samples_leaf=5,
        fallback="single",
        random_state=None,
    ):
        self.n_bins = n_bins
        self.criterion = criterion
        self.min_samples_leaf = min_samples_leaf
        self.fallback = fallback
        self.random_state = random_state

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @_fit_context(prefer_skip_nested_validation=True)
    def fit(self, X, y, sample_weight=None):
        """
        Fit one decision tree per feature to determine bin boundaries.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.  May contain ``NaN`` values.
        y : array-like of shape (n_samples,)
            Target class labels used to guide supervised splitting.
        sample_weight : array-like of shape (n_samples,), default=None
            Non-negative weights of the training samples. Samples with weight
            0 are ignored.

        Returns
        -------
        self : DecisionTreeDiscretizer
            Fitted estimator.

        Raises
        ------
        ValueError
            If ``n_bins`` is less than 2 or ``fallback`` is not valid.
        """
        # Imported here: sklearn.tree pulls in some hundred modules that the
        # rest of the package does not need
        from sklearn.tree import DecisionTreeClassifier

        X, y = validate_data(self, X, y, ensure_all_finite="allow-nan")
        sw = _validate_discretizer_sample_weight(sample_weight, X)
        if sw is not None:
            pos = sw > 0
            if not np.all(pos):
                X = X[pos]
                y = y[pos]
                sw = sw[pos]
        self.thresholds_ = []
        self.imputers_ = []
        self.fallback_discretizers_ = []

        total_weight = float(sw.sum()) if sw is not None else float(X.shape[0])
        if sw is None:
            tree_min_leaf = self.min_samples_leaf
            tree_min_weight_frac = 0.0
            can_split = True
        elif isinstance(self.min_samples_leaf, Integral):
            can_split = 2 * self.min_samples_leaf <= total_weight
            tree_min_leaf = 1
            if can_split:
                frac = self.min_samples_leaf / total_weight
                if frac * total_weight > self.min_samples_leaf:
                    frac = float(np.nextafter(frac, 0.0))
                tree_min_weight_frac = min(0.5, frac)
            else:
                tree_min_weight_frac = 0.5
        else:
            can_split = self.min_samples_leaf <= 0.5
            tree_min_leaf = 1
            tree_min_weight_frac = min(0.5, float(self.min_samples_leaf))

        for i in range(self.n_features_in_):
            imputer = _fit_imputer(X[:, [i]], sw)
            xi_clean = _impute(imputer, X[:, i]).reshape(-1, 1)

            if can_split:
                tree = DecisionTreeClassifier(
                    criterion=self.criterion,
                    max_leaf_nodes=self.n_bins,
                    min_samples_leaf=tree_min_leaf,
                    min_weight_fraction_leaf=tree_min_weight_frac,
                    random_state=self.random_state,
                )
                tree.fit(xi_clean, y, sample_weight=sw)
                raw = tree.tree_.threshold
                thresholds = np.sort(np.unique(raw[raw != -2]))
            else:
                thresholds = np.empty(0, dtype=float)

            self.thresholds_.append(thresholds)
            self.imputers_.append(imputer)
            self.fallback_discretizers_.append(
                self._fit_fallback(xi_clean, thresholds, sample_weight=sw)
            )

        return self

    def transform(self, X):
        """
        Discretize ``X`` using the bin boundaries found during :meth:`fit`.

        Each continuous value is replaced by the integer index of the bin it
        falls into (0-based).  ``NaN`` values are first imputed using the
        per-feature median computed at fit time.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data to discretize.  May contain ``NaN`` values.

        Returns
        -------
        X_out : ndarray of shape (n_samples, n_features)
            Discretized array with integer bin indices (stored as float).

        Raises
        ------
        sklearn.exceptions.NotFittedError
            If the estimator has not been fitted yet.
        ValueError
            If the number of features in ``X`` differs from that seen in
            :meth:`fit`.
        """
        X = validate_data(self, X, reset=False, ensure_all_finite="allow-nan")

        X_out = np.empty_like(X, dtype=X.dtype)

        for i in range(self.n_features_in_):
            xi = _impute(self.imputers_[i], X[:, i])
            thresholds = self.thresholds_[i]

            if thresholds.size > 0:
                X_out[:, i] = np.digitize(xi, thresholds)
            else:
                fb = self.fallback_discretizers_[i]
                if fb is not None:
                    X_out[:, i] = fb.transform(xi.reshape(-1, 1)).ravel()
                else:
                    X_out[:, i] = 0

        return X_out

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _fit_fallback(self, xi, thresholds, sample_weight=None):
        """Return a fitted fallback discretizer if needed, or ``None``.

        A fallback is only created when ``thresholds`` is empty (i.e. the
        decision tree found no split) and ``self.fallback`` is not
        ``"single"``.

        Parameters
        ----------
        xi : ndarray of shape (n_samples, 1)
            Imputed single-feature column.
        thresholds : ndarray of shape (n_thresholds,)
            Split thresholds extracted from the fitted tree.
        sample_weight : ndarray of shape (n_samples,) or None, default=None
            Positive sample weights.

        Returns
        -------
        discretizer : KBinsDiscretizer or None
        """
        if thresholds.size > 0 or self.fallback == "single":
            return None

        kwargs = {}
        fit_kwargs = {}
        if self.fallback == "quantile":
            import sklearn
            from sklearn.utils.fixes import parse_version

            if parse_version(
                parse_version(sklearn.__version__).base_version
            ) >= parse_version("1.7"):
                kwargs["quantile_method"] = "averaged_inverted_cdf"
            if sample_weight is not None:
                fit_kwargs["sample_weight"] = sample_weight
        discretizer = KBinsDiscretizer(
            n_bins=self.n_bins,
            encode="ordinal",
            strategy=self.fallback,  # "quantile" or "uniform"
            **kwargs,
        )
        discretizer.fit(xi, **fit_kwargs)
        return discretizer


def _fit_imputer(xi, sample_weight=None):
    """Imputer of the median of a column ``xi`` of shape (n_samples, 1), with
    the optional positive ``sample_weight`` (0 when no value is observed)."""
    from sklearn.impute import SimpleImputer

    imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(xi)
    observed = ~np.isnan(xi[:, 0])
    if sample_weight is not None and observed.any():
        x, w = xi[observed, 0], sample_weight[observed]
        order = np.argsort(x)
        x, cum = x[order], np.cumsum(w[order])
        half = cum[-1] / 2
        # With integer weights, the median of the repeated values
        imputer.statistics_[0] = (
            x[np.searchsorted(cum, half, side="left")]
            + x[min(np.searchsorted(cum, half, side="right"), len(x) - 1)]
        ) / 2
    return imputer


def _impute(imputer, xi):
    """The 1-D column ``xi`` with its missing values imputed."""
    # Models pickled with 1.5.0 have no imputer for the columns that were
    # complete in training
    if imputer is None or not np.isnan(xi).any():
        return xi
    return imputer.transform(xi.reshape(-1, 1)).ravel()


def _entropy(counts):
    """Shannon entropy (bits) of each row of a class-count array."""
    counts = np.atleast_2d(counts).astype(float)
    totals = counts.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(totals > 0, counts / totals, 0.0)
        logp = np.where(p > 0, np.log2(p), 0.0)
    return -(p * logp).sum(axis=1)


def _mdlp_cuts(x, y, n_classes, max_bins=None, sample_weight=None):
    """Cut-points of Fayyad and Irani (1993) for the values ``x`` with class
    indices ``y``, sorted.

    Every interval is split at the cut-point of least class entropy while the
    gain of the split passes the MDL test. The splits are made in decreasing
    order of the entropy they remove, so that ``max_bins`` keeps the most
    informative ones; without it the order does not change the result.
    """
    if sample_weight is not None:
        pos = sample_weight > 0
        if not np.all(pos):
            x = x[pos]
            y = y[pos]
            sample_weight = sample_weight[pos]
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    # counts[i]: weighted number of samples of each class among the first i
    counts = np.zeros((len(xs) + 1, n_classes))
    if sample_weight is None:
        counts[np.arange(1, len(xs) + 1), y[order]] = 1.0
    else:
        counts[np.arange(1, len(xs) + 1), y[order]] = sample_weight[order]
    np.cumsum(counts, axis=0, out=counts)

    def best_split(lo, hi):
        """``(-entropy removed, lo, hi, position)`` of the best cut of
        ``xs[lo:hi]``, or None when no cut passes the MDL test."""
        if hi - lo < 2:
            return None
        seg_x = xs[lo:hi]
        candidates = np.flatnonzero(seg_x[1:] > seg_x[:-1]) + 1  # left sizes
        if candidates.size == 0:
            return None
        total = counts[hi] - counts[lo]
        n = float(total.sum())
        if n <= 1.0:
            return None
        left = counts[lo + candidates] - counts[lo]
        right = total - left
        n_left = left.sum(axis=1)
        n_right = n - n_left
        ent_split = (n_left * _entropy(left) + n_right * _entropy(right)) / n
        best = int(np.argmin(ent_split))

        ent_s = _entropy(total)[0]
        ent_l = _entropy(left[best])[0]
        ent_r = _entropy(right[best])[0]
        gain = ent_s - ent_split[best]
        k = np.count_nonzero(total)
        k1 = np.count_nonzero(left[best])
        k2 = np.count_nonzero(right[best])
        delta = np.log2(3.0**k - 2.0) - (k * ent_s - k1 * ent_l - k2 * ent_r)
        if gain <= (np.log2(n - 1.0) + delta) / n:
            return None
        return -n * gain, lo, hi, lo + int(candidates[best])

    cuts = []
    first = best_split(0, len(xs))
    heap = [] if first is None else [first]
    while heap and (max_bins is None or len(cuts) + 1 < max_bins):
        _, lo, hi, pos = heapq.heappop(heap)
        cuts.append((xs[pos - 1] + xs[pos]) / 2.0)
        for split in (best_split(lo, pos), best_split(pos, hi)):
            if split is not None:
                heapq.heappush(heap, split)
    return np.sort(np.asarray(cuts, dtype=float))


class MDLPDiscretizer(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    r"""
    Supervised entropy discretization with the MDL stopping rule.

    Implements the recursive minimum-entropy partitioning of Fayyad and Irani
    (1993). Each interval is split at the cut-point that minimises the
    class-information entropy of the induced partition, and the split is
    accepted only if its information gain exceeds the Minimum Description
    Length threshold

    .. math::
        \mathrm{Gain}(A, T; S) > \frac{\log_2(N-1)}{N} + \frac{\Delta(A, T; S)}{N},
        \qquad \Delta = \log_2(3^k - 2) - [k\,E(S) - k_1 E(S_1) - k_2 E(S_2)],

    where ``k``, ``k1`` and ``k2`` are the numbers of classes present in the
    interval and in its two halves. A feature for which no split is accepted
    is mapped to a single interval (bin 0), so the discretizer also acts as a
    filter for attributes with no marginal class information.

    Missing values (``NaN``) are imputed with the per-feature median, fitted on
    the training data with its sample weights. A feature without any observed
    value is mapped to a single interval.

    Parameters
    ----------
    max_bins : int or None, default=None
        Optional cap on the number of intervals per feature, at least 2: the
        cuts that remove the most class entropy are kept. ``None`` applies the
        pure MDL criterion.

    Attributes
    ----------
    n_features_in_ : int
        Number of features seen during :meth:`fit`.
    feature_names_in_ : ndarray of shape (`n_features_in_`,)
        Names of features seen during :meth:`fit`. Defined only when `X`
        has feature names that are all strings.
    cut_points_ : list of ndarray
        Sorted cut-points of each feature (empty if the feature was collapsed).
    imputers_ : list of SimpleImputer
        Median imputer of each feature.

    References
    ----------
    Fayyad, U. M. and Irani, K. B. (1993). Multi-interval discretization of
    continuous-valued attributes for classification learning. IJCAI, 1022-1027.

    Examples
    --------
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> disc = MDLPDiscretizer().fit(X, y)
    >>> [len(c) for c in disc.cut_points_]
    [2, 2, 2, 2]
    """

    _parameter_constraints: dict = {
        "max_bins": [Interval(Integral, 2, None, closed="left"), None],
    }

    def __init__(self, max_bins=None):
        self.max_bins = max_bins

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags

    @_fit_context(prefer_skip_nested_validation=True)
    def fit(self, X, y, sample_weight=None):
        """
        Find the MDL cut-points of every feature.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data. May contain ``NaN`` values.
        y : array-like of shape (n_samples,)
            Class labels.
        sample_weight : array-like of shape (n_samples,), default=None
            Non-negative weights of the training samples. Samples with weight
            0 are ignored.

        Returns
        -------
        self : MDLPDiscretizer
            Fitted estimator.
        """
        X, y = validate_data(self, X, y, ensure_all_finite="allow-nan")
        sw = _validate_discretizer_sample_weight(sample_weight, X)
        if sw is not None:
            pos = sw > 0
            if not np.all(pos):
                X = X[pos]
                y = y[pos]
                sw = sw[pos]
        y_codes = np.unique(y, return_inverse=True)[1]
        n_classes = y_codes.max() + 1

        self.cut_points_ = []
        self.imputers_ = []
        for i in range(self.n_features_in_):
            imputer = _fit_imputer(X[:, [i]], sw)
            xi = _impute(imputer, X[:, i])
            self.imputers_.append(imputer)
            self.cut_points_.append(self._fit_feature(xi, y_codes, n_classes, sw))
        return self

    def _fit_feature(self, x, y, n_classes, sample_weight=None):
        return _mdlp_cuts(x, y, n_classes, self.max_bins, sample_weight=sample_weight)

    def transform(self, X):
        """
        Map each value to the index of its interval (0-based).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data to discretize. May contain ``NaN`` values.

        Returns
        -------
        X_out : ndarray of shape (n_samples, n_features)
            Integer interval indices (stored as float).
        """
        X = validate_data(self, X, reset=False, ensure_all_finite="allow-nan")
        X_out = np.empty(X.shape, dtype=float)
        for i in range(self.n_features_in_):
            xi = _impute(self.imputers_[i], X[:, i])
            X_out[:, i] = np.digitize(xi, self.cut_points_[i])
        return X_out
