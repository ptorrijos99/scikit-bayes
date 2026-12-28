"""
General tests for all estimators in skbn.
"""

# Authors: scikit-bayes developers
# SPDX-License-Identifier: BSD-3-Clause

from sklearn.utils.estimator_checks import parametrize_with_checks

from skbn import TAN, AnDE, RuleWeightedAnDE, WeightedAnDE, WeightedKDB, WeightedNB
from skbn.tests._discovery import all_estimators


def _few_iterations(estimator):
    """``estimator`` with a few optimizer iterations, if it has any. These
    checks are about the scikit-learn API, not about how well the weights fit
    (tested on their own); with the kernels run as Python, as for coverage,
    the full optimization of every check would take tens of minutes."""
    if "max_iter" in estimator.get_params():
        estimator.set_params(max_iter=3)
    return estimator


VARIANTS = [
    AnDE(mean="geometric"),
    WeightedAnDE(mean="geometric"),
    WeightedAnDE(weight_scope="factor", weight_level=4),
    WeightedAnDE(mean="geometric", weight_scope="factor", weight_level=4),
    # The modular hybrid with arithmetic component weights is only
    # identifiable at the class-specific granularities
    WeightedAnDE(modular=True, weight_level=3),
    WeightedAnDE(modular=True, weight_scope="factor", weight_level=1),
    # Continuous attributes discretized as children too
    AnDE(continuous_children="discretized"),
    TAN(strategy="mdlp", continuous_children="discretized"),
    WeightedKDB(k=2, continuous_children="discretized"),
    WeightedNB(weight_level=1),
    AnDE(average="posterior"),
    RuleWeightedAnDE(average="posterior"),
    RuleWeightedAnDE(rule="mutual_info"),
    RuleWeightedAnDE(rule="kl", mean="geometric"),
    RuleWeightedAnDE(rule="compression", average="posterior"),
]

ESTIMATORS = [_few_iterations(Estimator()) for _, Estimator in all_estimators()]
ESTIMATORS += [_few_iterations(estimator) for estimator in VARIANTS]


@parametrize_with_checks(ESTIMATORS)
def test_sklearn_compatible_estimator(estimator, check):
    check(estimator)
