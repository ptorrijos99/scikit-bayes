"""
=====================================================
Published ways of weighting the components
=====================================================

:class:`skbn.AnDE` gives the same weight to every component. Several models
of the literature weight them with a rule on the training data instead, and
:class:`skbn.RuleWeightedAnDE` has them as combinations of two parameters,
``rule`` and ``average``:

-   MAPLMG and MAPLMD (Cerquides and López de Mántaras, 2005) are the mixtures
    of maximum posterior probability, of the joint probabilities and of the
    posteriors of the components.
-   WAODE (Jiang and Zhang, 2006) weights a component by the mutual
    information of its super-parent and the class.
-   AVWAODE-KL (Yu et al., 2017) has a weight for every value of the
    super-parent: how much that value changes the distribution of the class.
-   COMP-AODE (Corani and Antonucci, 2014) weights a component by how much it
    compresses the classes of the training data.

:class:`skbn.WeightedAnDE` learns the weights by maximising the conditional
log-likelihood with a penalty, and is the reference.

The data have ten categorical attributes. The class depends on :math:`x_0`,
on two more attributes whose values have to be read next to that of
:math:`x_0`, and, weakly, on :math:`x_3`; the other six are noise. The
component of :math:`x_0` is thus the one that holds the structure.

Each row of the figure is a model, and each cell the percentage of the weight
that it gives to one component, with 1,000 training samples and averaged over
five datasets. The last column is the test log loss. For AVWAODE-KL the weight
of a component is the mean over the values of its super-parent.

AnDE spends 60% of the weight on the noise and has the largest loss. The two
mixtures and WeightedAnDE give about nine tenths or more to :math:`x_0`, since
they choose the weights by how well the weighted ensemble predicts the class,
and they are the best and nearly tie. WAODE and AVWAODE-KL, which look at each
super-parent on its own, give it more than half. They also miss :math:`x_2`,
which says nothing about the class by itself. COMP-AODE stays the closest to
equal weights, with a third of the weight on the noise, and gains the least in
log loss.
"""

# Author: The scikit-bayes Developers
# SPDX-License-Identifier: BSD-3-Clause

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, log_loss

from skbn import AnDE, RuleWeightedAnDE, WeightedAnDE

models = {
    "AnDE": AnDE(),
    "MAPLMG": RuleWeightedAnDE(rule="map"),
    "MAPLMD": RuleWeightedAnDE(rule="map", average="posterior"),
    "WAODE": RuleWeightedAnDE(rule="mutual_info"),
    "AVWAODE-KL": RuleWeightedAnDE(rule="kl"),
    "COMP-AODE": RuleWeightedAnDE(rule="compression", average="posterior"),
    "WeightedAnDE": WeightedAnDE(),
}


def make_data(n_samples, rng):
    """Four attributes with information on the class and six of noise."""
    y = rng.integers(0, 2, n_samples)
    X = rng.integers(0, 4, (n_samples, 10))

    def replace(column, share, values):
        chosen = rng.random(n_samples) < share
        X[chosen, column] = values[chosen]

    replace(0, 0.35, 2 * y + rng.integers(0, 2, n_samples))
    replace(1, 0.75, (X[:, 0] + y) % 4)
    replace(2, 0.75, (X[:, 0] + 2 * y) % 4)
    replace(3, 0.2, 2 * y + rng.integers(0, 2, n_samples))
    return X, y


losses = {name: [] for name in models}
accuracies = {name: [] for name in models}
shares = {name: [] for name in models}
for seed in range(5):
    rng = np.random.default_rng(seed)
    X_train, y_train = make_data(1000, rng)
    X_test, y_test = make_data(5000, rng)
    for name, model in models.items():
        proba = model.fit(X_train, y_train).predict_proba(X_test)
        losses[name].append(log_loss(y_test, proba))
        accuracies[name].append(accuracy_score(y_test, proba.argmax(axis=1)))
        if name == "AnDE":
            weights = np.ones(10)
        else:  # One weight per component, or one per value with AVWAODE-KL
            weights = np.array([w.mean() for w in model.component_weights_])
        shares[name].append(weights / weights.sum())

for name in models:
    loss, accuracy = np.mean(losses[name]), np.mean(accuracies[name])
    print(f"{name:12s} log loss {loss:.3f}   accuracy {accuracy:.3f}")

names = list(models)
table = np.array([100 * np.mean(shares[name], axis=0) for name in names])
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.imshow(table, cmap="Blues", vmin=0, vmax=100, aspect="auto")
for (row, column), share in np.ndenumerate(table):
    color = "white" if share > 50 else "#1A1A1A"
    ax.text(column, row, f"{share:.0f}", ha="center", va="center", color=color)
for row, name in enumerate(names):
    ax.text(10.1, row, f"{np.mean(losses[name]):.2f}", ha="center", va="center")
ax.axvline(3.5, color="#1A1A1A", lw=1.5)
for x, text in ((1.5, "Informative"), (6.5, "Noise"), (10.1, "Log loss")):
    ax.text(x, -0.7, text, ha="center")
ax.set_xticks(range(10), [f"$x_{j}$" for j in range(10)])
ax.set_yticks(range(len(names)), names)
ax.set_xlabel("Weight of the component of each super-parent (%)")
ax.grid(False)
plt.show()
