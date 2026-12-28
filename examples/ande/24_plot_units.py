"""
=====================================================
Units of the continuous attributes
=====================================================

Writing a length in metres or in millimetres says nothing about the class, so
it should not change a prediction. In an ensemble of SPnDEs it can.

The figure shows two classes of simulated objects with a length and a width,
and the boundary that :class:`skbn.AnDE` learns between them. Each model is
trained twice on the same objects, with the length in metres and with the
length in millimetres. The width is always in centimetres.

On the left, ``continuous_parents="probability"``: the boundary moves with the
units, and the 11.5% of the objects that lie between the two lines change
class. On the right, ``continuous_parents="density"``, the default: the two
boundaries are the same line.

The reason is in how the components are added. Each one multiplies the
probability of its super-parent by the conditionals of the other attributes,
and the conditional of a continuous attribute is a density, which is 1000
times smaller in millimetres than in metres. With ``"probability"`` only the
component where the length is a child changes, so the units decide which of
the two components weighs more. With ``"density"`` the probability of the bin
of the super-parent is divided by the width of the bin. Every component is
then a density of all the attributes, and they all change by the same factor.

Adding a probability times densities is also the rule of HAODE (Flores et
al., 2009, Eq. 9), which takes the cut-points of the super-parents from MDL
instead of the quantiles used here. The data were chosen to make the effect
visible, and its size depends on them and on the cut-points: with
``strategy="mdlp"`` 2% of these objects change class.
"""

# Author: The scikit-bayes Developers
# SPDX-License-Identifier: BSD-3-Clause

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from sklearn.datasets import make_moons

from skbn import AnDE

X, y = make_moons(400, noise=0.2, random_state=0)
X += [2, 1.5]  # A length and a width, in centimetres
length, width = np.meshgrid(np.linspace(0.4, 4.6, 400), np.linspace(0.4, 3.2, 400))
grid = np.column_stack([length.ravel(), width.ravel()])

# Label: what multiplies the length, and the style of the boundary
units = {
    "Metres": (0.01, dict(colors="#1A1A1A", linewidths=4)),
    "Millimetres": (10, dict(colors="#D55E00", linewidths=2, linestyles="--")),
}
titles = {
    "probability": "Probability of the bin",
    "density": "Density of the bin (default)",
}

fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
for ax, (option, title) in zip(axes, titles.items()):
    for label, color in enumerate(("#0072B2", "#E69F00")):
        ax.scatter(*X[y == label].T, s=16, color=color, alpha=0.55, lw=0)
    predictions = []
    for factor, style in units.values():
        scale = [factor, 1]
        model = AnDE(continuous_parents=option).fit(X * scale, y)
        proba = model.predict_proba(grid * scale)[:, 1].reshape(length.shape)
        ax.contour(length, width, proba, levels=[0.5], **style)
        predictions.append(model.predict(X * scale))
    changed = np.mean(predictions[0] != predictions[1])
    print(f"{option:12s} objects that change class: {changed:.1%}")
    ax.set_title(title)
    ax.set_xlabel("Length (cm)")
axes[0].set_ylabel("Width (cm)")
handles = [
    Line2D([], [], color="#1A1A1A", lw=4),
    Line2D([], [], color="#D55E00", lw=2, ls="--"),
    Line2D([], [], color="#0072B2", marker="o", ls="", alpha=0.55),
    Line2D([], [], color="#E69F00", marker="o", ls="", alpha=0.55),
]
fig.legend(
    handles,
    ["Trained in metres", "Trained in millimetres", "Class 0", "Class 1"],
    loc="outside lower center",
    ncols=4,
)
plt.show()
