# Prior Work and Related Software

`scikit-bayes` implements semi-naive Bayesian network classifiers behind the scikit-learn estimator interface. This document lists the software that implements the same family of models and what `scikit-bayes` adds to it. The software itself has not been the main content of an earlier peer-reviewed paper; it was the single implementation used in the comparative study of the AnDE family by Torrijos, Gámez and Puerta and described in Chapter 7 of the PhD thesis of P. Torrijos (Universidad de Castilla-La Mancha, 2026).

## Related implementations

| Implementation | Language and API | Models | Continuous attributes | Discriminative parameters |
|---|---|---|---|---|
| Weka, with its AnDE package (Webb et al.) | Java, Weka | A1DE, A2DE, TAN | Discretised beforehand | No |
| ALR and AnDE code (Zaidi et al., 2016) | Java on Weka | AnJE and ALR (orders 0 to 2), and AnDE up to order 2 in a separate repository | Discretised beforehand | ALR |
| bnclassify (Mihaljević et al., 2018) | R | NB, TAN (Chow-Liu and hill climbing), FSSJ, BSEJ, KDB, AODE (order 1) | Discretised beforehand | AWNB, WANBIA, MANB for Naive Bayes |
| BayesNet (Montañana) | C++17 with libtorch, own API | TAN, KDB, SPODE, SPnDE, AODE, A2DE, boosted AODE and A2DE, variants with local discretisation | Discretised, globally or locally (MDLP) | No (boosting reweights instances and models) |
| endgame-ml (Hamilton) | Python, scikit-learn style | Naive Bayes, TAN, KDB, ensembles of KDB | Discretised internally | No |
| bayesclass (Montañana) | Python on pgmpy, inactive since 2023 | TAN, KDB, SPODE, AODE, BoostAODE | Discretised beforehand or locally | No |
| pgmpy (Ankan and Textor, 2024) | Python, own API | Naive Bayes, TAN structure search | Discrete | No |
| pyAgrum, `BNClassifier` (Ducamp et al., 2020) | Python on the C++ library aGrUM, scikit-learn style | Naive Bayes, TAN, Chow-Liu tree and general structure search (MIIC, greedy hill climbing, tabu) | Discretised internally | No |
| bnlearn (Scutari, 2010) | R | Naive Bayes, TAN | Discretised beforehand | No |
| pomegranate (Schreiber, 2018) | Python on PyTorch, scikit-learn style | Bayes classifier over its probability distributions | Kept continuous | No |
| scikit-learn | Python | Naive Bayes, one attribute type per model (Gaussian, categorical, Bernoulli, multinomial) | Gaussian, in a model of its own | No |
| mixed-naive-bayes | Python, scikit-learn style | Naive Bayes with Gaussian and categorical attributes | Gaussian | No |

## What `scikit-bayes` adds

1. **The whole AnDE family in one place.** AnDE at any order, with arithmetic or geometric pooling, the n-join estimators (AnJE), and the hybrid generative-discriminative models: ALR and `WeightedAnDE`, with weights per component or per factor at four granularities, fitted jointly or one component at a time. `RuleWeightedAnDE` adds five published rules for the weights of the components (MAPLMG, MAPLMD, WAODE, AVWAODE-KL and COMP-AODE). To our knowledge no other library with the scikit-learn interface provides AnDE beyond order 1, and none in Python provides the hybrid models; A2DE is otherwise available in Weka (Java), in BayesNet (C++) and in the Java code of Zaidi et al., which is also the one with ALR.
2. **Mixed data without a discretisation step.** Every component is a Naive Bayes model on an augmented class, so continuous children keep Gaussian conditionals at any order and only the super-parents are discretised. The bins of the super-parents enter as densities, so the predictions do not depend on the units of the attributes. The supervised MDL and decision-tree discretisers are available as transformers for those who prefer to discretise everything.
3. **The scikit-learn interface.** Every estimator passes `sklearn.utils.estimator_checks.check_estimator`, supports `sample_weight` and missing values (`NaN`, `None`, `pd.NA`) natively, and works inside `Pipeline`, `GridSearchCV` and the rest of the ecosystem. The only dependencies are NumPy, SciPy, Numba and scikit-learn (with joblib and threadpoolctl, which scikit-learn already requires).
4. **TAN, KDB and WeightedNB on the same footing.** All reuse the same estimators and the same handling of mixed data, missing values and unseen categories, so Naive Bayes, the structured models and the ensembles (and their weighted counterparts) can be compared under one implementation.

## What it leaves to other software

`scikit-bayes` is a library of semi-naive classifiers, not a general Bayesian network toolkit. Structure search beyond the tree of TAN and the parents of KDB, inference in arbitrary networks and causal analysis are the ground of pyAgrum and pgmpy. BayesNet offers boosting and local discretisation, which `scikit-bayes` does not implement.

## A note on the name

The import name of `scikit-bayes` is `skbn`. pyAgrum has a submodule of the same name, `pyagrum.skbn`, which holds its `BNClassifier` and is often imported as `import pyagrum.skbn as skbn`. The two do not clash, since one is a top-level package and the other a submodule, but the same alias can name either in a script that uses both.
