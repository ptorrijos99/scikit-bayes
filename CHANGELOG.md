# Changelog

All notable changes to scikit-bayes are listed here. The project follows [semantic versioning](https://semver.org/).

## 1.6.1 (2026-12-28)

The weights and the predictions are those of 1.6.0, except in the cases listed under Fixed.

### Fixed

- `WeightedAnDE` with factor weights, `average="posterior"` and `alpha=0` could raise `ZeroDivisionError`, depending on which model had been used first after installing. Every kernel now follows the rules of NumPy for a division by zero.
- `WeightedAnDE` with `alpha=0` did not learn its weights in most configurations, without a warning, when a value of a super-parent lacked some class. It now learns them, and an objective that is not finite gives a `ConvergenceWarning`.
- The predictions no longer depend on the units when they make the range of an attribute tiny. The cut-points at `1e-8` or less from one another were merged whatever that range was. The limit is now relative to it, for the models with `strategy="quantile"`, `"kmeans"` or `"uniform"`.
- `RuleWeightedAnDE(rule="compression")` lost its weights when all the samples of a class had `sample_weight` 0.
- `AnDE` asks for a new fit when `mean` is changed after `fit` on discrete data, where it ignored the change.
- The models pickled with 1.5.1 can be cloned.

### Performance

- `WeightedAnDE` and `GaussianALR` lay out the factor weights from the distinct factors of the training data, where they went through those of every sample. On large data that step was slow and took most of the memory: with `weight_level=2`, KDD Cup 09 Upselling (40 000 samples and 230 attributes) takes less than 6 GB in all. The fits that 1.6.0 made slower than 1.5.1 are now as fast or faster: on Gas Drift (11 128 samples, 128 continuous attributes and 6 classes) five iterations of `GaussianALR` take 28 s instead of the 78 of 1.5.1, and 0.5 GB instead of 9.6.
- `WeightedAnDE` with `modular=True` and component weights took up to 1.4 times longer in 1.6.0 than in 1.5.1, and now takes between 0.65 and 0.8 times as long.
- `python -m skbn` compiles the kernels in up to five processes, in less than half the time (from about three minutes to between 60 and 90 s on the same laptop), and covers those that were left out: the ones that train on large data, `WeightedAnDE` with factor weights, and `AnDE` and `AnJE` with missing values. The first fit after it no longer compiles anything with the default parameters.
- The models with missing values use the kernels compiled for data without them, instead of compiling them again (about 20 s the first time with `AnDE`), and their codes take half the memory.

### Documentation

- The text of two examples, the comparison on continuous data and the granularity of the weights, still discussed the results of 1.5.1. It now matches the figures and the tables that 1.6.0 gives.
- New examples on the units of the continuous attributes and on the rules of `RuleWeightedAnDE`. The section of the user guide on units is next to the models it is about.
- The times of the first use of a model are measured again, and the user guide gives the right range for the effect of the root of TAN.
- `RuleWeightedAnDE` says which of the published models smooth their estimates in another way.
- The article on the library, [arXiv:2612.35475](https://arxiv.org/abs/2612.35475), is the one to cite, in the README, the documentation and `CITATION.cff`.

## 1.6.0 (2026-12-28)

The predictions of `AnDE` and `WeightedAnDE` with continuous attributes no longer depend on their units, and `AnDE` on discrete attributes trains and predicts faster. `RuleWeightedAnDE` adds five published ways of weighting the components: MAPLMG, MAPLMD, WAODE, AVWAODE-KL and COMP-AODE. The other models are those of 1.5.1.

### Changed

- `AnDE` and `WeightedAnDE` with Gaussian children divide the probability of the bin of a continuous super-parent by its width. The other attributes of the component add densities, so without the division the weight of each component in the arithmetic mean depended on the units of the data. The predictions no longer depend on them, and change with respect to 1.5.1 when there are continuous attributes. The variances of the Gaussian children are smoothed with a fraction of the variance of each attribute, instead of the largest one. `continuous_parents="probability"` keeps the model of HAODE and the predictions of 1.5.1.

### Added

- `RuleWeightedAnDE`: AnDE with one weight per component, or per component and parent value, set by a rule on the training data. `rule` is `"map"`, `"mutual_info"`, `"kl"` or `"compression"`, and with `average` it gives MAPLMG and MAPLMD (Cerquides and López de Mántaras, 2005), WAODE (Jiang and Zhang, 2006), AVWAODE-KL (Yu et al., 2017) and COMP-AODE (Corani and Antonucci, 2014). It takes any order, mixed attributes, missing values and `sample_weight`. `rule="map"` evaluates every training sample with the components fitted without it, and keeps 8 bytes per sample and component whatever the number of classes.
- `average` in `AnDE`: `"joint"` (the default, the model of previous versions) or `"posterior"`, which averages the posteriors of the components instead of their joints.
- `continuous_parents`, `"density"` (the default) or `"probability"`, in `AnDE` and `WeightedAnDE`.
- `python -m skbn` also compiles the kernels of `AnDE` on discrete attributes.

### Performance

- `AnDE` on discrete attributes (categorical, binary or discretized) keeps one table of counts per pair of attributes, or per triple with `n_dependence=2`, where each component had its own, and multiplies the smoothed counts instead of adding their logarithms. The idea of a single table is that of the `XA2DE` engine of BayesNet and of the AnDE of Weka. On synthetic data with 60 000 samples, 30 attributes and 5 classes (median of five runs in one thread) `n_dependence=2` fits 2 times faster (0.50 to 0.25 s) and predicts 1.2 times (9.2 to 7.6 s), and the process takes 275 MB instead of 410; with `n_dependence=1` both are between 1.2 and 1.4 times faster. The gain in prediction is larger with many classes: 8.8 times with the 26 of Letter Recognition (3.5 to 0.4 s). The predictions are the same (to rounding). It applies without missing values or `sample_weight` in training, with `alpha` above 0 and the arithmetic mean, and when the tables take less memory than those of the components.
- `WeightedAnDE` with component weights splits the samples to predict by the size of its scores, one per component. The size was that of the factor weights, so with `n_dependence=2` and many attributes the chunks had a few samples each and repeated a cost that is fixed per chunk. The index of the parent values of every component is also computed at once. Predicting 200 samples of 60 attributes takes 0.13 s instead of 2.2 in one thread, with the same results.
- `WeightedAnDE` and `GaussianALR` no longer hold every factor of every training sample while they learn the weights, unless the training data are small. With factor weights each distinct factor is stored once. On KDD Cup 09 Upselling, discretized (40 000 samples, 230 attributes with 64 000 values in all), the process takes 4.4 GB with `weight_level=1`, where those factors alone took 34. In exchange, those fits take between 1.2 and 1.7 times longer. When the factors take less than 128 MB they are still held, and the time is the same. With component weights and the arithmetic mean, the scores are kept in single precision and only for the classes that are needed, so the weights change by about the tolerance of their optimization. The other weights are the same (to rounding).
- `WeightedAnDE` with component weights that do not depend on the class and `average="posterior"` skips the optimization: those weights cancel, and the model is the generative one.
- `AnDE` on discrete attributes with `n_dependence=1` also uses the table of pairs when it is large but takes less memory than the tables of the components. On Isolet, discretized (6 237 samples, 617 attributes and 26 classes), the process takes 0.6 GB instead of 1.2, and predicts 1.4 times faster. When the attributes have many values, the estimates of more of the states with few samples are computed on demand.
- `AnDE` and `WeightedAnDE` count the continuous attributes sample by sample instead of attribute by attribute. On Isolet with its continuous attributes `AnDE` fits in 11 s instead of 34, with the same results.

## 1.5.1 (2026-12-22)

Fixes wrong results, most of them with missing values in the training data, and prediction takes less time and memory in most models. Two kinds of models fitted with 1.5.0 on data with missing values should be fitted again: `KDB` and `TAN` (and their weighted versions), and `WeightedAnDE` with modular factor weights. Outside the cases listed under Changed and Fixed the predictions are those of 1.5.0 (to rounding), and models pickled with 1.5.0 still load and predict.

### Changed

- `MixedNB` clamps every zero probability to a very low log-likelihood, as the other models do, instead of the sum of the attributes. It only matters with `alpha=0`: when all the classes give a sample probability zero, the one with the fewest impossible attributes wins, where the posterior used to be uniform or undefined.
- `MDLPDiscretizer` and `DecisionTreeDiscretizer` send a missing value to the interval of the median also when the attribute had none in training. It fell in the last interval, as if it were a large value. `imputers_` has an imputer for every attribute, and its median takes `sample_weight` into account.
- `AnJE` and `ALR` reject an attribute declared with two types, as the other models do.

### Performance

Median of five runs of each version, alternated on the same machine with one thread unless said otherwise, on synthetic data: 60 000 samples, 30 attributes and 5 classes unless another size is given.

- Prediction with `AnDE` is 2.2 times faster with continuous attributes (4.4 to 2.0 s) and 2.9 times with categorical ones (2.8 to 1.0 s). With `n_dependence=2` it goes from 45 to 18 s.
- Prediction with `GaussianAnJE` is 4.3 times faster (7.7 to 1.8 s), since it no longer computes every factor apart.
- Prediction with `TAN`, `KDB` and their weighted versions is between 1.5 and 2.9 times faster, and with `WeightedAnDE` and `GaussianALR` between 1.2 and 2 times.
- `MixedNB` predicts between 1.6 and 4 times faster and no longer holds an array with every sample, class and attribute: with continuous attributes the memory it adds goes from 227 to 6 MB, and with 2 000 samples and 5 000 attributes it added 1.2 GB.
- The objective of the discriminative weights is evaluated in a single pass over the samples. `WeightedNB` fits 2 times faster (and with continuous attributes in 99 MB instead of 347), `WeightedTAN` and `WeightedKDB` 1.45 times. With 8 000 samples and 15 attributes `WeightedAnDE` fits 1.7 times faster with component weights, 1.3 with factor weights and 3 with modular factor weights (5.9 to 1.9 s for 20 iterations).
- `n_jobs` also applies to that objective, which ran in one thread, and the weights are the same whatever its value. With 8 threads the hybrid models fit between 2.5 and 6 times faster than 1.5.0 with as many. `ALR` already used them: it takes the same time, or less when its table is large (5.3 to 3.8 s with 1.4 million weights).
- Columns of strings are encoded faster: with 30 of them `MixedNB` fits 4.2 times faster (2.1 to 0.5 s) and predicts 3.3 times faster.
- The first use of a model after installing takes longer, since there is more code to compile: about 2 s for most, 9 s for `WeightedAnDE` (36 instead of 27 s) and 7 s for `ALR` with several threads (36 instead of 29 s).

### Fixed

- `KDB` and `TAN`, and their weighted versions, estimated some conditionals without the training rows where the first attribute was missing, although they do not depend on it: those of the attributes with fewer parents than `k` in `KDB` (all of them with `k=0`), and that of the root in `TAN` when it is not the first attribute. The estimates lost data, and were biased when the class or the attribute had to do with the first one being missing.
- `MixedNB` with `alpha=0` gave wrong posteriors when a Bernoulli attribute had probability zero or one in a class, and the prediction of a sample could depend on whether another sample of the batch had a missing value.
- `WeightedAnDE(weight_scope="factor", modular=True)` read and wrote outside its arrays when the training data had missing values: the weight that the missing cells share was not among those of the component being fitted. The fit ended in a `ZeroDivisionError` or in meaningless weights. Models of this kind fitted with 1.5.0 on data with missing values should be fitted again; those fitted on complete data are not affected.
- `WeightedAnDE` with factor weights and `alpha=0` could end in a `ZeroDivisionError`.
- The weights of `ALR` changed with `n_jobs`, and with several threads could change from one run to the next. The differences were of rounding, but without a penalty (the default) the optimizer amplifies them, up to several hundredths of probability on small data. They are now the same to the last bit.
- `WeightedAnDE.weight_table()` failed for all the components together with `n_dependence=2` or more: with `as_frame=True`, or when a component had no weights.
- `MDLPDiscretizer` and `DecisionTreeDiscretizer` failed when an attribute had no observed value in training. It now has a single interval.
- `strategy="kmeans"` failed when an attribute had fewer observed values than `n_bins`.
- The posteriors of samples very far from the training data add up to one. When all the class scores were near the clamped zero, the normalisation lost all but six decimals.
- `alpha=0` and values whose square overflows no longer give NumPy warnings at prediction.

### Documentation

- The documentation of `TAN` says that the predictions depend on `root` (and so, by default, on which column comes first).

## 1.5.0 (2026-11-27)

A new model, `WeightedNB`, and every classifier now takes missing values and `sample_weight` without a pipeline around it. On complete data without weights the predictions are those of 1.4.0 (to rounding), and models pickled with 1.4.0 still load and predict.

### New

- `WeightedNB`: weighted Mixed Naive Bayes with discriminative exponent weights learned by maximising the conditional log-likelihood with L-BFGS-B (WANBIA-C at `weight_level=1`, weighted CCBN on Naive Bayes at `weight_level=2` and `weight_level=3`). Exposes `prior_weights_`, `feature_weights_` and `weight_table(feature)`.
- Native missing-value support (`NaN`, `None`, `pd.NA`) across all classifiers in both `fit` and `predict`. Parameters are estimated from available cases during training, missing child attributes are marginalised out at prediction time, and missing parents fall back to the same path as unseen categories.
- `sample_weight` support in `fit(X, y, sample_weight=...)` across every classifier and discretizer (`MDLPDiscretizer` and `DecisionTreeDiscretizer`), propagating weights through counts, Gaussian moments, discretization, mutual information and discriminative log-likelihood optimization. Zero-weight rows are ignored.
- Homogeneous inspection across model families:
  - `MixedNB` (and `WeightedNB`) now expose `edges_`, `to_dot()` and `conditional_table(feature)`.
  - `WeightedAnDE` (and `GaussianALR`) now expose `component_weights_` and `weight_table(component=None, feature=None, as_frame=False)`.
  - `AnJE` (and `ALR`) now expose `cut_points_`, and `ALR` exposes `prior_weights_` and `weight_table(join=None, as_frame=False)`.

### Changed

- A missing value in a column of labels no longer raises an error asking for imputation: it is treated as any other missing value.
- Updated package development status classifier to `Production/Stable`, aligned copyright years and authors across metadata, and kept the version-independent Zenodo concept DOI in `CITATION.cff`, `README.md` and `doc/citing.rst`.

## 1.4.0 (2026-11-12)

Two new models, `WeightedTAN` and `WeightedKDB`, every classifier takes columns of labels without an encoder, and the networks show their structure and tables. `WeightedAnDE` now runs its optimizer to convergence by default, so its weights and predictions change; the other models change their predictions only in the cases listed under Changed and Fixed. Models pickled with an earlier version must be fitted again.

### New

- Every classifier takes columns of labels: pandas `category` columns and columns of strings, in a DataFrame or in a NumPy object or string array. They are categorical whatever their values (they can be declared Bernoulli, not Gaussian), coded by their sorted training labels, and a label never seen in training is treated as any unseen category. `MixedNB.categories_` holds the labels. Such input used to fail with misleading errors, and a `category` column of integers with more than 20 values was typed as continuous. A missing value in a column of labels raises an error that says so and suggests imputation. Numeric input is validated as before, at the same cost.
- `WeightedTAN` and `WeightedKDB`: the weighted CCBN of Zaidi et al. (2017) on the structure and the conditionals of TAN and KDB. Exponent weights on the class prior and on every conditional are learned by maximising the conditional log-likelihood with L-BFGS-B, starting at and regularized towards the generative model (`l2_reg`). `weight_level` from 1 to 4 has the meaning it has for the factor weights of `WeightedAnDE`, and 4, one weight per parameter, is the default. With every weight at 1 they predict exactly as `TAN` and `KDB`, and `WeightedKDB(k=0)` fits the same weights as `WeightedAnDE(n_dependence=0, weight_scope="factor", mean="geometric")` when `var_prior_weight=0`. They reuse the compiled objective of `WeightedAnDE`; on 60 000 samples, 24 attributes and 3 classes, 20 iterations take 1.6 s and 0.1 GB over the generative fit.
- `python -m skbn` checks the installation: it prints the versions, fits and evaluates every model once on the iris data, which compiles and caches all the kernels, and verifies the results. `skbn.check_installation()` does the same from Python and `skbn.show_versions()` prints the versions alone, for bug reports. The README and the installation page now say how long the first use of a model takes and why.
- `TAN`, `KDB` and their weighted versions have `edges_`, the arcs between attributes as `(parent, child)` pairs in one form for both models, and `to_dot()`, the network in the DOT language of Graphviz, which `networkx` and `pydot` also read.
- `conditional_table(feature)` on `TAN`, `KDB` and their weighted versions: the conditional distribution of an attribute as the network holds it, with a row per class and state of its parents seen in training, named by the labels or categories of the data, and the probability of every value of the attribute, or the mean and the variance of its Gaussian. `weight_table(feature)` on the weighted versions does the same for the weights, whose rows had no names: which value of the attribute, which state of its parents and which class each weight belongs to. Both take the attribute by index or by name and return arrays, or a pandas DataFrame with `as_frame=True`.
- `cut_points_` on the AnDE family, `TAN` and `KDB`: the cut-points of the continuous attributes the model bins, which the tables refer to by the index of the bin.
- `feature_types_` on the AnDE family, `TAN` and `KDB`: the attributes of each type the model uses, which were only reachable through `backoff_`.
- `WeightedTAN` and `WeightedKDB` have `prior_weights_` and `feature_weights_`, the learned weights of the class prior and of every attribute. `learned_weights_` is a flat vector without the weights of the attributes the model ignores, so it could not be read by column.
- `MDLPDiscretizer` and `DecisionTreeDiscretizer` have `get_feature_names_out` and support `set_output(transform="pandas")`.
- Docstring examples for `AnDE`, `WeightedAnDE`, `AnJE`, `ALR`, `GaussianAnJE` and `GaussianALR`.
- `continuous_children="discretized"` in `AnDE`, `TAN`, `KDB` and their weighted versions: every continuous attribute is replaced by its bin as a child too, not only as a parent, which is the AODE, TAN and KDB of the original works, on discretized data. It gives the model that a discretizer in a pipeline gives (to 1e-12), without the pipeline or the declaration of types, and it leaves the columns of labels alone, which a discretizer cannot take. The default keeps the Gaussian children. On the wine and breast cancer data the MDL intervals halve the log loss of `AnDE` (0.140 to 0.077 and 0.376 to 0.190); on iris the Gaussians do better.
- `strategy="mdlp"` in every model that discretizes (`AnDE`, `WeightedAnDE`, `AnJE`, `ALR`, `GaussianAnJE`, `GaussianALR`, `TAN`, `KDB`): the continuous attributes are cut with the entropy discretization of Fayyad and Irani instead of `KBinsDiscretizer`, wherever the model discretizes them (every continuous attribute in `AnJE` and `ALR`; the super-parents and the structure in the others, whose continuous children stay Gaussian). It needs no pipeline and no declaration of types, and reproduces the discretization of the AnDE, ALR and TAN papers.

### Changed

- `AnJE` and `ALR`: a value never seen in training no longer falls in an empty cell of the n-joins that contain it; those joins are left out for that sample, as the other models leave out the attribute. The estimate of an empty cell, `(m / |X_alpha|) / (#y + m)`, depends on the class only through its size, so it multiplied the posterior by the inverse of the class counts: once in `AnJE`, which cancelled the class prior, and once per join in `ALR`. Predictions change only for samples with unseen values.
- `MDLPDiscretizer(max_bins=...)` keeps the cuts that remove the most class entropy. It used to keep the first ones its depth-first search reached, which could all lie at one end of the range. Without `max_bins` the cut-points are the same.
- `WeightedAnDE` (and the new `WeightedTAN` and `WeightedKDB`) run L-BFGS-B for up to 1 000 iterations by default instead of 100. With the default penalty the optimizer needs up to 300 on the data we tried (175 on the breast cancer data, 182 on nursery, 255 to 300 on a table of 60 000 samples), so the old limit stopped it early and warned on ordinary data. Fits that used to stop at 100 iterations now run until they converge: their weights change and they take longer. `max_iter=100` gives the previous behaviour. The default penalty stays at 1: across thirteen datasets it has the best mean rank in cross-validated log loss for `WeightedAnDE` and `WeightedTAN`, and is level with 0.1 for `WeightedKDB`.
- `WeightedAnDE` (and `WeightedTAN` and `WeightedKDB`) stop L-BFGS-B at a relative reduction of the objective of `tol=1e-6` by default, instead of SciPy's 2e-9. On eight datasets the held-out log loss is the same to four decimals and the optimizer takes 35 to 60% fewer iterations (110 instead of 264 for `WeightedTAN` on 60 000 samples). The fitted weights differ from the earlier ones in their last decimals, and the predicted log-probabilities by less than half a percent; `tol=None` gives SciPy's tolerances back. `ALR` and `GaussianALR` keep the tolerance of the code of their paper.
- `GaussianALR` no longer shows the settings it fixes (`mean`, `average`, `weight_scope`, `weight_level`, `modular`) as public attributes; its parameters are the same.
- `MixedNB.predict` validates its input once, and no longer warns that a DataFrame with the right column names has no feature names.
- The source is reorganised without any change of behaviour. The compiled kernels are a package of modules by subject (`skbn/_kernels/`) instead of one file of 2 500 lines; the bases of the AnDE family and of TAN and KDB are in `skbn/_spnde.py` and `skbn/_augmented.py`, and what the models share is in `skbn/_core.py`, so that no model imports the private names of another. The public import paths are the same.
- The fitted tables of the AnDE family, of TAN and of KDB are named tuples that the compiled kernels read by field, instead of tuples of some forty arrays passed by position. Models pickled with an earlier version hold the plain tuples and have to be fitted again.
- Invalid parameters are rejected by the parameter validation of scikit-learn only. `ALR(alpha=0)` and `GaussianALR(alpha=0)` raise its `InvalidParameterError`, which is still a `ValueError`.
- `skbn.utils`, the estimator discovery of the project template, is removed; only the tests used it.
- `threadpoolctl`, which scikit-learn already requires, is a declared dependency.
- The models no longer let through the warning of `KBinsDiscretizer` about bins that are too narrow, which named the wrong attribute; the number of bins left is in the fitted model as before.

### Fixed

- `TAN` and `KDB` choose their structure the same way on every platform when two edges tie. Attributes that are copies or relabellings of each other have the same mutual information in exact arithmetic, but the sums gave values one ulp apart and the tree followed the rounding instead of the documented rule (the first parent to reach the best weight is kept). Weights closer than 1e-10 of the largest one are now tied. Found by comparing with Weka and pgmpy.
- Reading the scikit-learn version no longer fails on pre-releases and development versions (1.7rc1, 1.8.dev0).
- The user guide said that the codes of a discretizer in a pipeline are typed as categorical. With more than 20 intervals, which `MDLPDiscretizer` produces on large samples, they are typed as continuous and discretized again unless declared in `categorical_features`. The guide now says so and recommends `strategy="mdlp"`.
- The docstring of `ALR` said that `w = 1` is the `AnJE`; it is the unaveraged product of the n-joins, as the user guide states.

### Documentation and project

- Tests against the frozen outputs of independent software, with the generator in `tools/reference/`. On discretized iris, wine and breast cancer and a synthetic table, the posteriors agree to 1e-13 with those of Weka 3.8.6 for Naive Bayes, TAN (`BayesNet` with the entropy score and `SimpleEstimator`) and AODE, once the options are matched and Weka's smoothed class prior replaces the maximum-likelihood one; the TAN trees are those of Weka and pgmpy 1.1.2, and the edges pyAgrum 3.3.2 keeps are among them; the cut-points of `MDLPDiscretizer` are those of Weka's supervised `Discretize` on iris, wine, breast cancer and digits.
- A tutorial opens the example gallery, linked from the navigation, the home page and the quick start. It follows the Car Evaluation data, a table of labels fitted without an encoder, from Naive Bayes to the networks and their weighted versions next to encoded scikit-learn baselines, a grid search, the learned structure against the known hierarchy of the decision model behind the data, the weights and the test set. The weighted models beat logistic regression and the random forest there; gradient boosting stays ahead, at ten to twenty times the fitting time. A second example does the same on the breast cancer measurements, a table of continuous attributes, where logistic regression wins and discretizing the children halves the log loss of AODE.
- The example on the scope of the weights uses the default penalty. It used a penalty of 0.001, under which the weights of the factors do not converge in thousands of iterations, and its figure showed where the old limit of 100 iterations happened to stop them: left to run, those models get worse (a log loss of 0.17 instead of 0.15 with 10 000 samples), and with few samples they overfitted badly (0.81 with 500). With the default penalty they converge, they are never far from AnDE, and they are the best models from 2 000 samples on (0.19 with 10 000).
- The user guide says what the penalty of `ALR` does and does not do on small samples, and what an unseen category does when the attribute is a parent.
- A gallery example on `WeightedTAN` and `WeightedKDB` with a duplicated Gaussian attribute: log loss by training size and weight level, the learned weights and the log-odds. The supervised-discretization example declares the codes of the discretizers as categorical and adds `strategy="mdlp"`, which gives the same model as the MDLP pipeline.
- New pages: installation, citing, and a section of the user guide on choosing a model; the changelog, the contributing guide and the comparison with related software are linked from the documentation.
- The licence is declared with an SPDX expression (PEP 639), so PyPI shows BSD-3-Clause; the four authors are listed and the development status is Beta.
- A code of conduct and a security policy. Pre-commit uses the linter versions of pixi, and CI lints once and uses one version of pixi.

### Performance

- Attribute types and categorical codes, for every model, with the same types, codes and predictions as before:
  - The types of the undeclared attributes come from one compiled pass over the rows, without sorting any attribute unless its type depends on how many values it has, which a continuous attribute never needs.
  - The means and variances of Naive Bayes are summed in a compiled pass, in the order `np.bincount` summed them, without the array of squared deviations.
  - Categorical attributes stored as floats, the usual case, are encoded in one compiled pass over the rows, as integer arrays already were, and so are the values to predict.
  - On 100 000 samples and 20 categorical attributes, `MixedNB` fits in 0.03 s instead of 0.17 s (scikit-learn's `CategoricalNB`: 0.11 s) and predicts 20 000 rows in 0.014 s instead of 0.033 s (`CategoricalNB`: 0.014 s); `TAN` fits in 0.16 s instead of 0.45 s and predicts in 0.05 s instead of 0.07 s. On 20 continuous attributes, `MixedNB` fits in 0.04 s instead of 0.17 s (`GaussianNB`: 0.04 s).
- Gaussian children: `log(2 pi var)` is computed once per table instead of at every evaluation, with the same operations in the same order, so `AnDE`, `WeightedAnDE`, `GaussianAnJE` and `GaussianALR` predict the same to the last bit. On 60 000 samples and 24 continuous attributes, A1DE predicts 20 000 rows in 0.35 s instead of 0.67 s and A2DE in 4.8 s instead of 6.8 s.
- `WeightedAnDE`, `GaussianALR`, `WeightedTAN` and `WeightedKDB` keep one weight index per term instead of one per term and class: the weights of the classes of a term are consecutive, so the index of class 0 is enough. The keys of the weights are collected, and looked up, once per term as well. The fitted weights and the predictions are the same to the last bit. `GaussianALR` on the digits data (1 437 samples, 64 attributes, 10 classes) fits in 42 s instead of 62 s, of which the layout of its 4.9 million weights takes 3 s instead of 25 s, and peaks at 1.8 GB instead of 2.1 GB; on 60 000 samples, 24 attributes and 3 classes the factor weights of `WeightedAnDE` peak at 1.39 GB instead of 1.56 GB and predict in 1.0 s instead of 1.5 s.
- `TAN` and `KDB` read the normaliser of their Gaussian children from a table as well; on continuous attributes they predict 5 to 10% faster, with the same results.
- The weighted models run L-BFGS-B with a single BLAS thread. Its vectors are too small for threads, which slowed it down (`ALR` fits about 20% faster with four) and made its sums, and so the last digits of the weights, depend on their number.

## 1.3.2 (2026-11-06)

`TAN` and `KDB` no longer run out of memory on attributes with thousands of values. The API is unchanged and every model predicts exactly as in 1.3.1.

### Performance

- `TAN` and `KDB` store the tables of attributes with very many values sparsely:
  - The conditional mutual information of a pair whose table would have more than four cells per training sample is summed over its non-empty cells only, in the order of the dense loop, so the values and the learned structure are the same.
  - A conditional table of that size keeps its non-empty cells and, for each parent state, the probability of an unseen value; prediction finds a cell by binary search.
  - The log-probability tables are built one factor at a time.
  - On KDD Cup 09 Upselling (attributes with up to 13 333 values; one fold, one CPU), TAN fits in 5.2 s instead of 101 s and peaks at 0.68 GB instead of 35 GB, and KDB with k=2 in 5.6 s instead of 124 s and 0.70 GB instead of 52 GB. Datasets of ordinary cardinality keep their times and memory.

### Documentation

- The discretizers have their API pages and a section of the user guide, and the docs show the released version instead of a development one.
- The gallery figures share one style, with a fixed colour per model, and the timed examples exclude the compilation of the kernels.
- New examples: AnJE against ALR with and without penalty as the sample grows, Gaussian children against discretized attributes, and AnJE after MDLP, tree and quantile discretization.
- The README, the user guide and the text of the examples are rewritten in plainer prose.

## 1.3.1 (2026-11-06)

A performance release: the API is unchanged and, on x86-64, every model predicts exactly as in 1.3.0. The times below are from one fold of the benchmark datasets on a laptop, comparing 1.3.0 and 1.3.1 in the same process.

### Performance

- `AnDE`:
  - Components whose parents differ only in constant attributes share their tables, so they are counted and scored once.
  - A1DE counts the children of each pair of attributes once, and A2DE those of each triple, instead of once per component.
  - Augmented states seen in at most 16 training rows keep those rows instead of a dense row of counts.
  - The training codes are kept in narrow integers, and the categorical attributes are encoded once per fit.
  - Prediction looks up the states of every class first and then reads each child once.
  - On Covertype, A1DE fits in 2.1 s instead of 8.4 s, predicts in 0.29 s instead of 9.2 s, and peaks at 0.70 GB instead of 1.26 GB. On Census, A2DE fits in 8.6 s instead of 36 s and predicts in 0.37 s instead of 8.9 s. A2DE on First-order theorem proving peaks at 0.63 GB instead of 2.5 GB, and A1DE predicts Bioresponse in 0.33 s instead of 290 s.
- `WeightedAnDE`: the objective and its gradient are Numba kernels for both means and both weight scopes, in place of sparse products and samples x classes x components arrays. The kernels add in the same order as NumPy and SciPy did. With the default settings it fits Nomao in 27 s instead of 159 s and Census in 79 s instead of 255 s, and predicts about 20 times faster.
- `AnJE` and `ALR`:
  - The n-joins are counted in one pass, and the prediction buffer is bounded.
  - The two-class ALR objective scores four samples at a time.
  - A2JE fits Covertype in 2.3 s instead of 9.4 s, and fits GINA in 3.7 s instead of 17 s using 0.41 GB instead of 1.26 GB. ALR fits about 3 times faster.
- `TAN` and `KDB` count the attribute pairs of the conditional mutual information as integers and fit about twice as fast (TAN on Covertype: 3.8 s instead of 7.6 s).
- Importing `skbn` no longer loads `sklearn.tree` and `sklearn.impute`, which only the discretizers use. The import now adds 5 MB to scikit-learn and Numba instead of 15 MB.

### Numerical note

The weighted models now compute in Numba arithmetic that 1.3.0 left to NumPy and SciPy, so a few platforms can show rounding-level differences:

- The arithmetic mean of `WeightedAnDE` reproduces the log-sum-exp of SciPy 1.15 and later. With an older SciPy, its fitted weights can differ from 1.3.0 by rounding, as 1.3.0 already differed between SciPy versions.
- On ARM processors, including Apple silicon, SciPy's sparse product fuses multiplications and additions and the kernels do not, so the geometric objective can differ in the last bit.

### Development

- The gradient tests compare directional derivatives along a few random directions instead of approximating every partial derivative.
- The scikit-learn API checks run with a few optimizer iterations.
- With these changes the test suite runs in about a minute, and the coverage job, which runs the kernels as Python, in about four.

## 1.3.0 (2026-11-04)

### New estimators

- `TAN`: Tree Augmented Naive Bayes, with a Chow-Liu tree on the conditional mutual information (contributed by Óscar Alcarria, #15).
- `KDB`: K-Dependence Bayesian classifier of Sahami (1996) (contributed by Óscar Alcarria, #16).
- `GaussianAnJE` and `GaussianALR`: AnJE and ALR built on the factors of the SPnDEs, so that continuous attributes keep Gaussian conditionals.
- `AnJE` and `ALR` now follow the definitions and training protocol of Zaidi et al. (2016), with the L-BFGS-B settings of their code (`factr = 1e7`, 5 corrections, no test on the projected gradient); `WeightedAnDE` gains weights per factor (`weight_scope="factor"`).

### Performance

- The SPnDEs of `AnDE`, `WeightedAnDE`, `GaussianAnJE` and `GaussianALR` are counted and evaluated by Numba kernels on flat tables that hold only the augmented states seen in training, instead of one `MixedNB` per component, and `AnDE` predicts without building the samples x classes x components tensor. The predictions do not change (beyond 1e-14); on Connect-4, A2DE fits 6 times and predicts 10 times faster.
- `AnJE` and `ALR` count and evaluate the n-joins with Numba kernels and a map from cells to table rows, instead of a matrix of cell keys and a sparse incidence matrix (4 GB for the folds of Covertype).
- `TAN` and `KDB` compute the conditional mutual information of every pair of attributes with a Numba kernel, which keeps the per-cell formula and its exact zeros, instead of a loop of NumPy calls per pair, and keep their conditionals in flat tables evaluated by a kernel instead of one `MixedNB` per attribute. Their cost was dominated by the d²/2 pairs: with 800 attributes TAN fits in 2.4 s instead of 30 s, and with 2,000 attributes and 125 samples (the shape of microarray data) in 4 s instead of 79 s.
- Categorical values that are integers in a small range are encoded with a lookup table instead of a sorted search, in every model.
- `n_jobs` sets the number of threads of the kernels; `AnJE`, `ALR`, `TAN` and `KDB` gain the parameter.
- The kernels are compiled without threads, and their parallel version only the first time a model runs with `n_jobs` other than 1. The compilation that the first use of a model pays after installing the package drops from 12-29 s to 4-15 s per model on a laptop; the compiled code is cached on disk. Large state grids are indexed with a radix sort instead of `np.unique`, whose compilation alone took 5 s.
- Numba is a new dependency.

### Changed behaviour

- Categorical attributes are label-encoded on the values seen in training, so their codes may be negative, sparse or non-integer. A categorical value never seen in training now contributes nothing to the prediction (the attribute is marginalised), instead of being read as the closest category of the training range.
- Bernoulli attributes are binarised at 0 only when their training values lie on both sides of 0, and at the midpoint of their range otherwise. Two-valued attributes such as {1, 2} or {0.3, 0.7} were binarised as constant before and lost all their information.
- Undeclared integer-valued attributes with more than 20 distinct values (ages, counts, amounts) are typed Gaussian instead of categorical.
- Parents and joins are encoded with the same attribute types as the children, so an attribute is continuous or discrete in the whole model.
- Declared Gaussian attributes with zero variance are ignored instead of making the posterior uniform.
- The feature-type parameters accept boolean masks.

### Fixes and quality

- Every estimator validates its parameters with scikit-learn's `_parameter_constraints`.
- The weighted models raise a single `ConvergenceWarning` when L-BFGS-B stops at `max_iter`.
- AnDE, TAN and KDB evaluate each component only at the augmented states of the classes when predicting, which cuts prediction time and memory.
- TAN and KDB raise a clear error when the parent states of an attribute exceed a 64-bit index.
- A brute-force reference implementation of AnDE checks the predictions of every order and pooling.
- The minimum supported versions are Python 3.10, scikit-learn 1.6 and Numba 0.58.1 (the earlier `scikit-learn>=1.4.2` requirement was wrong: the package needs 1.6). CI now also tests the minimum and the latest dependency versions.

## 1.2.1 (2026-10-13)

Release described in the PhD thesis of P. Torrijos: `MixedNB`, `AnDE`, `WeightedAnDE`, `AnJE`, `ALR`, `MDLPDiscretizer` and `DecisionTreeDiscretizer`.
