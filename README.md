# AutoPrognosis

AutoPrognosis is an AutoML system that optimizes ensembles of ML pipeline configurations for clinical prognostic modeling using Bayesian optimization.  Each pipeline comprises various algorithms such as
  - Imputation and data processing algorithms.
  - Feature processing algorithms.
  - Classification algorithms.
  - Calibration algorithms.

We also provide a post-hoc associative rule for explaining predictions to clinicians in an interpretable way. You can read about our methodolgy in this [ICML 2018 paper](https://proceedings.mlr.press/v80/alaa18b.html).

![Logo](https://github.com/ahmedmalaa/AutoPrognosis/blob/master/figures/AP.png)

While AutoPrognosis was originally developed to automate clinical prognostic modeling, it can be used like any AutoML system for general prediction tasks.

## Installation

To install AutoPrognosis, run these commands from the repository root. (We tested the examples with Python 3.12.) 

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[full]'
python examples/uci_ckd.py
```

## Limiting training time and memory

Pass a wall-clock budget in seconds to `fit`. Both limits are optional. Without
them the original search runs in the calling process for the configured number of rounds.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from autoprognosis import AutoPrognosisClassifier

X, y = load_breast_cancer(as_frame=True, return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=18)
model = AutoPrognosisClassifier(
    random_state=18, n_jobs=2, n_iter=20,
    predictors=("logistic", "random_forest", "extra_trees"),
    preprocessors=("none", "pca"), imputers=("median",), calibrators=("none",),
)
try:
    model.fit(X_train, y_train, time_limit=30, memory_limit=4)
except (TimeoutError, MemoryError) as error:
    print(error)
else:
    print(model.time_limit_reached_, len(model.history_))
    print(model.predict_proba(X_test.iloc[:3]))
```

A timed search first validates a candidate and refits it on all training rows.
It keeps the best fully refitted candidate as a checkpoint while it searches.
Before another round it estimates the time needed for the round and final refits.
When time is short it finishes the ensemble early if possible. If a slow estimator
uses up the remaining time, the search returns its last completed checkpoint as
a single pipeline with weight one. In that case `posterior_weights_` is `None`
and the history describes the saved candidate and its predecessors. Use
`time_limit_reached_` to tell whether the budget shortened the search.

The time budget includes startup, validation and refitting. A budget too short for
the first successful validation and refit raises `TimeoutError`. The separate
`time` argument still supplies event times for survival analysis. A limited fit uses
an isolated worker so it can interrupt a blocking estimator. Checkpoints are kept
in a private temporary directory for that fit and removed on return. Allow for
scheduler, shutdown and model loading overhead. `memory_limit` is the worker's
sampled resident memory in decimal GB. Exceeding it raises `MemoryError`.
Sampling can miss brief peaks and excludes the calling process.

## Clinical example

Let's go through an example of how to use AutoPrognosis on an open-access medical dataset. We use the open [UCI Chronic Kidney Disease dataset](https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease). It has 400 records, 24 input columns and both numerical and categorical values, and the goal is to predict whether the patient has chronic kidney disease. You can run [examples/uci_ckd.py](examples/uci_ckd.py) for the complete example. (To save a summary, run `python examples/uci_ckd.py --output run/ckd.json`.) 

Here is a step by step demo of how to run AutoPrognosis on this dataset.

### 1. Load and split the data

```python
from examples.uci_ckd import load_ckd, split_rows

X, y                 = load_ckd()
train, explain, test = split_rows(y)
X_train, y_train     = X.iloc[train], y.iloc[train]
X_explain            = X.iloc[explain]
X_test, y_test       = X.iloc[test], y.iloc[test]

print(X.shape, X.isna().sum().sum(), y.value_counts().to_dict())
```

### 2. Training AutoPrognosis

```python
from autoprognosis import AutoPrognosisClassifier

model           = AutoPrognosisClassifier(prior="alg/autoprognosis/priors/scaled.json",
                                          metric="neg_log_loss", random_state=18, cv=3,
                                          n_initial=4, n_iter=4, batch_size=3, ensemble=True,
                                          ensemble_size=5, imputers=("median", "mean", "most_frequent"),
                                          preprocessors=("none", "pca", "feature_agglomeration", "linear_svm", "select_rates"),
                                          predictors=("random_forest", "logistic", "extra_trees", "lightgbm", "xgboost",
                                                      "knn", "lda", "gaussian_nb", "ridge", "linear_svm", "decision_tree"),
                                          calibrators=("none", "sigmoid", "isotonic"),
                                          ).fit(X_train, y_train)

print(model.best_config_.to_dict())
print(len(model.history_), "successful candidates and", len(model.failures_), "failures")
print("Transferred kernel components", model.prior_.components)
```

Our pre-trained prior in the meta-learning step gives the Bayesian optimization a starting point based on 250 other datasets. 

### 3. Inspect the learned ensemble and evaluate performance

```python
from sklearn.metrics import log_loss, roc_auc_score

for index, weight in zip(model.ensemble_indices_, model.weights_):
    print(f"{weight:.3f}", model.configs_[index].name)

probabilities    = model.predict_proba(X_test)
positive         = list(model.classes_).index(1)
p_ckd            = probabilities[:, positive]
predicted_labels = model.predict(X_test)

print("ROC AUC", roc_auc_score(y_test, p_ckd))
print("Log loss", log_loss(y_test, probabilities, labels=model.classes_))
```

The trained AutoPrognosis model has five pipelines: the one with highest weight used median imputation and logistic regression, in addition to three XGBoost pipelines each with different ways for imputing missing values. The fifth ensemble member used LightGBM. All five ensemble components selected `none` for calibration. (The option to calibrate does not force a calibration step.)

### 4. Learned rules for explaining model predictions

```python
import numpy as np

rules = model.explain(
    X_explain, class_label=1,
    cuts=(0.25, 0.75), strata=("low", "middle", "high"),
    min_support=0.10, max_length=2, top_k=3,
)
print(rules.table().to_string(index=False))
```

The interpreter checks which combinations of feature values frequently coincide with a pre-specified range of predicted probabilities.  Here, low means below 0.25, middle means 0.25 up to but excluding 0.75, and high means 0.75 or above. Examples from the saved run follow:

| Rule | Band | Support | Confidence | 
| --- | --- | ---: | ---: | 
| `serum_creatinine > 1.2` | High | 36 | 0.974 |
| `sugar <= 0 AND hemoglobin > 13` | Low | 29 | 0.935 | 
| `serum_creatinine <= 1.2 AND white_cell_count is missing` | Middle | 8 | 0.300 |

Note that these rules describe associations and cannot establish causation. To set custom cut points, supply `thresholds`. To favor a particular conjunction (e.g. from domain knolwedge), pass a `rule_priors` mapping built with `Condition`. 

## Search space

Each pipeline has four components (total of 4,800 possible pipeline selections). The implemented pipeline components are listed below (fee free to contribute and add more algorithms!)

| Stage | Choices |
| --- | --- |
| Imputation | Mean, median, most frequent, MICE, MissForest, Gaussian EM, matrix completion or no imputation |
| Feature processing | PCA, kernel PCA, FastICA, polynomial features, feature agglomeration, random kitchen sinks, Nyström, linear SVM selection, statistical rate-based selection or no transformation |
| Classification | Logistic, ridge, linear SVM, decision tree, random forest, Extra Trees, bagging, AdaBoost, gradient boosting, XGBoost, LightGBM, neural network, Gaussian process, k-nearest neighbors, LDA and Bernoulli, Gaussian or multinomial Naive Bayes |
| Survival | Cox proportional hazards and survival forests, plus Fine–Gray for competing events |
| Probability calibration | Platt sigmoid, isotonic regression or no calibration |

### Bayesian Optimization

AutoPrognosis conducts Bayesian Optimization that models performance as function of hyper-parameters and pipeline configurations using a Gaussian process. We use a structured kernel learning approach to decompose the search space into clusters of pipelines that are "similar" to each other so that AutoPrognosis can efficiently explore and exploit pipeline configurations. We use a Gibbs sampler with a symmetric Dirichlet prior to assign algorithms to additive kernel components. (Check `model.decompositions_`, `model.prior_.gamma` and `model.gp_.samples_`.)

Note that the optimizer considers calibration, predictors, features and imputation in reverse order. The default acquisition is the upper confidence bound algorithm (or UCB). Expected improvement (`ei`) and maximum probability of improvement (`mpi`) acquisitions are also supported. The variables `n_iter`, `batch_size`, `sweeps`, `burn_in` and `kernel_freq` control the search budget.

To create an ensemble, the joint posterior draws is used an estimate of each evaluated pipeline's probability of being the best pipeline. You can set `ensemble=False` to use the best measured candidate alone.

## Meta-learning prior

You can think of our meta-learning approach as a "pre-training" step where we update the Gaussian process model of model performances over many datasets and use that as our prior when training on a new dataset. This prior is fitted on "meta-features" of the datasets, e.g. statistical summaries and general properties such as number of features, etc. This gives the optimizer initial expectations about promising predictors and kernel settings but a new model still needs to fit on the target training data.

| Start | Value for `prior=` from the repository root | Source evaluations |
| --- | --- | ---: |
| Cold, the default | `None` | 0 |
| 50 datasets | `"results/scaling/prior-50.json"` | 1,046 |
| 100 datasets | `"results/scaling/prior-100.json"` | 2,082 |
| 250 datasets | `"alg/autoprognosis/priors/scaled.json"` | 5,219 |

We are excited to release a new meta-learning prior trained on 250 datasets! This includes 240 [OpenML datasets](benchmarks/sources.json) comprising 188 binary and 52 multiclass tasks. They include UCI benchmarks, synthetic tasks and binarized regression targets. We compute meta-features based on 40 statistical descriptors of dataset size, class balance, missingness, feature distributions and PCA structure, etc. We also reserve 15 clinical descriptors (these are unset in the current prior as we trained this meta-prior mostly on non-clinical datasets.) 

You can inspect which prior sources contributed to the medical example above as follows:

```python
from autoprognosis import MetaPrior

expanded = MetaPrior.load("alg/autoprognosis/priors/scaled.json")
print(len(expanded.records))
print(sorted(model.source_weights_.items(), key=lambda item: -item[1])[:5])
print(model.prior_.components, model.prior_.gamma)
```

## Other data formats

For temporal and survival examples please check `python examples/longitudinal.py`. See also the [API notebook](alg/autoprognosis/tutorial_autoprognosis_api.ipynb). 

## Citation

If you use our code in your research, please cite:
```sh
@inproceedings{alaa2018autoprognosis,
  title={AutoPrognosis: Automated Clinical Prognostic Modeling via Bayesian Optimization with Structured Kernel Learning},
  author={Alaa, Ahmed and Schaar, Mihaela},
  booktitle={International Conference on Machine Learning},
  pages={139--148},
  year={2018}
}
```




