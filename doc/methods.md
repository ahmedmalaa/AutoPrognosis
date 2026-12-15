# Implementation details

## ML pipeline configurations

[space.py](../alg/autoprognosis/space.py) defines `SPACE` which has ordered dictionaries that defines the space of all possible modeling choices listed below. The numbers in parentheses below are the number of hyper-parameters for every model/algorithm.

| Stage | Keys |
| --- | --- |
| Imputation | `missforest` (2), `median` (0), `most_frequent` (0), `mean` (0), `em` (1), `matrix_completion` (2), `mice` (1), `none` (0) |
| Feature processing | `feature_agglomeration` (4), `kernel_pca` (5), `polynomial` (3), `fast_ica` (4), `pca` (2), `random_kitchen_sinks` (2), `nystroem` (5), `linear_svm` (3), `select_rates` (3), `none` (0) |
| Prediction | `bernoulli_nb` (2), `adaboost` (4), `decision_tree` (4), `gradient_boosting` (6), `lda` (4), `gaussian_nb` (0), `xgboost` (5), `extra_trees` (5), `lightgbm` (5), `linear_svm` (4), `multinomial_nb` (2), `random_forest` (5), `neural_net` (5), `logistic` (0), `gp` (3), `ridge` (1), `bagging` (4), `knn` (1), `survival_forest` (5), `cox` (0) |
| Calibration | `sigmoid` (0), `isotonic` (0), `none` (0) |

You can check the hyperparams of every algorithm in a pipeline as follows:

```python
from autoprognosis import SPACE
for stage in SPACE:
    print({name: len(grid) for name, grid in stage.items()})
print(SPACE[2]["random_forest"])
```

## Bayesian optimization

The implementation of the BO search is done in [search.py](../alg/autoprognosis/search.py) , which evaluates each configuration on the same stratified splits and maximizes the unweighted mean fold score (Eq. 1), and [kernel.py](../alg/autoprognosis/kernel.py) which implements the steps in Secs 3.3, 4.1 and 6.2.


## Meta-learning via Empirical Bayes

[meta.py](../alg/autoprognosis/meta.py) implements the meta-learning approach in Section 4.2. We use 55 meta-features (you can find the schema for this stored in the JSON.) These meta-features are hard-coded so it will be interested to investigate learning dataset features in the future. We [scaled the meta-learning step](../results/scaling/README.md) by adding 240 OpenML datasets to our saved meta-learning prior.

## Association-rule interpreter

The implementation of the rule-based interpretation method in Section 5.3 is provided in [explain.py](../alg/autoprognosis/explain.py). 
