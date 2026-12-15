# Model API

You can pick one specific pipeline to train using the `RiskPipeline` function. Here is an example on how to use it:

```python
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss
from autoprognosis import PipelineConfig, RiskPipeline

X, y = make_classification(n_samples=360, n_features=10, random_state=4)
train, test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=4)
config = PipelineConfig(
    imputer="mice", preprocessor="pca", predictor="random_forest", calibrator="sigmoid",
    params={"imputer.num_impute": 3, "preprocessor.fraction": .8,
            "predictor.n_estimators": 64},
)
single = RiskPipeline(config, calibration_cv=3, random_state=18).fit(train, y_train)
print(log_loss(y_test, single.predict_proba(test)))
assert PipelineConfig(**config.to_dict()) == config
```

The `AutoPrognosisClassifier` class searches and refits an ensemble of pipelines. Here is an example using the same training and test variables from above.

```python
from autoprognosis import AutoPrognosisClassifier

model = AutoPrognosisClassifier(
    cv=3, n_initial=4, n_iter=4, batch_size=3, random_state=18,
    prior="benchmark", metric="neg_log_loss", ensemble_size=5,
    imputers=("median", "mean"), preprocessors=("none", "pca"),
    predictors=("random_forest", "extra_trees", "logistic", "ridge", "knn"),
    calibrators=("none", "sigmoid", "isotonic"),
).fit(train, y_train)
print("Probabilities in class order", model.classes_, model.predict_proba(test[:3]))
print("Class predictions", model.predict(test[:3]))
print("Selected single pipeline", model.best_config_.to_dict())
for idx, weight in zip(model.ensemble_indices_, model.weights_):
    print(weight, model.configs_[idx].name)
print("Held-out log loss", log_loss(y_test, model.predict_proba(test)))
```

### BO search arguments and params

| Argument | Default | Description |
| --- | --- | --- |
| `cv`, `calibration_cv` | 3, 3 | Stratified evaluation folds and separate inner folds for calibration |
| `n_initial`, `n_iter`, `batch_size` | 4, 5, 3 | Initial configurations, BO acquisition steps and maximum proposals per round |
| `sweeps`, `burn_in`, `kernel_freq` | 8, 3, 1 | number of Gibbs sweeps, discarded burn in sweeps and frequency of kernel updates |
| `acquisition`, `ucb_beta` | `"ucb"`, 1.5 | Additive upper confidence bound and exploration multiplier. `"ei"` and `"mpi"` are also supported. |
| `variants_per_algorithm` | 5 | Maximum hyperparameter choices sampled per algorithm |
| `ensemble`, `ensemble_size` | `True`, `None` | Setting this to False selects the highest measured validation score. |
| `posterior_draws` | 2,048 | Number of joint draws used to estimate posterior probabilities of being best |
| `metric` | `"aucroc"` | Maximize ROC AUC, `"aucprc"` (average precision), `"accuracy"`, `"neg_log_loss"` or `"c_index"` for survival |
| `prior` | `None` | Cold search,  or `MetaPrior` or your JSON path if you'd like to contribute a new meta-prior |
| `weighting` | `"inverse"` | Standardized inverse L1 distance. Use `"distance"` for the direct-distance formula in our paper. |
| `imputers`, `preprocessors`, `predictors`, `calibrators` | `None` | Restrict any stage to a tuple of [algorithm keys](methods.md) |
| `horizon`, `cause` | `None`, 1 | Fixed prediction time and event code for survival mode |


### Inspecting the results of an AutoPrognosis fit

| Attribute | Meaning |
| --- | --- |
| `history_`, `configs_` | List of cross-validation scores and configurations of pipelines attempted in the BO |
| `failures_` | Rejected evaluations and their errors |
| `best_index_`, `best_model_`, `best_score_` | Best evaluated candidate, refitted model and mean fold score |
| `decompositions_` | algorithmss in each kernel component after each BO update |
| `gp_.samples_`, `gp_.keys` | Final sampled component assignments and column order |
| `posterior_weights_` | Probabilities of a given model being best across all successful evaluations |
| `ensemble_indices_`, `weights_`, `models_` | normalized weights and fitted ensemble members |
| `oof_proba_`, `ensemble_score_` | Out-of-fold predictions and internal selection score |
| `meta_features_`, `source_weights_`, `prior_` | meta-learning information |

```python
import joblib
joblib.dump(model, "search.joblib")
restored = joblib.load("search.joblib")
print(restored.predict(test[:3]))
```

## Inspect or train a meta-learning prior

```python
from autoprognosis import MetaPrior, meta_features

repository           = MetaPrior.load("benchmark")
features             = meta_features(train, y_train)
prior, contributions = repository.transfer(features, metric="aucroc")

print(contributions)
print(sorted(prior.offsets.items(), key=lambda pair: -pair[1]))
```

```python
from importlib.resources import as_file, files
from autoprognosis import AutoPrognosisClassifier, MetaPrior

with as_file(files("autoprognosis").joinpath("priors", "scaled.json")) as path:
    expanded = MetaPrior.load(path)

model = AutoPrognosisClassifier(
    prior=expanded, metric="aucroc", random_state=18, n_iter=4, ensemble_size=5,
    predictors=("random_forest", "logistic", "extra_trees", "lightgbm", "xgboost",
                "knn", "lda", "gaussian_nb", "ridge", "linear_svm", "decision_tree"),
    imputers=("median", "mean", "most_frequent"),
    preprocessors=("none", "pca", "feature_agglomeration", "linear_svm", "select_rates"),
).fit(train, y_train)
print(len(model.source_weights_))
print(sorted(model.source_weights_.items(), key=lambda pair: -pair[1])[:3])
```

To train on your own source cohorts in the meta-learning stage, here is an example of how to do that:

```python
from autoprognosis.meta import fit_prior

def source_record(name, X_source, y_source):
    fitted = AutoPrognosisClassifier(
        n_iter=3, prior=None, random_state=18, imputers=("median",),
        preprocessors=("none", "pca"), predictors=("logistic", "knn", "ridge", "lda"),
    ).fit(X_source, y_source)
    estimate, evidence = fit_prior(
        fitted.configs_, [row["aucroc"] for row in fitted.history_], random_state=18
    )
    return {"dataset": name, "features": fitted.meta_features_,
            "priors": {"aucroc": estimate}, "log_evidence": {"aucroc": evidence}}


## Explain a fitted model

The interpreter converts the model's probability for one class into ordered strata by searching for conjunctions of numeric, categorical and missing-value tests. Here is how to use it:

```python
from autoprognosis import Condition

preferred = (Condition(0, ">", 0.0),)
rules = model.explain(
    train, cuts=(.25, .75), strata=("low", "medium", "high"),
    thresholds={0: [0.0]}, rule_priors={(preferred, "high"): .6},
    min_support=.05, max_length=3, top_k=3,
)
print(rules.table())
print([str(rule) for rule in rules.matching(test[:1])[0]])
print("Agreement on explanation rows", rules.fidelity_)
```
