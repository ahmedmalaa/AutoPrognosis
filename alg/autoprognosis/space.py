import itertools
from dataclasses import dataclass

TREES = (64, 32, 128)
DEPTH = (None, 4, 10)
FRACTION = (1.0, 0.5, 0.8)
LEAF = (1, 2, 5)
FRAC = (0.8, 0.4, 0.6)
KERNEL = ("rbf", "poly", "cosine")
GAMMA = (0.1, 0.01, 1.0)
C = (1.0, 0.1, 10.0)
RATE = (0.1, 0.03, 0.3)
FOREST = dict(
    n_estimators=TREES,
    max_depth=DEPTH,
    max_features=("sqrt", 0.5, 1.0),
    min_samples_leaf=LEAF,
    min_samples_split=(2, 4, 8),
)
BOOST = dict(
    n_estimators=TREES,
    max_depth=(4, 2, 6),
    learning_rate=RATE,
    subsample=FRACTION,
    colsample_bytree=FRACTION,
)
NYS = dict(n_components=(32, 16, 64), kernel=KERNEL, gamma=GAMMA, degree=(2, 3), coef0=(1.0, 0.0))
NB = dict(alpha=C, fit_prior=(True, False))

IMPUTERS = {
    "missforest": dict(n_estimators=(20, 50), max_depth=(8, None, 4)),
    "median": {},
    "most_frequent": {},
    "mean": {},
    "em": dict(max_iter=(20, 10, 40)),
    "matrix_completion": dict(rank=(3, 2, 5), shrinkage=(0.1, 0.0, 1.0)),
    "mice": dict(num_impute=(3, 1, 5)),
    "none": {},
}
PREPROCESSORS = {
    "feature_agglomeration": dict(
        fraction=FRAC,
        linkage=("average", "complete", "single"),
        metric=("euclidean", "manhattan"),
        pooling=("mean", "median", "max"),
    ),
    "kernel_pca": dict(NYS, n_components=FRAC),
    "polynomial": dict(degree=(2, 3), interaction_only=(False, True), include_bias=(False, True)),
    "fast_ica": dict(
        fraction=FRAC,
        algorithm=("parallel", "deflation"),
        fun=("logcosh", "exp", "cube"),
        tol=(1e-3, 1e-4),
    ),
    "pca": dict(fraction=FRAC, whiten=(False, True)),
    "random_kitchen_sinks": dict(gamma=GAMMA, n_components=(64, 32, 128)),
    "nystroem": NYS,
    "linear_svm": dict(C=C, penalty=("l1", "l2"), threshold=("mean", "median", "1.25*mean")),
    "select_rates": dict(
        score=("f_classif", "chi2"), mode=("fpr", "fdr", "fwe"), alpha=(0.1, 0.05, 0.2)
    ),
    "none": {},
}
PREDICTORS = {
    "bernoulli_nb": NB,
    "adaboost": dict(
        n_estimators=TREES,
        learning_rate=(1.0, 0.3, 0.1),
        max_depth=(1, 2, 3),
        min_samples_leaf=LEAF,
    ),
    "decision_tree": dict(
        criterion=("gini", "entropy"),
        max_depth=DEPTH,
        min_samples_leaf=LEAF,
        min_samples_split=(2, 4, 8),
    ),
    "gradient_boosting": dict(
        n_estimators=TREES,
        learning_rate=RATE,
        max_depth=(3, 2, 5),
        subsample=FRACTION,
        max_features=(None, "sqrt"),
        min_samples_leaf=LEAF,
    ),
    "lda": dict(
        solver=("lsqr", "eigen"),
        shrinkage=("auto", 0.1, 0.5),
        equal_priors=(False, True),
        standardize=(True, False),
    ),
    "gaussian_nb": {},
    "xgboost": BOOST,
    "extra_trees": FOREST,
    "lightgbm": BOOST,
    "linear_svm": dict(
        C=C, penalty=("l2", "l1"), class_weight=(None, "balanced"), tol=(1e-4, 1e-3)
    ),
    "multinomial_nb": NB,
    "random_forest": FOREST,
    "neural_net": dict(
        num_layers=(1, 2, 3),
        num_units=(32, 64, 128),
        activation=("relu", "tanh"),
        alpha=(0.0001, 0.001, 0.01),
        learning_rate_init=(0.001, 0.01),
    ),
    "logistic": {},
    "gp": dict(kernel=("rbf", "matern"), length_scale=C, amplitude=C),
    "ridge": dict(alpha=C),
    "bagging": dict(
        n_estimators=TREES, max_samples=FRACTION, max_features=FRACTION, bootstrap=(True, False)
    ),
    "knn": dict(n_neighbors=(5, 3, 9, 15)),
    "survival_forest": FOREST,
    "cox": {},
}
CALIBRATORS = {"sigmoid": {}, "isotonic": {}, "none": {}}
SPACE = (IMPUTERS, PREPROCESSORS, PREDICTORS, CALIBRATORS)
SURVIVAL = ("survival_forest", "cox", "fine_gray")
EXTRAS = {
    "fine_gray": {},
    "qda": dict(reg_param=(0.1, 0.0, 0.5)),
    "perceptron": dict(alpha=(1e-4, 1e-3)),
}
ALL = (IMPUTERS, PREPROCESSORS, {**PREDICTORS, **EXTRAS}, CALIBRATORS)
STAGES = ("imputer", "preprocessor", "predictor", "calibrator")


@dataclass(frozen=True)
class PipelineConfig:
    imputer: str = "median"
    preprocessor: str = "none"
    predictor: str = "logistic"
    calibrator: str = "none"
    # Hashable, namespaced parameters. Inactive dimensions are never sampled.
    params: tuple = ()

    def __post_init__(self):
        if isinstance(self.params, dict):
            object.__setattr__(self, "params", tuple(sorted(self.params.items())))
        keys = set()
        for stage, (grid, name) in enumerate(zip(ALL, self.names)):
            if name not in grid:
                raise ValueError(f"Unknown {STAGES[stage]} {name!r}")
            keys.update(f"{STAGES[stage]}.{k}" for k in grid[name])
        if set(dict(self.params)) - keys:
            raise ValueError("Parameter is unknown or belongs to an inactive algorithm")

    @property
    def names(self):
        return self.imputer, self.preprocessor, self.predictor, self.calibrator

    def options(self, stage):
        supplied = dict(self.params)
        return {
            k: supplied.get(f"{STAGES[stage]}.{k}", v[0])
            for k, v in ALL[stage][self.names[stage]].items()
        }

    def to_dict(self):
        return {**dict(zip(STAGES, self.names)), "params": dict(self.params)}

    @property
    def name(self):
        return " / ".join(self.names)


def variants(stage, names, rng, count):
    """Sample without replacement, always including default hyperparameters."""
    for name in names:
        grid = ALL[stage][name]
        choices = list(itertools.product(*grid.values()))
        for idx in [0, *rng.permutation(range(1, len(choices)))[: count - 1]]:
            yield (
                name,
                {f"{STAGES[stage]}.{k}": v for k, v in zip(grid, choices[idx]) if v != grid[k][0]},
            )
