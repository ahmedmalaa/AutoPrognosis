import math

import numpy as np
import pandas as pd
from scipy.special import expit, softmax
from sklearn import decomposition, feature_selection, kernel_approximation, preprocessing
from sklearn.cluster import FeatureAgglomeration
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.gaussian_process import GaussianProcessClassifier, kernels
from sklearn.linear_model import RidgeClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from . import classifiers as original


def frame(X):
    data = pd.DataFrame(X)
    if not data.columns.is_unique or data.shape[1] == 0:
        raise ValueError("Expected unique, non-empty feature columns")
    return data


class Encoder:
    """Ordinal coding, keeping missing cells distinct from unseen categories."""

    def fit(self, X):
        data = frame(X)
        self.columns_ = data.columns
        self.mapping_ = {}
        for col in data:
            if not pd.api.types.is_numeric_dtype(data[col]):
                values = data[col].astype("string").dropna().unique()
                self.mapping_[col] = {key: i for i, key in enumerate(sorted(values))}
        return self

    def transform(self, X):
        data = frame(X)
        if not data.columns.equals(self.columns_):
            raise ValueError("Expected the same feature columns and order used during fit")
        if not self.mapping_:
            return data.to_numpy(dtype=float, na_value=np.nan)
        result = []
        for col, s in data.items():
            if col in self.mapping_:
                s = s.astype("string").map(self.mapping_[col]).fillna(-1).mask(s.isna())
            result.append(s.to_numpy(dtype=float, na_value=np.nan))
        return np.column_stack(result)


def make_feature(name, opts, X, seed):
    n, d = X.shape
    opts = opts.copy()
    fraction = opts.pop("fraction", 0.8)
    k = max(1, min(n - 1, math.ceil(fraction * d)))
    if name == "none":
        return None
    if name == "pca":
        return decomposition.PCA(n_components=k, random_state=seed, **opts)
    if name == "feature_agglomeration":
        if d == 1:
            return None
        pool = {"mean": np.mean, "median": np.median, "max": np.max}[opts.pop("pooling")]
        return FeatureAgglomeration(n_clusters=k, pooling_func=pool, **opts)
    if name == "fast_ica":
        return decomposition.FastICA(n_components=k, random_state=seed, max_iter=500, **opts)
    if name == "kernel_pca":
        opts["n_components"] = max(1, min(n - 1, math.ceil(opts["n_components"] * d)))
        return decomposition.KernelPCA(eigen_solver="arpack", random_state=seed, **opts)
    if name == "polynomial":
        transformer = preprocessing.PolynomialFeatures(**opts).fit(X)
        if n * transformer.n_output_features_ > 30_000_000:
            raise ValueError("Polynomial expansion exceeds 30 million cells")
        return transformer
    if name == "random_kitchen_sinks":
        return kernel_approximation.RBFSampler(random_state=seed, **opts)
    if name == "nystroem":
        opts["n_components"] = min(n, opts["n_components"])
        return kernel_approximation.Nystroem(random_state=seed, **opts)
    if name == "linear_svm":
        threshold = opts.pop("threshold")
        return feature_selection.SelectFromModel(
            LinearSVC(random_state=seed, dual=False, max_iter=5000, **opts), threshold=threshold
        )
    if name == "select_rates":
        test = getattr(feature_selection, opts.pop("score"))
        return feature_selection.GenericUnivariateSelect(
            score_func=test, param=opts.pop("alpha"), **opts
        )
    raise ValueError(name)


def make_predictor(name, opts, y, seed):
    """Reuse estimators from the original wrappers, with the paper's larger domains."""
    wrappers = {
        "random_forest": original.RandomForest,
        "gradient_boosting": original.GradientBoosting,
        "decision_tree": original.DecisionTrees,
        "bernoulli_nb": original.BernNaiveBayes,
        "gaussian_nb": original.GaussNaiveBayes,
        "multinomial_nb": original.MultinomialNaiveBayes,
        "logistic": original.LogisticReg,
        "knn": original.KNN,
        "linear_svm": original.LinearSVM,
        "bagging": original.Bagging,
        "adaboost": original.Adaboost,
        "lda": original.LDA_,
        "qda": original.QDA_,
        "perceptron": original.Percept,
        "xgboost": original.XGboost,
    }
    opts = opts.copy()
    if name == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(verbosity=-1, n_jobs=1, subsample_freq=1, random_state=seed, **opts)
    if name == "extra_trees":
        return ExtraTreesClassifier(n_jobs=1, random_state=seed, **opts)
    if name == "ridge":
        return RidgeClassifier(**opts)
    if name == "gp":
        kernel = kernels.RBF if opts["kernel"] == "rbf" else kernels.Matern
        cov = opts["amplitude"] * kernel(opts["length_scale"])
        return GaussianProcessClassifier(kernel=cov, optimizer=None, random_state=seed)
    if name == "neural_net":
        net = original.NeuralNet(num_units=opts.pop("num_units"), num_layers=opts.pop("num_layers"))
        return net.model.set_params(**opts, random_state=seed, max_iter=350)
    if name == "lda":
        opts.pop("standardize")
        if opts.pop("equal_priors"):
            k = len(np.unique(y))
            opts["priors"] = np.full(k, 1 / k)
    if name == "adaboost":
        opts["estimator"] = DecisionTreeClassifier(
            max_depth=opts.pop("max_depth"),
            min_samples_leaf=opts.pop("min_samples_leaf"),
            random_state=seed,
        )
    if name == "knn":
        opts["n_neighbors"] = min(len(y), opts["n_neighbors"])
    if name == "logistic" or name == "linear_svm":
        opts["max_iter"] = 2000
    estimator = wrappers[name]().model
    params = estimator.get_params()
    if "random_state" in params:
        opts["random_state"] = seed
    if "n_jobs" in params and name != "logistic":
        opts["n_jobs"] = 1
    return estimator.set_params(**opts)


def probabilities(est, X):
    if hasattr(est, "predict_proba"):
        p = np.asarray(est.predict_proba(X), dtype=float)
    else:
        scores = est.decision_function(X)
        p = (
            softmax(scores, axis=1)
            if scores.ndim == 2
            else np.column_stack([expit(-scores), expit(scores)])
        )
    if not np.isfinite(p).all() or (p < 0).any() or (p.sum(1) <= 0).any():
        raise ValueError("Estimator returned invalid probabilities")
    return p / p.sum(1, keepdims=True)


class Features:
    def __init__(self, config, seed):
        self.config = config
        self.seed = seed

    def fit(self, X, y):
        from .imputers import make_imputer

        c = self.config
        self.encoder = Encoder().fit(X)
        A = self.encoder.transform(X)
        categorical = tuple(
            i for i, col in enumerate(self.encoder.columns_) if col in self.encoder.mapping_
        )
        self.imputer = make_imputer(c.imputer, c.options(0), self.seed, categorical)
        if self.imputer is not None:
            A = self.imputer.fit_transform(A)
        elif not np.isfinite(A).all():
            raise ValueError("Missing values require an imputation stage")
        scale = (
            c.preprocessor != "none"
            or c.predictor
            in {
                "linear_svm",
                "knn",
                "neural_net",
                "logistic",
                "ridge",
                "gp",
                "cox",
                "fine_gray",
                "perceptron",
            }
            or c.options(2).get("standardize", False)
        )
        self.scale = None
        if scale:
            chi = c.preprocessor == "select_rates" and c.options(1)["score"] == "chi2"
            self.scale = (
                preprocessing.MinMaxScaler(clip=True) if chi else preprocessing.StandardScaler()
            )
            A = self.scale.fit_transform(A)
        self.feature = make_feature(c.preprocessor, c.options(1), A, self.seed)
        if self.feature is not None:
            # Censored rows without a horizon label cannot inform supervised selection.
            sel = c.preprocessor in ("select_rates", "linear_svm")
            valid = y >= 0 if sel else np.ones(len(y), bool)
            self.feature.fit(A[valid], y[valid])
            if sel and not self.feature.get_support().any():
                # Keep the highest-scoring variable when no test passes the threshold.
                scores = (
                    self.feature.scores_
                    if c.preprocessor == "select_rates"
                    else np.abs(self.feature.estimator_.coef_).sum(0)
                )
                self.feature = Column(int(np.argmax(np.nan_to_num(scores))))
        return self

    def transform(self, X):
        A = self.encoder.transform(X)
        for step in (self.imputer, self.scale, self.feature):
            if step is not None:
                A = step.transform(A)
        if self.config.predictor == "multinomial_nb":
            A = np.abs(A)
        return A


class Column:
    def __init__(self, index):
        self.index = index

    def transform(self, X):
        return X[:, [self.index]]
