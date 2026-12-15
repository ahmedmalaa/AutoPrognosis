"""IMoved the R backend lives in legacy_imputers (to avoid calling R wrappers)"""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer


def _arrays(X):
    X = np.asarray(X, dtype=float)
    return X, np.isnan(X)


class EM(TransformerMixin, BaseEstimator):
    
    def __init__(self, max_iter=20):
        self.max_iter = max_iter

    def _expect(self, X, mask):
        completed = X.copy()
        extra = np.zeros_like(self.cov_)
        for missing, rows in self.patterns(mask):
            observed = ~missing
            cross = self.cov_[np.ix_(missing, observed)]
            slope = np.linalg.solve(self.cov_[np.ix_(observed, observed)], cross.T)
            completed[np.ix_(rows, missing)] = (
                self.mean_[missing] + (X[np.ix_(rows, observed)] - self.mean_[observed]) @ slope
            )
            extra[np.ix_(missing, missing)] += rows.sum() * (
                self.cov_[np.ix_(missing, missing)] - cross @ slope
            )
        return completed, extra

    @staticmethod
    def patterns(mask):
        patterns, ids = np.unique(mask, axis=0, return_inverse=True)
        for i, p in enumerate(patterns):
            if p.any():
                yield p, ids.ravel() == i

    def fit(self, X, y=None):
        X, mask = _arrays(X)
        self.mean_ = np.nansum(X, 0) / np.maximum(1, (~mask).sum(0))
        centered = np.where(mask, 0.0, X - self.mean_)
        ridge = np.eye(X.shape[1]) * 1e-6
        self.cov_ = centered.T @ centered / len(X) + ridge
        for _ in range(self.max_iter if mask.any() else 0):
            filled, extra = self._expect(X, mask)
            m = filled.mean(0)
            centered = filled - m
            cov = (centered.T @ centered + extra) / len(X) + ridge
            done = np.allclose(m, self.mean_) and np.allclose(cov, self.cov_)
            self.mean_, self.cov_ = m, cov
            if done:
                break
        return self

    def transform(self, X):
        return self._expect(*_arrays(X))[0]


class matrix_completion(TransformerMixin, BaseEstimator):
    """Soft-thresholded low rank reconstruction with fixed training loadings."""

    name = "matrix_completion"
    model_type = "imputer"

    def __init__(self, Max_rank=2, Lambda=0.0):
        self.Max_rank = Max_rank
        self.Lambda = Lambda

    def fit(self, X, y=None):
        X, mask = _arrays(X)
        self.mean_ = np.nansum(X, 0) / np.maximum(1, (~mask).sum(0))
        centered = X - self.mean_
        A = np.where(mask, 0.0, centered)
        for _ in range(30):
            u, s, v = np.linalg.svd(A, full_matrices=False)
            k = min(len(s), self.Max_rank)
            shrunk = np.maximum(s[:k] - self.Lambda, 0.0)
            self.basis_ = v[:k]
            completed = ((u[:, :k] * shrunk) @ self.basis_)[mask]
            if np.allclose(A[mask], completed, atol=1e-5):
                break
            A[mask] = completed
        return self

    def transform(self, X):
        X, mask = _arrays(X)
        out = X.copy()
        for missing, rows in EM.patterns(mask):
            observed = ~missing
            B = self.basis_[:, observed]
            coef = np.linalg.solve(B @ B.T + (self.Lambda + 1e-6) * np.eye(len(B)), B)
            out[np.ix_(rows, missing)] = (
                self.mean_[missing]
                + (X[np.ix_(rows, observed)] - self.mean_[observed])
                @ coef.T
                @ self.basis_[:, missing]
            )
        return out


class MICE(TransformerMixin, BaseEstimator):
    name = "MICE"
    model_type = "imputer"

    def __init__(self, num_impute=1, random_state=0):
        self.num_impute = num_impute
        self.random_state = random_state

    def fit(self, X, y=None):
        self.chains_ = [
            IterativeImputer(
                sample_posterior=True,
                max_iter=5,
                skip_complete=True,
                keep_empty_features=True,
                random_state=self.random_state + i,
            ).fit(X)
            for i in range(self.num_impute)
        ]
        for chain in self.chains_:
            chain.sample_posterior = False
        return self

    def transform(self, X):
        # Pool posterior means at inference, independent of row order and batch size.
        predictions = []
        for chain in self.chains_:
            predictions.append(chain.transform(X))
        return np.mean(predictions, axis=0)


class missForest(TransformerMixin, BaseEstimator):
    
    name = "missForest"
    model_type = "imputer"

    def __init__(self, num_trees=50, max_depth=None, random_state=0, categorical=(), max_iter=10):
        self.num_trees = num_trees
        self.max_depth = max_depth
        self.random_state = random_state
        self.categorical = categorical
        self.max_iter = max_iter

    def fit(self, X, y=None):
        X, mask = _arrays(X)
        categorical = np.isin(np.arange(X.shape[1]), self.categorical)
        self.initial_ = np.nansum(X, axis=0) / np.maximum(1, (~mask).sum(axis=0))
        for j in np.flatnonzero(categorical):
            levels, counts = np.unique(X[~mask[:, j], j], return_counts=True)
            if len(levels):
                self.initial_[j] = levels[counts.argmax()]
        A = np.where(mask, self.initial_, X)
        self.updates_ = []
        order = [j for j in np.argsort(mask.sum(0)) if mask[:, j].any() and not mask[:, j].all()]
        if not order or X.shape[1] == 1:
            return self
        prev = np.array([np.inf, np.inf])
        for iteration in range(self.max_iter):
            before = A.copy()
            updates = []
            for j in order:
                rows = mask[:, j]
                B = np.delete(A, j, axis=1)
                estimator = RandomForestClassifier if categorical[j] else RandomForestRegressor
                model = estimator(
                    n_estimators=self.num_trees,
                    max_depth=self.max_depth,
                    n_jobs=1,
                    random_state=self.random_state + iteration * X.shape[1] + int(j),
                )
                model.fit(B[~rows], X[~rows, j])
                A[rows, j] = model.predict(B[rows])
                updates.append((j, model))
            change = np.array(
                [
                    np.sum((A[:, ~categorical] - before[:, ~categorical]) ** 2)
                    / max(1e-12, np.sum(A[:, ~categorical] ** 2)),
                    np.sum(A[:, categorical] != before[:, categorical])
                    / max(1, mask[:, categorical].sum()),
                ]
            )
            if np.all(change >= prev):
                break
            self.updates_.extend(updates)
            if not change.any():
                break
            prev = change
        return self

    def transform(self, X):
        X, mask = _arrays(X)
        A = np.where(mask, self.initial_, X)
        for j, model in self.updates_:
            rows = mask[:, j]
            if rows.any():
                A[rows, j] = model.predict(np.delete(A[rows], j, axis=1))
        return A


class EMB(EM):
    name = "EMB"
    model_type = "imputer"

    def __init__(self, num_impute=1):
        self.num_impute = num_impute

    def fit(self, X, y=None):
        rng = np.random.default_rng(0)
        self.models_ = [
            EM().fit(np.asarray(X)[rng.integers(len(X), size=len(X))])
            for _ in range(self.num_impute)
        ]
        return self

    def transform(self, X):
        return np.mean([model.transform(X) for model in self.models_], axis=0)


class mean(SimpleImputer):
    name = "mean"
    model_type = "imputer"

    def __init__(self):
        super().__init__(strategy=self.name, keep_empty_features=True)


class median(mean):
    name = "median"


class most_frequent(mean):
    name = "most_frequent"


def make_imputer(name, options, seed, categorical=()):
    if name == "none":
        return None
    if name == "matrix_completion":
        return matrix_completion(options["rank"], options["shrinkage"])
    if name == "missforest":
        return missForest(
            options["n_estimators"], options["max_depth"], seed, categorical=categorical
        )
    if name == "em":
        return EM(**options)
    if name == "mice":
        return MICE(random_state=seed, **options)
    return SimpleImputer(strategy=name, keep_empty_features=True)
