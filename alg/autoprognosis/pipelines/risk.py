import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from ..models.calibration import Calibrator
from ..models.stages import Features, frame, make_predictor, probabilities
from ..models.survival import SurvivalEstimator, outcomes
from ..space import SURVIVAL, PipelineConfig


def folds(y, n_splits, seed, groups=None):
    valid = y >= 0
    counts = np.bincount(y[valid])
    if len(counts) < 2 or counts.min() < n_splits or n_splits < 2:
        raise ValueError(
            "Every observed class needs at least one example per fold (minimum 2 folds)"
        )
    # Use the larger class as a stratification proxy for early censoring when rare.
    strat = y.copy()
    if (~valid).sum() < n_splits:
        strat[~valid] = counts.argmax()
    splitter = StratifiedKFold if groups is None else StratifiedGroupKFold
    result = list(
        splitter(n_splits=n_splits, shuffle=True, random_state=seed).split(y, strat, groups)
    )
    if any(len(np.unique(y[idx][valid[idx]])) != len(counts) for pair in result for idx in pair):
        raise ValueError(
            "A fold lacks an observed class. Reduce the fold count or change the groups."
        )
    return result


def take(x, idx):
    return None if x is None else x[idx]


class RiskPipeline:
    """A single, explicit AutoPrognosis pipeline for classification or fixed-horizon risk."""

    def __init__(
        self, config=PipelineConfig(), *, random_state=0, calibration_cv=3, horizon=None, cause=1
    ):
        self.config = config
        self.name = config.name
        self.random_state = random_state
        self.calibration_cv = calibration_cv
        self.horizon = horizon
        self.cause = cause

    def _train(self, X, y, target):
        c = self.config
        native = c.predictor in SURVIVAL
        if native and target is None:
            raise ValueError("A survival estimator requires event times and a horizon")
        valid = np.ones(len(y), dtype=bool) if native else y >= 0
        X = X.iloc[valid]
        features = Features(c, self.random_state).fit(X, y[valid])
        A = features.transform(X)
        if native:
            estimator = SurvivalEstimator(c, self.horizon, self.cause, self.random_state).fit(
                A, target
            )
        else:
            estimator = make_predictor(c.predictor, c.options(2), y[valid], self.random_state)
            estimator.fit(A, y[valid])
        return features, estimator

    def fit(self, X, y, *, time=None, groups=None):
        X = frame(X)
        target = None
        if self.horizon is not None:
            y, target = outcomes(time, y, self.horizon, self.cause)
            self.classes_ = np.array([0, 1])
        else:
            if time is not None:
                raise ValueError("Provide horizon for survival data")
            encoder = LabelEncoder().fit(y)
            self.classes_ = encoder.classes_
            y = encoder.transform(y)
        return self._fit(X, y, target, None if groups is None else np.asarray(groups))

    def _fit(self, X, y, target, groups):
        if len(X) != len(y) or len(np.unique(y[y >= 0])) < 2:
            raise ValueError("Expected matching rows and at least two observed classes")
        self.calibrator_ = None
        if self.config.calibrator != "none":
            observed = y >= 0
            k = min(self.calibration_cv, np.bincount(y[observed]).min())
            oof = np.empty((len(y), len(self.classes_)))
            for train, test in folds(y, k, self.random_state, groups):
                features, estimator = self._train(X.iloc[train], y[train], take(target, train))
                oof[test] = probabilities(estimator, features.transform(X.iloc[test]))
            self.calibrator_ = Calibrator(self.config.calibrator).fit(oof[observed], y[observed])
        self.features_, self.estimator_ = self._train(X, y, target)
        return self

    def predict_proba(self, X):
        p = probabilities(self.estimator_, self.features_.transform(X))
        return p if self.calibrator_ is None else self.calibrator_.transform(p)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]
