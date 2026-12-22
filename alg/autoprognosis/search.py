from __future__ import annotations

import warnings
from importlib.util import find_spec
from time import monotonic

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

from .kernel import Prior, StructuredGP
from .meta import MetaPrior, meta_features
from .models.stages import frame
from .models.survival import outcomes
from .pipelines.risk import RiskPipeline, folds, take
from .space import ALL, SPACE, STAGES, SURVIVAL, PipelineConfig, variants

METRICS = ("aucroc", "aucprc", "neg_log_loss", "accuracy", "c_index")


def scores(y, p, target=None, cause=1):
    observed = y >= 0
    labels, probs = y[observed], p[observed]
    binary = p.shape[1] == 2
    actual = labels if binary else np.eye(p.shape[1])[labels]
    pred = probs[:, 1] if binary else probs
    result = dict(
        aucroc=float(roc_auc_score(actual, pred)),
        aucprc=float(average_precision_score(actual, pred)),
        neg_log_loss=-float(log_loss(labels, probs)),
        accuracy=float(np.mean(probs.argmax(1) == labels)),
    )
    if target is not None:
        from sksurv.metrics import concordance_index_censored

        result["c_index"] = float(
            concordance_index_censored(target[:, 1] == cause, target[:, 0], p[:, 1])[0]
        )
    return result


def evaluate(config, X, y, target, groups, splits, k, seed, horizon, cause, calibration_cv):
    predictions = np.zeros((len(y), k))
    rows = []
    try:
        for train, test in splits:
            model = RiskPipeline(
                config,
                random_state=seed,
                horizon=horizon,
                cause=cause,
                calibration_cv=calibration_cv,
            )
            model.classes_ = np.arange(k)
            model._fit(X.iloc[train], y[train], take(target, train), take(groups, train))
            predictions[test] = model.predict_proba(X.iloc[test])
            rows.append(scores(y[test], predictions[test], take(target, test), cause))
        means = {name: float(np.mean([r[name] for r in rows])) for name in rows[0]}
        if not np.isfinite(list(means.values())).all():
            raise ValueError("Non-finite cross-validation metric")
        return means, predictions
    except (
        ValueError,
        np.linalg.LinAlgError,
        FloatingPointError,
        OverflowError,
        RuntimeError,
    ) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}, None


class AutoPrognosisClassifier(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        *,
        cv=3,
        n_iter=5,
        n_initial=4,
        batch_size=3,
        components=None,
        sweeps=8,
        burn_in=3,
        kernel_freq=1,
        ucb_beta=1.5,
        variants_per_algorithm=5,
        ensemble=True,
        ensemble_size=None,
        posterior_draws=2048,
        metric="aucroc",
        prior=None,
        weighting="inverse",
        imputers=None,
        preprocessors=None,
        predictors=None,
        calibrators=None,
        calibration_cv=3,
        random_state=0,
        n_jobs=1,
        horizon=None,
        cause=1,
        acquisition="ucb",
    ):
        self.cv = cv
        self.n_iter = n_iter
        self.n_initial = n_initial
        self.batch_size = batch_size
        self.components = components
        self.sweeps = sweeps
        self.burn_in = burn_in
        self.kernel_freq = kernel_freq
        self.ucb_beta = ucb_beta
        self.variants_per_algorithm = variants_per_algorithm
        self.ensemble = ensemble
        self.ensemble_size = ensemble_size
        self.posterior_draws = posterior_draws
        self.metric = metric
        self.prior = prior
        self.weighting = weighting
        self.imputers = imputers
        self.preprocessors = preprocessors
        self.predictors = predictors
        self.calibrators = calibrators
        self.calibration_cv = calibration_cv
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.horizon = horizon
        self.cause = cause
        self.acquisition = acquisition

    def _domains(self, missing, competing):
        domains = []
        for i, provided in enumerate(
            (self.imputers, self.preprocessors, self.predictors, self.calibrators)
        ):
            names = tuple(SPACE[i]) if provided is None else tuple(provided)
            if i == 2:
                if self.horizon is None and provided is None:
                    names = tuple(n for n in names if n not in SURVIVAL)
                if competing and provided is None:
                    names += ("fine_gray",)
                if self.horizon is None and set(names) & set(SURVIVAL):
                    raise ValueError("Provide a horizon for survival models")
                for package in ("lightgbm", "xgboost"):
                    if package in names and find_spec(package) is None:
                        if provided is not None:
                            raise ImportError(f"Install {package} to search this predictor")
                        names = tuple(n for n in names if n != package)
            if i == 0 and missing:
                names = tuple(n for n in names if n != "none")
            if not names or len(set(names)) != len(names) or set(names) - set(ALL[i]):
                raise ValueError(f"Invalid {STAGES[i]} domain: {names}")
            domains.append(names)
        return tuple(domains)

    def _initial(self, rng):
        imp, feat, pred, cal = self.domains_
        preferred = [
            "fine_gray",
            "cox",
            "survival_forest",
            "logistic",
            "random_forest",
            "lightgbm",
            "extra_trees",
            "xgboost",
            "knn",
            "lda",
            "gaussian_nb",
            "ridge",
            "linear_svm",
            "decision_tree",
        ]
        names = list(dict.fromkeys([n for n in preferred if n in pred] + list(pred)))
        names.sort(key=lambda n: -self.prior_.offsets.get(n, 0.0))

        def choice(domain, default):
            return default if default in domain else domain[0]

        candidates = [
            PipelineConfig(choice(imp, "median"), choice(feat, "none"), name, choice(cal, "none"))
            for name in names
        ]
        if self.n_initial > len(names):
            stages = [
                list(variants(i, s, rng, self.variants_per_algorithm))
                for i, s in enumerate(self.domains_)
            ]
            for _ in range(10 * self.n_initial):
                selected = [s[rng.integers(len(s))] for s in stages]
                cfg = PipelineConfig(
                    *(n for n, _ in selected),
                    params={k: v for _, d in selected for k, v in d.items()},
                )
                if cfg not in candidates:
                    candidates.append(cfg)
                if len(candidates) >= self.n_initial:
                    break
        return candidates[: self.n_initial]

    def fit(
        self, X, y, *, time=None, groups=None, clinical=None, time_limit=None, memory_limit=None
    ):
        """Fit the search, optionally budgeting wall-clock seconds and worker RSS in GB.

        Both limits default to None. A timed search can finish with fewer rounds
        or return a single validated pipeline refitted on all training rows.
        Check time_limit_reached_ to detect an early stop. If no pipeline was ready,
        raises TimeoutError. A sampled memory overrun raises MemoryError.
        The separate time argument is the vector of survival event times.
        """
        started = monotonic()
        # Drop learned state so a failed refit cannot serve predictions from an older fit.
        for key in tuple(vars(self)):
            if key.endswith("_"):
                delattr(self, key)
        data = (X, y, time, groups, clinical)
        if time_limit is None and memory_limit is None:
            with threadpool_limits(limits=1):
                return self._fit(*data)

        from ._budget import fit_with_limits

        state = fit_with_limits(self, data, time_limit, memory_limit, started)
        vars(self).update(state)
        return self

    def _fit(self, X, y, time, groups, clinical, *, deadline=None, checkpoint=None):
        self.time_limit_reached_ = False
        if self.metric not in METRICS or (self.metric == "c_index" and self.horizon is None):
            raise ValueError("Choose a supported metric for this outcome")
        if (
            min(
                self.cv - 1,
                self.calibration_cv - 1,
                self.n_initial,
                self.batch_size,
                self.kernel_freq,
                self.posterior_draws,
                self.variants_per_algorithm,
            )
            < 1
            or self.n_iter < 0
            or not 0 <= self.burn_in < self.sweeps
            or (self.components is not None and self.components < 1)
            or (self.ensemble_size is not None and self.ensemble_size < 1)
        ):
            raise ValueError("Invalid search budget or fold count")
        X = frame(X)
        if all(isinstance(c, str) for c in X.columns):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        y = np.asarray(y)
        if y.ndim != 1 or len(X) != len(y) or pd.isna(y).any():
            raise ValueError("Expected one nonmissing label per row")
        self.n_features_in_ = X.shape[1]
        self.columns_ = X.columns
        groups = None if groups is None else np.asarray(groups)
        clinical = dict(clinical or {})
        competing = False
        target = None
        if self.horizon is None:
            if time is not None:
                raise ValueError("Specify horizon to use event times")
            le = LabelEncoder().fit(y)
            self.classes_ = le.classes_
            y = le.transform(y)
        else:
            y, target = outcomes(time, y, self.horizon, self.cause)
            self.classes_ = np.array([0, 1])
            competing = bool(((target[:, 1] != self.cause) & (target[:, 1] > 0)).any())
            clinical.update(survival=1, censoring_rate=float(np.mean(target[:, 1] == 0)))
        splits = folds(y, self.cv, self.random_state, groups)
        self.domains_ = self._domains(X.isna().to_numpy().any(), competing)
        self.meta_features_ = meta_features(X, y, clinical)
        self.source_weights_ = {}
        if self.prior is None:
            self.prior_ = Prior()
        else:
            source = self.prior if isinstance(self.prior, MetaPrior) else MetaPrior.load(self.prior)
            self.prior_, self.source_weights_ = source.transfer(
                self.meta_features_, self.metric, self.weighting
            )
        if self.components is not None:
            self.prior_.components = self.components
        rng = np.random.default_rng(self.random_state)
        self.history_, self.failures_, self.configs_, self.decompositions_ = [], [], [], []
        oof = []
        tried = set()

        def batch(configs, iteration):
            tried.update(configs)
            results = Parallel(n_jobs=self.n_jobs, prefer="threads")(
                delayed(evaluate)(
                    c,
                    X,
                    y,
                    target,
                    groups,
                    splits,
                    len(self.classes_),
                    self.random_state,
                    self.horizon,
                    self.cause,
                    self.calibration_cv,
                )
                for c in configs
            )
            for config, (values, p) in zip(configs, results):
                row = dict(iteration=iteration, config=config.to_dict(), **values)
                if p is None:
                    self.failures_.append(row)
                else:
                    self.history_.append(row)
                    self.configs_.append(config)
                    oof.append(p)

        def refit(index):
            model = RiskPipeline(
                self.configs_[index],
                random_state=self.random_state,
                horizon=self.horizon,
                cause=self.cause,
                calibration_cv=self.calibration_cv,
            )
            model.classes_ = self.classes_
            return model._fit(X, y, target, groups)

        # A checkpoint is an ordinary, cross-validated candidate from this search.
        # Keep only the current winner. Reuse its full-data fit for the final ensemble.
        incumbent = {}

        def save_winner():
            index = int(np.argmax([row[self.metric] for row in self.history_]))
            if index in incumbent:
                return
            model = refit(index)
            incumbent.clear()
            incumbent[index] = model
            state = {k: v for k, v in vars(self).items() if k.endswith("_")}
            state.update(
                best_index_=index,
                best_config_=self.configs_[index],
                best_score_=self.history_[index][self.metric],
                best_model_=model,
                ensemble_indices_=np.array([index]),
                ensemble_score_=self.history_[index][self.metric],
                models_=[model],
                weights_=np.ones(1),
                posterior_weights_=None,
                oof_proba_=oof[index],
                time_limit_reached_=True,
            )
            checkpoint(state)

        initial = self._initial(rng)
        if checkpoint is not None:
            # Secure a usable result before a slow candidate can hold up a whole batch.
            while initial and not self.history_:
                batch(initial[:1], 0)
                initial = initial[1:]
            if self.history_:
                save_winner()
        round_started = monotonic()
        if initial:
            batch(initial, 0)
        if not self.history_:
            raise ValueError(f"All initial configurations failed: {self.failures_}")
        if self.prior is None:
            initial = np.array([r[self.metric] for r in self.history_])
            self.prior_.mean = float(initial.mean())
            self.prior_.signal = max(0.1, float(initial.std()))
        z = None
        for step in range(self.n_iter + 1):
            scores_ = [r[self.metric] for r in self.history_]
            gp = StructuredGP(list(self.configs_), scores_, self.domains_, self.prior_, rng)
            if step % self.kernel_freq == 0 or step == self.n_iter:
                gp.sample(self.sweeps, self.burn_in, z)
            else:
                gp.condition(z)
            self.gp_ = gp
            z = gp.map_
            self.decompositions_.append(
                {f"{STAGES[s]}.{name}": int(j) for (s, name), j in zip(gp.keys, z)}
            )
            if checkpoint is not None:
                save_winner()
            if step == self.n_iter:
                break
            # Budget for another round and the final refits using the work just measured.
            if deadline is not None:
                now = monotonic()
                if deadline - now <= 2 * (now - round_started):
                    self.time_limit_reached_ = True
                    break
                round_started = now
            selected = gp.propose(
                self.domains_,
                tried,
                self.batch_size,
                self.ucb_beta,
                self.variants_per_algorithm,
                self.acquisition,
            )
            if not selected:
                break
            batch(selected, step + 1)

        self.best_index_ = int(np.argmax(self.gp_.y))
        self.best_config_ = self.configs_[self.best_index_]
        self.best_score_ = float(self.gp_.y[self.best_index_])
        self.posterior_weights_ = self.gp_.weights(self.posterior_draws)
        if self.ensemble:
            ids = np.argsort(-self.posterior_weights_, kind="stable")[: self.ensemble_size]
            ids = ids[self.posterior_weights_[ids] > 0]
            weights = self.posterior_weights_[ids]
            self.weights_ = weights / weights.sum()
        else:
            ids = np.array([self.best_index_])
            self.weights_ = np.ones(1)
        self.ensemble_indices_ = ids
        self.oof_proba_ = np.average([oof[i] for i in ids], axis=0, weights=self.weights_)
        self.ensemble_score_ = float(
            np.mean(
                [
                    scores(y[t], self.oof_proba_[t], take(target, t), self.cause)[self.metric]
                    for _, t in splits
                ]
            )
        )
        fitted = {}
        for i in dict.fromkeys([self.best_index_, *ids]):
            fitted[i] = incumbent[i] if i in incumbent else refit(i)
        self.best_model_ = fitted[self.best_index_]
        self.models_ = [fitted[i] for i in ids]
        if self.failures_:
            warnings.warn(
                f"{len(self.failures_)} pipelines failed. See failures_ for details.",
                RuntimeWarning,
            )
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "models_")
        with threadpool_limits(limits=1):
            return np.average(
                [m.predict_proba(X) for m in self.models_], weights=self.weights_, axis=0
            )

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]

    def predict_risk(self, X):
        if self.horizon is None:
            raise ValueError("Set horizon for fixed-time risk")
        return self.predict_proba(X)[:, 1]

    def explain(self, X, *, class_label=None, **kwargs):
        from .explain import RuleInterpreter

        if class_label is None and len(self.classes_) != 2:
            raise ValueError("Choose a class_label for multiclass explanations")
        idx = 1 if class_label is None else list(self.classes_).index(class_label)
        return RuleInterpreter(**kwargs).fit(X, np.clip(self.predict_proba(X)[:, idx], 0.0, 1.0))
