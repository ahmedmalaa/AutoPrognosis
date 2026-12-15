"""//\\//\\//\\

note to self: replace GPyOpt to avoid cost function is ignored! error for LCB acq.
"""

import copy
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autoprognosis.models.classifiers import classifier_get_xtr_arg, classifier_set_xtr_arg
from autoprognosis.models.stages import frame
from autoprognosis.search import AutoPrognosisClassifier, scores

nmax_model = 0


class evaluate:
    def __init__(self):
        self.m_metric = "aucroc"

    def set_metric(self, metric):
        if metric not in ("aucroc", "aucprc", "accuracy", "neg_log_loss"):
            raise ValueError(metric)
        self.m_metric = metric

    def get_metric(self):
        return self.m_metric

    def score(self, y_test, y_pred, y_pred_proba):
        return self.score_proba(y_test, y_pred_proba)

    def score_proba(self, y_test, y_pred_proba):
        return self._scores(y_test, y_pred_proba)[self.m_metric]

    @staticmethod
    def _scores(y, p):
        return scores(LabelEncoder().fit_transform(np.ravel(y)), np.asarray(p))

    def roc_auc_score(self, y, p):
        return self._scores(y, p)["aucroc"]

    def average_precision_score(self, y, p):
        return self._scores(y, p)["aucprc"]

    def accuracy_score(self, y_true, y_pred, y_pred_proba):
        return self._scores(y_true, y_pred_proba)["accuracy"]


def set_xtr_arg(xtr):
    classifier_set_xtr_arg(xtr)


def get_xtr_arg():
    return classifier_get_xtr_arg()


def show_xtr_arg():
    print(get_xtr_arg())


class AutoPrognosis_Classifier:
    def __init__(
        self,
        CV=5,
        num_iter=5,
        kernel_freq=1,
        ensemble=True,
        ensemble_size=10,
        Gibbs_iter=8,
        burn_in=3,
        num_components=None,
        is_nan=True,
        metric="aucroc",
        acquisition_type="LCB",
        **kwargs,
    ):
        self.CV = CV
        self.num_iter = num_iter
        self.kernel_freq = kernel_freq
        self.ensemble = bool(ensemble)
        self.ensemble_size = ensemble_size
        self.Gibbs_iter = Gibbs_iter
        self.burn_in = burn_in
        self.num_components = num_components
        self.is_nan = kwargs.pop("isnan", is_nan)
        self.metric = metric
        self.acquisition_type = acquisition_type
        self.name = "autoprognosis_clf"
        self.is_pred_proba = True
        self.scores_ = []
        if nmax_model in (1, 2):
            kwargs.setdefault("imputers", ("mean",) if self.is_nan else ("none",))
        if nmax_model == 1:
            kwargs.setdefault("preprocessors", ("none",))
        acquisition = acquisition_type.lower()
        self.estimator = AutoPrognosisClassifier(
            cv=CV,
            n_iter=num_iter,
            kernel_freq=kernel_freq,
            ensemble=ensemble,
            ensemble_size=ensemble_size,
            sweeps=Gibbs_iter,
            burn_in=burn_in,
            components=num_components,
            metric=metric,
            acquisition="ucb" if acquisition == "lcb" else acquisition,
            **kwargs,
        )

    def fit(self, X, Y, **kwargs):
        e = self.estimator.fit(X, np.ravel(Y), **kwargs)
        self.classes_ = e.classes_
        self.model = e.best_model_
        self.ensemble_models = e.models_
        self.ensemble_weights = e.weights_
        self.ensemble_score = -e.ensemble_score_
        self.scores_ = [-v[self.metric] for v in e.history_]
        self.eva_prop_ = []
        for c, row in zip(e.configs_, e.history_):
            self.eva_prop_.append(
                dict(
                    row,
                    name=c.predictor,
                    model=c.name,
                    iter=row["iteration"],
                    hyperparameter_properties=[
                        {"name": c.predictor, "hyperparameters": {"model": str(c.to_dict())}}
                    ],
                )
            )
        return self.eva_prop_

    def predict(self, X):
        return self.model.predict_proba(X), self.estimator.predict_proba(X)

    def predict_proba(self, X):
        return self.estimator.predict_proba(X)

    def explain(self, X, **kwargs):
        return self.estimator.explain(X, **kwargs)

    def get_weights(self):
        return self.ensemble_weights.copy()

    def visualize_data(self, X):
        try:
            from pivottablejs import pivot_ui
        except ImportError:
            return frame(X).describe(include="all")
        return pivot_ui(X)

    def APReport(self):
        e = self.estimator
        return dict(
            best_score_single_pipeline=e.best_score_,
            model_names_single_pipeline=self.model.name,
            ensemble_score=e.ensemble_score_,
            ensemble_pipelines=[m.name for m in e.models_],
            ensemble_pipelines_weight=e.weights_.tolist(),
            optimisation_metric=self.metric,
            kernel_members=e.decompositions_[-1],
            source_weights=e.source_weights_,
            failures=e.failures_,
        )


def predict_ens(X, models_, W):
    return np.average(
        [m.predict_proba(X) if hasattr(m, "predict_proba") else m.predict(X) for m in models_],
        weights=np.ravel(W),
        axis=0,
    )


def evaluate_ens(X, Y, model_input, n_folds, visualize=False):
    X = frame(X)
    Y = np.ravel(Y)
    split = StratifiedKFold(n_splits=n_folds)
    score_d = {k: {"roc_lst": [], "prc_lst": []} for k in ["clf", "clf_ens"]}
    history = []
    metric = []
    for train, test in split.split(X, Y):
        model = copy.deepcopy(model_input)
        history.append(model.fit(X.iloc[train], Y[train]))
        fold = []
        for key, p in zip(score_d, model.predict(X.iloc[test])):
            summary = evaluate._scores(Y[test], p)
            for name, short in (("aucroc", "roc"), ("aucprc", "prc")):
                score_d[key][short + "_cur"] = summary[name]
                score_d[key][short + "_lst"].append(summary[name])
            fold.append(summary[model.metric])
        metric.append(fold)

    def report(values):
        return float(values.mean()), float(1.96 * values.std() / np.sqrt(n_folds))

    single, ensemble = map(report, np.asarray(metric).T)
    if visualize:
        print("Single pipeline", single, "Ensemble", ensemble)
    return single, ensemble, score_d, model, history


def evaluate_clf(X, Y, model_input, n_folds, visualize=False):
    single, _, d, _, _ = evaluate_ens(X, Y, model_input, n_folds, visualize)
    return single, {
        "aucroc": float(np.mean(d["clf"]["roc_lst"])),
        "aucprc": float(np.mean(d["clf"]["prc_lst"])),
        "name": model_input.name,
        "cv": n_folds,
    }
