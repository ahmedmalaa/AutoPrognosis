"""Native search budgets, including a stalled fit after a successful refit."""

import pickle
import time

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.exceptions import NotFittedError

from autoprognosis import AutoPrognosisClassifier


class SlowAfterCheckpoint(AutoPrognosisClassifier):
    def _fit(self, *args, checkpoint, **kwargs):
        def pause(state):
            checkpoint(state)
            time.sleep(60)

        return super()._fit(*args, checkpoint=pause, **kwargs)


def search(cls=AutoPrognosisClassifier):
    return cls(
        cv=2,
        n_initial=2,
        n_iter=2,
        random_state=18,
        n_jobs=2,
        imputers=("median",),
        preprocessors=("none",),
        predictors=("logistic", "decision_tree"),
        calibrators=("none",),
    )


@pytest.fixture
def iris():
    return load_iris(as_frame=True, return_X_y=True)


def test_generous_budget_reproduces_unlimited_search(iris):
    X, y = iris
    ordinary = search().fit(X, y)
    timed = search()
    assert timed.fit(X, y, time_limit=60) is timed
    assert not timed.time_limit_reached_
    assert timed.configs_ == ordinary.configs_
    assert timed.decompositions_ == ordinary.decompositions_
    np.testing.assert_allclose(timed.posterior_weights_, ordinary.posterior_weights_)
    np.testing.assert_allclose(timed.predict_proba(X), ordinary.predict_proba(X))


def test_native_search_reserves_time_for_final_refits(iris):
    X, y = iris
    model = search()
    # Exercise the search's own stopping rule without a real-time race.
    model._fit(X, y, None, None, None, deadline=0.0)
    assert model.time_limit_reached_
    assert len(model.history_) == model.n_initial
    assert len(model.decompositions_) == 1
    assert model.posterior_weights_ is not None
    np.testing.assert_allclose(model.predict_proba(X).sum(axis=1), 1.0)


def test_blocked_estimator_returns_a_refitted_pipeline(iris):
    X, y = iris
    model = search(SlowAfterCheckpoint)
    start = time.monotonic()
    model.fit(X, y, time_limit=8)
    assert time.monotonic() - start < 8.5
    assert model.time_limit_reached_
    assert model.posterior_weights_ is None
    assert model.best_model_ is model.models_[0]
    assert model.ensemble_score_ == model.history_[0][model.metric]
    np.testing.assert_allclose(model.weights_, [1.0])
    np.testing.assert_allclose(model.oof_proba_.sum(axis=1), 1.0)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(restored.predict_proba(X), model.best_model_.predict_proba(X))


def test_timeout_does_not_reuse_an_earlier_fit(iris):
    X, y = iris
    model = search().fit(X, y)
    with pytest.raises(TimeoutError):
        model.fit(X, y, time_limit=0.001)
    with pytest.raises(NotFittedError):
        model.predict_proba(X)


def test_worker_memory_budget(iris):
    X, y = iris
    with pytest.raises(MemoryError, match="memory budget"):
        search().fit(X, y, memory_limit=0.001, time_limit=30)


@pytest.mark.parametrize("key", ["time_limit", "memory_limit"])
@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), True])
def test_invalid_limits(iris, key, value):
    with pytest.raises(ValueError, match=key):
        search().fit(*iris, **{key: value})
