"""Synthetic data for temporal and right-censored outcomes."""

import numpy as np
from autoprognosis import AutoPrognosisClassifier, TemporalClassifier

rng       = np.random.default_rng(42)
sequences = rng.normal(size=(100, 6, 4))
labels    = (np.roll(sequences[:, :, 0], 1, axis=1) > 0).astype(int)

temporal = TemporalClassifier(
    window=3,
    lead=1,
    predictors=("logistic", "knn"),
    n_initial=2,
    n_iter=1,
    imputers=("median",),
    preprocessors=("none",),
    random_state=5,
)

temporal.fit(sequences[:80], labels[:80])
print("One future prediction per subject", temporal.predict_proba(sequences[80:]).shape)

X          = rng.normal(size=(240, 6))
time       = rng.uniform(0.1, 10, len(X))
events     = rng.choice([0, 1, 2], len(X), p=[0.2, 0.5, 0.3])
risk_model = AutoPrognosisClassifier(
    horizon=5,
    cause=1,
    metric="aucroc",
    n_initial=4,
    n_iter=1,
    predictors=("logistic", "cox", "survival_forest", "fine_gray"),
    imputers=("median",),
    preprocessors=("none",),
    random_state=5,
)

risk_model.fit(X[:200], events[:200], time=time[:200])
print("Example risk estimates at time 5", risk_model.predict_risk(X[200:205]))
