import numpy as np
import pandas as pd

from .search import AutoPrognosisClassifier


class TemporalClassifier:
    def __init__(self, window=3, lead=1, **kwargs):
        self.window = window
        self.lead = lead
        self.kwargs = kwargs

    def _windows(self, X):
        X = np.asarray(X)
        if X.ndim != 3 or self.window < 1 or self.lead < 0 or X.shape[1] < self.window:
            raise ValueError(
                "Expected (subjects, visits, features), a positive window and nonnegative lead"
            )
        windows = np.lib.stride_tricks.sliding_window_view(X, self.window, axis=1).swapaxes(-1, -2)
        return windows.reshape(*windows.shape[:2], -1)

    def fit(self, X, y, *, clinical=None):
        windows = self._windows(X)
        y = np.asarray(y)
        n, t, _ = np.shape(X)
        if y.shape == (n, t):
            length = windows.shape[1] - self.lead
            if length < 1:
                raise ValueError("No complete windows at this lead")
            windows = windows[:, :length]
            y = y[:, self.window - 1 + self.lead :]
        elif y.shape == (n,):
            # A single outcome is assumed to be recorded after the last visit.
            windows = windows[:, [-1]]
        else:
            raise ValueError("Supply one outcome per subject or per visit")
        groups = np.repeat(np.arange(n), windows.shape[1])
        y = y.ravel()
        valid = ~pd.isna(y)
        self.subjects_ = groups[valid]
        info = dict(clinical or {})
        info.update(longitudinal=1, repeated_measures=t)
        self.model_ = AutoPrognosisClassifier(**self.kwargs).fit(
            windows.reshape(len(y), -1)[valid], y[valid], groups=self.subjects_, clinical=info
        )
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X, *, all_windows=False):
        windows = self._windows(X)
        if not all_windows:
            return self.model_.predict_proba(windows[:, -1])
        p = self.model_.predict_proba(windows.reshape(-1, windows.shape[-1]))
        return p.reshape(*windows.shape[:2], -1)

    def predict(self, X, *, all_windows=False):
        return self.classes_[self.predict_proba(X, all_windows=all_windows).argmax(-1)]
