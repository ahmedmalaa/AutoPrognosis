import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression


class Sigmoid:
    """Platt scaling with smoothed targets."""

    def fit(self, p, y):
        n = y.sum()
        target = np.where(y, (n + 1) / (n + 2), 1 / (len(y) - n + 2))
        design = np.column_stack([p, np.ones(len(y))])

        def objective(w):
            scores = design @ w
            return np.sum(np.logaddexp(0, scores) - scores * target), design.T @ (
                expit(scores) - target
            )

        result = minimize(objective, np.zeros(2), jac=True, method="L-BFGS-B")
        if not result.success:
            raise ValueError(result.message)
        self.coef_ = result.x
        return self

    def predict(self, p):
        return expit(p * self.coef_[0] + self.coef_[1])


class Calibrator:
    def __init__(self, method):
        self.method = method

    def fit(self, p, y):
        self.indices_ = [1] if p.shape[1] == 2 else list(range(p.shape[1]))
        self.models_ = []
        for i in self.indices_:
            model = (
                Sigmoid() if self.method == "sigmoid" else IsotonicRegression(out_of_bounds="clip")
            )
            self.models_.append(model.fit(p[:, i], y == i))
        return self

    def transform(self, p):
        calibrated = np.column_stack(
            [model.predict(p[:, i]) for i, model in zip(self.indices_, self.models_)]
        )
        if p.shape[1] == 2:
            return np.column_stack([1.0 - calibrated[:, 0], calibrated[:, 0]])
        total = calibrated.sum(axis=1, keepdims=True)
        return np.divide(calibrated, total, out=p.copy(), where=total > 0)
