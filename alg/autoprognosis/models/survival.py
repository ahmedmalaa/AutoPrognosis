import numpy as np
from scipy.optimize import minimize


def outcomes(time, status, horizon, cause):
    t, s = np.asarray(time, dtype=float), np.asarray(status, dtype=float)
    if (
        t.ndim != 1
        or s.shape != t.shape
        or not np.isfinite(t).all()
        or (t <= 0).any()
        or not np.isfinite(s).all()
        or (s < 0).any()
        or (s != s.astype(int)).any()
        or not np.isfinite(horizon)
        or horizon <= 0
        or cause <= 0
        or int(cause) != cause
    ):
        raise ValueError(
            "Use positive times, a positive horizon and integer event codes (0 = censored)"
        )
    labels = ((s == cause) & (t <= horizon)).astype(int)
    labels[(s == 0) & (t < horizon)] = -1
    return labels, np.column_stack([t, s])


class FineGray:
    """IPCW Fine–Gray regression. Breslow ties and a marginal censoring KM."""

    def __init__(self, cause=1, penalty=1e-5):
        self.cause = cause
        self.penalty = penalty

    def fit(self, X, target):
        t, s = target.T
        event = s == self.cause
        if not event.any():
            raise ValueError("No events of interest")
        # Sums over unique times make each likelihood evaluation linear in n.
        times, idx, count = np.unique(t, return_inverse=True, return_counts=True)
        risk = count[::-1].cumsum()[::-1]
        censor = np.bincount(idx, weights=s == 0)
        G = np.r_[1.0, np.cumprod(1.0 - censor / risk)[:-1]]
        competing = (s != 0) & ~event
        if (G <= 0).any():
            raise ValueError("Censoring weights are undefined")
        deaths = np.bincount(idx, weights=event)

        def denominator(values):
            totals = np.bincount(idx, weights=values)
            retained = np.bincount(idx, weights=values * competing / G[idx])
            return totals[::-1].cumsum()[::-1] + G * np.r_[0.0, retained.cumsum()[:-1]]

        def objective(beta):
            eta = X @ beta
            shift = eta.max()
            r = np.exp(eta - shift)
            denom = np.maximum(denominator(r), 1e-300)
            loss = deaths @ (np.log(denom) + shift) - eta[event].sum()
            d = deaths / denom
            # Previously competing subjects stay in the risk set with G(t)/G(T_i).
            future = np.r_[(d * G)[::-1].cumsum()[::-1][1:], 0.0]
            mass = d.cumsum()[idx] + competing * future[idx] / G[idx]
            grad = X.T @ (r * mass - event)
            return loss + 0.5 * self.penalty * (beta @ beta), grad + self.penalty * beta

        res = minimize(
            objective, np.zeros(X.shape[1]), method="L-BFGS-B", jac=True, options={"maxiter": 500}
        )
        if not res.success:
            raise ValueError(f"Fine-Gray optimization failed: {res.message}")
        self.coef_ = res.x
        self.times_ = times
        self.baseline_ = np.cumsum(deaths / denominator(np.exp(np.clip(X @ res.x, -500, 500))))
        return self

    def risk(self, X, horizon):
        pos = np.searchsorted(self.times_, horizon, side="right")
        H = self.baseline_[pos - 1] if pos else 0.0
        return -np.expm1(-H * np.exp(np.clip(X @ self.coef_, -500, 500)))


class SurvivalEstimator:
    def __init__(self, config, horizon, cause, seed):
        self.config, self.horizon, self.cause, self.seed = config, horizon, cause, seed

    def fit(self, X, target):
        name = self.config.predictor
        if name == "fine_gray":
            self.model = FineGray(self.cause).fit(X, target)
            return self
        from sksurv.ensemble import RandomSurvivalForest
        from sksurv.linear_model import CoxPHSurvivalAnalysis
        from sksurv.util import Surv

        if name == "cox":
            self.model = CoxPHSurvivalAnalysis(alpha=1e-4)
        else:
            self.model = RandomSurvivalForest(
                random_state=self.seed, n_jobs=1, **self.config.options(2)
            )
        self.model.fit(X, Surv.from_arrays(target[:, 1] == self.cause, target[:, 0]))
        return self

    def predict_proba(self, X):
        if isinstance(self.model, FineGray):
            risk = self.model.risk(X, self.horizon)
        else:
            t = min(self.horizon, self.model.unique_times_[-1])
            risk = 1.0 - np.array([f(t) for f in self.model.predict_survival_function(X)])
        return np.column_stack([1.0 - risk, risk])
