"""Empirical Bayes approach to meta-learning"""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.decomposition import PCA

from .kernel import Prior, components, distances, embedding, likelihood
from .models.stages import Encoder, frame

# //\\//\\//\\//\\ add meta-features here 

CLINICAL = (
    "lab_tests",
    "vital_signs",
    "longitudinal",
    "survival",
    "hematology",
    "icd10",
    "icd9",
    "repeated_measures",
    "icd10_count",
    "icd10_entropy",
    "clinical_notes",
    "prescriptions",
    "imaging",
    "diagnoses",
    "censoring_rate",
)
SUMMARY = ("min", "mean", "max", "std")
GROUPS = (
    "missing_by_class",
    "skewness",
    "kurtosis",
    "abs_mean",
    "deviation",
    "unique_ratio",
    "missing_by_row",
)
STATISTICAL = (
    "entropy",
    "imbalance",
    "rows",
    "features",
    "incomplete_features",
    "missing_cells",
    "binary",
    "numeric",
    "categorical",
    "incomplete_fraction",
    "missing_fraction",
    "pca_95",
) + tuple(f"{g}_{s}" for g in GROUPS for s in SUMMARY)
FEATURES = STATISTICAL + CLINICAL


def meta_features(X, y, clinical=None):

    X = frame(X)
    y = np.asarray(y)
    
    if len(y) != len(X) or len(y) == 0:
        raise ValueError("Expected a nonempty matching target")
        
    clinical = {} if clinical is None else dict(clinical)
    
    if set(clinical) - set(CLINICAL):
        raise ValueError(f"Unknown clinical descriptors: {set(clinical) - set(CLINICAL)}")
        
    n, d       = X.shape
    missing    = X.isna().to_numpy()
    incomplete = missing.any(0)
    distinct   = X.nunique().to_numpy()
    
    isnum = np.array(
        [
            np.issubdtype(t, np.number) if isinstance(t, np.dtype) else t.kind in "iuf"
            for t in X.dtypes
        ]
    )
    
    _, codes, counts = np.unique(y, return_inverse=True, return_counts=True)
    probs            = counts / n
    A                = Encoder().fit(X).transform(X)
    mean             = np.nansum(A, axis=0) / np.maximum(1, (~missing).sum(0))
    Z                = np.where(missing, 0.0, A - mean)
    sd               = np.sqrt((Z * Z).sum(0) / np.maximum(1, (~missing).sum(0)))
    Z               /= np.where(sd > 1e-12, sd, 1.0)
    denom            = np.maximum(1, (~missing).sum(0))
    k                = PCA(n_components=0.95, svd_solver="full").fit(Z).n_components_ if n > 1 and Z.any() else 0
    
    stats = [
        -probs @ np.log(probs),
        probs.min() / probs.max(),
        n,
        d,
        incomplete.sum(),
        missing.sum(),
        (distinct == 2).sum(),
        isnum.sum(),
        (~isnum).sum(),
        incomplete.mean(),
        missing.mean(),
        k,
    ]
    for data in (
        [missing[codes == c].mean() for c in range(len(probs))],
        (Z**3).sum(0) / denom,
        (Z**4).sum(0) / denom - 3,
        np.abs(mean),
        sd,
        distinct / n,
        missing.mean(1),
    ):
        stats.extend([np.min(data), np.mean(data), np.max(data), np.std(data)])
    values = np.array(stats + [clinical.get(name, 0.0) for name in CLINICAL], dtype=float)
    if len(values) != len(FEATURES) or not np.isfinite(values).all():
        raise ValueError("Meta-features must be finite")
    return dict(zip(FEATURES, values.tolist()))


def fit_prior(configs, scores, random_state=0, particles=12):

    y = np.asarray(scores, dtype=float)
    if len(y) != len(configs) or len(y) < 3 or not np.isfinite(y).all():
        raise ValueError("Provide at least three finite pipeline evaluations")
    keys   = sorted({(s, n) for c in configs for s, n in enumerate(c.names)})
    blocks = embedding(configs, keys)
    dist   = distances(blocks, blocks)
    labels, idx = np.unique([c.predictor for c in configs], return_inverse=True)
    indicators  = np.eye(len(labels))[idx]
    same   = indicators @ indicators.T
    rng    = np.random.default_rng(random_state)
    best   = -np.inf
    scale  = max(y.std(), 0.01)
    
    for m in (1, 2, 3, 4):
        for gamma in (1.0,) if m == 1 else (0.3, 2.0, 10.0):
            draws = []
            for _ in range(particles if m > 1 else 1):
                alpha = rng.dirichlet(np.full(m, gamma), size=4)
                z = np.array([rng.choice(m, p=alpha[s]) for s, _ in keys])
                draws.append(components(dist, z, m))
            draws = np.stack(draws)

            def evidence(vector, details=False):
                mean, signal, noise, length, between = vector
                residual = y - mean
                Ks = signal**2 * np.exp(-0.5 * draws / length**2).mean(axis=1) + between**2 * same
                results = [likelihood(K, residual, noise) for K in Ks]
                ll = [r[0] for r in results]
                if details:
                    effects = (
                        between**2
                        * indicators.T
                        @ (softmax(ll) @ np.array([r[2] for r in results]))
                    )
                    return dict(zip(labels.tolist(), effects.tolist()))
                return np.log(len(ll)) - logsumexp(ll)

            solution = minimize(
                evidence,
                [y.mean(), scale, 0.25 * scale, 1.5, 0.5 * scale],
                method="L-BFGS-B",
                bounds=[
                    (y.min() - scale, y.max() + scale),
                    (0.001, 3 * scale),
                    (0.003, 2 * scale),
                    (0.3, 6.0),
                    (0.001, 3 * scale),
                ],
                options={"maxiter": 60},
            )
            if np.isfinite(solution.fun) and -solution.fun > best:
                best = float(-solution.fun)
                mean, signal, noise, length, _ = solution.x.tolist()
                prior = Prior(m, gamma, mean, signal, noise, length, evidence(solution.x, True))
    if not np.isfinite(best):
        raise ValueError("No finite empirical Bayes estimate")
    return asdict(prior), best


class MetaPrior:
    def __init__(self, records):
        if not records:
            raise ValueError("The prior needs at least one cohort")
        self.records = records

    def save(self, path):
        Path(path).write_text(
            json.dumps(
                {"version": 1, "features": FEATURES, "records": self.records},
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )

    @classmethod
    def load(cls, path="benchmark"):
        if path == "benchmark":
            # The scaled prior adds OpenML datasets to the original benchmark cohorts.
            scaled = cls.load(Path(__file__).with_name("priors") / "scaled.json")
            return cls([row for row in scaled.records if "openml_id" not in row])
        data = json.loads(Path(path).read_text())
        if data.get("version") != 1 or tuple(data["features"]) != FEATURES:
            raise ValueError("Unsupported meta-prior feature schema")
        return cls(data["records"])

    def transfer(self, features, metric="aucroc", weighting="inverse"):
        rows = [r for r in self.records if metric in r["priors"]]
        if not rows:
            raise ValueError(f"No source histories for {metric}")
        source = np.array([[row["features"][k] for k in FEATURES] for row in rows])
        query = np.array([features[k] for k in FEATURES])
        scale = source.std(0)
        if weighting == "distance":
            distance = np.abs(source - query).sum(1)
            weights = distance if distance.any() else np.ones(len(rows))
        elif weighting == "inverse":
            distance = np.abs((source - query) / np.where(scale > 1e-10, scale, 1.0)).sum(1)
            weights = 1.0 / (1e-8 + distance)
        else:
            raise ValueError("weighting must be 'distance' or 'inverse'")
        weights = weights / weights.sum()
        params = [r["priors"][metric] for r in rows]
        avg = {
            key: float(weights @ [p[key] for p in params])
            for key in ("components", "mean", "signal", "noise", "length", "gamma")
        }
        avg["components"] = max(1, round(avg["components"]))
        names = sorted(set().union(*(p["offsets"] for p in params)))
        avg["offsets"] = {
            name: float(weights @ [p["offsets"].get(name, 0.0) for p in params]) for name in names
        }
        if min(avg[k] for k in ("signal", "noise", "length", "gamma")) <= 0:
            raise ValueError("Invalid GP hyperparameters")
        return Prior(**avg), dict(zip([r["dataset"] for r in rows], weights.tolist()))
