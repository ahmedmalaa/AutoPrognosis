from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.spatial.distance import cdist
from scipy.special import gammaln, ndtr

from .space import ALL, PipelineConfig, variants


@dataclass
class Prior:
    components: int = 3
    gamma: float    = 2.0
    mean: float     = 0.7
    signal: float   = 0.12
    noise: float    = 0.035
    length: float   = 1.5
    offsets: dict   = field(default_factory=dict)

    def expectation(self, configs):
        return np.array([self.mean + self.offsets.get(c.predictor, 0.0) for c in configs])


def embedding(configs, keys, first=0):
    blocks = []
    for stage, name in keys:
        grid  = ALL[stage][name]
        width = 1 + sum(
            len(g) if any(isinstance(v, (str, bool)) or v is None for v in g) else 1
            for g in grid.values()
        )
        block = np.zeros((len(configs), width))
        if stage >= first:
            for i, c in enumerate(configs):
                if c.names[stage] != name:
                    continue
                block[i, 0] = 1.0
                pos = 1
                for param, value in c.options(stage).items():
                    g = grid[param]
                    if any(isinstance(v, (str, bool)) or v is None for v in g):
                        block[i, pos + g.index(value)] = 1 / np.sqrt(2.0)
                        pos += len(g)
                    else:
                        block[i, pos] = (value - min(g)) / (max(g) - min(g))
                        pos += 1
        blocks.append(block)
    return blocks


def distances(a, b):
    return np.stack([cdist(x, y, metric="sqeuclidean") for x, y in zip(a, b)])


def components(dists, z, m):
    return np.stack([dists[z == j].sum(axis=0) for j in range(m)])


def gram(grouped, prior):
    return (
        prior.signal**2 / prior.components * np.exp(-0.5 * np.maximum(grouped, 0) / prior.length**2)
    )


def likelihood(K, residual, noise):
    
    A                      = K.copy()
    A.flat[:: len(A) + 1] += noise**2 + 1e-10
    L                      = cho_factor(A, lower=True, check_finite=False)
    alpha                  = cho_solve(L, residual, check_finite=False)
    ll                     = -0.5 * (residual @ alpha + len(A) * np.log(2 * np.pi)) - np.log(np.diag(L[0])).sum()
    
    return float(ll), L, alpha


class StructuredGP:
    def __init__(self, configs, scores, domains, prior, rng):
        
        self.configs   = configs
        self.keys      = [(i, name) for i, names in enumerate(domains) for name in names]
        self.stage     = np.array([s for s, _ in self.keys])
        self.X         = embedding(configs, self.keys)
        self.distances = distances(self.X, self.X)
        self.prior     = prior
        self.y         = np.asarray(scores)
        self.residual  = self.y - self.prior.expectation(configs)
        self.rng       = rng

    def log_posterior(self, z):
        
        p      = self.prior
        K      = gram(components(self.distances, z, p.components), p).sum(0)
        ll     = likelihood(K, self.residual, p.noise)[0]
        # Constants independent of z cancel for fixed M and gamma.
        counts = [np.bincount(z[self.stage == s], minlength=p.components) for s in range(4)]
        
        return ll + gammaln(np.array(counts) + p.gamma).sum()

    def sample(self, sweeps, burn, start=None):
        if not 0 <= burn < sweeps:
            raise ValueError("Expected 0 <= burn_in < sweeps")
            
        p = self.prior
        m = p.components
        z = (
            self.rng.integers(m, size=len(self.keys))
            if start is None
            else np.array(start, copy=True)
        )
        grouped = components(self.distances, z, m)
        samples = []
        
        for sweep in range(sweeps):
            for i in self.rng.permutation(len(z)):
                block = self.distances[i]
                grouped[z[i]] -= block
                z[i] = -1
                others = z[(self.stage == self.stage[i]) & (z >= 0)]
                logits = np.log(np.bincount(others, minlength=m) + p.gamma)
                if block.any() and m > 1:
                    base = gram(grouped, p)
                    delta = gram(grouped + block, p) - base
                    total = base.sum(0)
                    for j in range(m):
                        logits[j] += likelihood(total + delta[j], self.residual, p.noise)[0]
                z[i] = np.argmax(logits + self.rng.gumbel(size=m))
                grouped[z[i]] += block
            if sweep >= burn:
                samples.append(z.copy())
        self.samples_ = np.array(samples)
        return self.condition(max(samples, key=self.log_posterior))

    def condition(self, z):
        p = self.prior
        self.map_ = np.array(z, copy=True)
        if not hasattr(self, "samples_"):
            self.samples_ = self.map_[None, :]
        self.K_ = gram(components(self.distances, self.map_, p.components), p).sum(0)
        _, self.L_, self.alpha_ = likelihood(self.K_, self.residual, p.noise)
        return self

    def acquisition(self, choices, first, beta, kind="ucb"):
        p = self.prior
        X = embedding(choices, self.keys, first)
        cross = gram(components(distances(X, self.X), self.map_, p.components), p)
        mu = p.expectation(choices) if first <= 2 else np.full(len(choices), p.mean)
        mu += cross.sum(0) @ self.alpha_
        if kind == "ucb":
            # Each component is conditioned on the joint observation covariance.
            std = np.zeros(len(choices))
            for sub in cross:
                v = solve_triangular(self.L_[0], sub.T, lower=True, check_finite=False)
                std += np.sqrt(np.maximum(0.0, p.signal**2 / p.components - (v * v).sum(0)))
            return mu + beta * std
        v = solve_triangular(self.L_[0], cross.sum(0).T, lower=True, check_finite=False)
        sd = np.sqrt(np.maximum(1e-14, p.signal**2 - (v * v).sum(0)))
        delta = mu - self.y.max()
        z = delta / sd
        if kind == "mpi":
            return ndtr(z)
        if kind == "ei":
            return delta * ndtr(z) + sd * np.exp(-z * z / 2) / np.sqrt(2 * np.pi)
        raise ValueError("Unknown acquisition")

    def propose(self, domains, excluded, batch_size, beta, draws, kind="ucb"):
        """Notes to self //\\\//\\..//\\
        Rank suffixesby first calibration -> prediction -> preprocessing -> imputation.
        then branch on predictor component & backtrack when the
        best suffix admits no unseen configuration.
        """
        candidates = [list(variants(i, names, self.rng, draws)) for i, names in enumerate(domains)]

        def ranked(i, suffix):
            
            configs = []
            
            for name, params in candidates[i]:
                
                names    = list(suffix.names)
                names[i] = name
                
                configs.append(PipelineConfig(*names, params={**dict(suffix.params), **params}))
                
            scores = self.acquisition(configs, i, beta, kind)
            
            return [configs[j] for j in np.argsort(-scores, kind="stable")]

        groups   = {name: self.map_[i] for i, (stage, name) in enumerate(self.keys) if stage == 2}
        selected = {}
        limit    = min(batch_size, len(set(groups.values())))
        
        for c in ranked(3, PipelineConfig()):
            for pred in ranked(2, c):
                group = groups[pred.predictor]
                if group in selected:
                    continue
                for feature in ranked(1, pred):
                    fresh = next((cfg for cfg in ranked(0, feature) if cfg not in excluded), None)
                    if fresh is not None:
                        selected[group] = fresh
                        break
                if len(selected) == limit:
                    return list(selected.values())
        return list(selected.values())

    def weights(self, draws):
        
        p    = self.prior
        wins = np.zeros(len(self.y))
        
        for z, count in zip(
            self.samples_,
            self.rng.multinomial(draws, np.full(len(self.samples_), 1 / len(self.samples_))),
        ):
            if not count:
                continue
            K           = gram(components(self.distances, z, p.components), p).sum(0)
            _, L, a     = likelihood(K, self.residual, p.noise)
            
            mean        = p.expectation(self.configs) + K @ a
            cov         = K - K @ cho_solve(L, K, check_finite=False)
            factor      = np.linalg.cholesky((cov + cov.T) / 2 + np.eye(len(cov)) * 1e-10)
            simulations = mean[:, None] + factor @ self.rng.standard_normal((len(mean), count))
            wins       += np.bincount(simulations.argmax(0), minlength=len(mean))
        return wins / draws
