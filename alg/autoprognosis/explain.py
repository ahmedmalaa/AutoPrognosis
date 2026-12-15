import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import betaln, expit

from .models.stages import frame


@dataclass(frozen=True)
class Condition:
    feature: object
    op: str
    value: object = None

    def mask(self, X):
        s = X[self.feature]
        if self.op == "missing":
            return s.isna().to_numpy()
        compare = {"<=": s.le, ">": s.gt, "==": s.eq}
        return compare[self.op](self.value).fillna(False).to_numpy(dtype=bool)

    def __str__(self):
        if self.op == "missing":
            return f"{self.feature} is missing"
        return f"{self.feature} {self.op} {self.value!r}"


@dataclass(frozen=True)
class Rule:
    conditions: tuple
    stratum: str
    support: int
    confidence: float
    posterior: float
    lift: float

    def mask(self, X):
        return np.logical_and.reduce([condition.mask(X) for condition in self.conditions])

    def __str__(self):
        return " AND ".join(map(str, self.conditions)) + f" => {self.stratum}"


class RuleInterpreter:

    def __init__(
        self,
        *,
        cuts=(0.25, 0.75),
        strata=("low", "intermediate", "high"),
        min_support=0.05,
        max_length=3,
        beam_width=32,
        top_k=3,
        prior=0.1,
        rule_priors=None,
        thresholds=None,
    ):
        self.cuts = tuple(cuts)
        self.strata = tuple(strata)
        self.min_support = min_support
        self.max_length = max_length
        self.beam_width = beam_width
        self.top_k = top_k
        self.prior = prior
        self.rule_priors = rule_priors or {}
        self.thresholds = thresholds or {}

    def _conditions(self, X):
        for col, s in X.items():
            if s.isna().any():
                yield Condition(col, "missing")
            clean = s.dropna()
            if clean.empty:
                continue
            if col in self.thresholds or (pd.api.types.is_numeric_dtype(s) and clean.nunique() > 2):
                cuts = self.thresholds.get(col)
                if cuts is None:
                    cuts = np.unique(np.quantile(clean.astype(float), [0.25, 0.5, 0.75]))
                for value in cuts:
                    for op in ("<=", ">"):
                        yield Condition(col, op, float(value))
            else:
                for value in clean.value_counts().head(20).index.tolist():
                    yield Condition(col, "==", value)
        for conditions, _ in self.rule_priors:
            yield from conditions

    def fit(self, X, risk):
        X = frame(X)
        self.columns_ = X.columns
        risk = np.asarray(risk, dtype=float)
        if (
            risk.shape != (len(X),)
            or not len(X)
            or not np.isfinite(risk).all()
            or np.any((risk < 0) | (risk > 1))
            or len(self.cuts) + 1 != len(self.strata)
            or len(set(self.strata)) != len(self.strata)
            or not (np.diff([0, *self.cuts, 1]) > 0).all()
            or not 0 < self.min_support <= 1
            or min(self.max_length, self.beam_width, self.top_k) < 1
        ):
            raise ValueError("Invalid probabilities, ordered strata or search parameters")
        if any(not 0 < v < 1 for v in [self.prior, *self.rule_priors.values()]):
            raise ValueError("Rule prior probabilities must be strictly between zero and one")
        target = np.digitize(risk, self.cuts)
        self.baseline_ = np.bincount(target, minlength=len(self.strata)) / len(X)
        minimum = math.ceil(self.min_support * len(X))
        conditions = list(dict.fromkeys(self._conditions(X)))
        masks = [condition.mask(X) for condition in conditions]
        self.rules_ = []
        for j, stratum in enumerate(self.strata):
            positive = target == j
            total = int(positive.sum())
            if total == 0 or total == len(X):
                continue
            base = betaln(1 + total, 1 + len(X) - total)
            candidates = {}
            beam = {(): np.ones(len(X), dtype=bool)}
            specified = {
                tuple(sorted(conditions.index(c) for c in given)): prob
                for (given, label), prob in self.rule_priors.items()
                if label == stratum
            }
            for length in range(1, self.max_length + 1):
                next_masks = {}
                for indices, mask in beam.items():
                    occupied = {conditions[i].feature for i in indices}
                    for i, c in enumerate(conditions):
                        if c.feature in occupied:
                            continue
                        key = tuple(sorted((*indices, i)))
                        if key not in next_masks:
                            next_masks[key] = mask & masks[i]
                for key in specified:
                    if len(key) == length:
                        next_masks[key] = np.logical_and.reduce([masks[i] for i in key])
                ranked = []
                for key, mask in next_masks.items():
                    size = int(mask.sum())
                    if size < minimum or size == len(X):
                        continue
                    hit = int((mask & positive).sum())
                    misses = size - hit
                    probability = specified.get(key, self.prior**length)
                    log_bf = (
                        betaln(1 + hit, 1 + misses)
                        + betaln(1 + total - hit, 1 + len(X) - total - misses)
                        - base
                    )
                    log_odds = float(log_bf + np.log(probability) - np.log1p(-probability))
                    if hit / size > self.baseline_[j]:
                        rule = Rule(
                            tuple(conditions[i] for i in key),
                            stratum,
                            size,
                            (hit + 1) / (size + 2),
                            float(expit(log_odds)),
                            float(hit / size / self.baseline_[j]),
                        )
                        candidates[key] = (log_odds, rule)
                        ranked.append((log_odds, key))
                beam = {
                    key: next_masks[key]
                    for _, key in sorted(ranked, reverse=True)[: self.beam_width]
                }
            picked = sorted(candidates.values(), key=lambda item: item[0], reverse=True)[
                : self.top_k
            ]
            self.rules_.extend(rule for _, rule in picked)
        self.fidelity_ = float(np.mean(self.predict(X) == np.asarray(self.strata)[target]))
        return self

    def predict(self, X):
        X = frame(X)
        if not self.columns_.equals(X.columns):
            raise ValueError("Unexpected feature columns")
        # Fall back to the most prevalent stratum for uncovered rows.
        votes = np.zeros((len(X), len(self.strata)))
        for rule in self.rules_:
            mask = rule.mask(X)
            j = self.strata.index(rule.stratum)
            votes[mask, j] = np.maximum(votes[mask, j], rule.posterior * rule.confidence)
        votes[votes.sum(1) == 0] = self.baseline_
        return np.asarray(self.strata)[votes.argmax(1)]

    def matching(self, X):
        X = frame(X)
        return [[r for r in self.rules_ if r.mask(X.iloc[[i]])[0]] for i in range(len(X))]

    def table(self):
        columns = ["rule", "stratum", "support", "confidence", "posterior", "lift"]
        return pd.DataFrame(
            [
                [str(r), r.stratum, r.support, r.confidence, r.posterior, r.lift]
                for r in self.rules_
            ],
            columns=columns,
        )
