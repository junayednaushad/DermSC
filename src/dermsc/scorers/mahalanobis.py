import numpy as np
from sklearn.covariance import OAS, EmpiricalCovariance, LedoitWolf, ShrunkCovariance

from dermsc.scorers.base import Scorer

_ESTIMATORS = {"ledoit_wolf": LedoitWolf, "oas": OAS, "none": EmpiricalCovariance}


def _estimator(shrinkage: str | float):
    if isinstance(shrinkage, (int, float)):
        return ShrunkCovariance(shrinkage=float(shrinkage), assume_centered=True)
    return _ESTIMATORS[shrinkage](assume_centered=True)


def _precision(residuals: np.ndarray, shrinkage: str | float) -> np.ndarray:
    return _estimator(shrinkage).fit(residuals).get_precision()


def _shrink_params(residuals: np.ndarray, shrinkage: str | float) -> tuple[float, float]:
    """(delta, mu) of the shrunk estimate (1-delta) S + delta mu I fitted on `residuals`."""
    if shrinkage == "none":
        return 0.0, 0.0
    delta = float(shrinkage) if isinstance(shrinkage, (int, float)) else _estimator(shrinkage).fit(residuals).shrinkage_
    return float(delta), float(np.trace(residuals.T @ residuals) / len(residuals) / residuals.shape[1])


def _precision_shrunk(residuals: np.ndarray, delta: float, mu: float) -> np.ndarray:
    s = residuals.T @ residuals / len(residuals)
    if delta == 0.0:
        return np.linalg.pinv(s, hermitian=True)
    return np.linalg.inv((1 - delta) * s + delta * mu * np.eye(s.shape[0]))


class Mahalanobis(Scorer):
    """Lee et al. 2018 Mahalanobis distance to the predicted class (negated). `tied` shares one covariance across
    classes; `relative` subtracts the distance under a single background Gaussian (Ren et al. 2021, RMD).
    `shrinkage`: ledoit_wolf | oas | none | float in [0, 1]. `matched` estimates the shrinkage (delta, target) once on
    the pooled within-class residuals and applies that same regulariser to every covariance, so it cancels in RMD."""

    def __init__(self, tied: bool = True, relative: bool = False, shrinkage: str | float = "ledoit_wolf", matched: bool = False):
        self.tied, self.relative, self.shrinkage, self.matched = tied, relative, shrinkage, matched

    def fit(self, x: np.ndarray, y: np.ndarray) -> "Mahalanobis":
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y)
        n_classes = int(y.max()) + 1
        self.means = np.stack([x[y == c].mean(0) for c in range(n_classes)])
        if self.matched:
            delta, mu = _shrink_params(x - self.means[y], self.shrinkage)
            precision = lambda r: _precision_shrunk(r, delta, mu)
        else:
            precision = lambda r: _precision(r, self.shrinkage)
        if self.tied:
            self.precisions = [precision(x - self.means[y])] * n_classes
        else:
            self.precisions = [precision(x[y == c] - self.means[c]) for c in range(n_classes)]
        if self.relative:
            self.mean0 = x.mean(0)
            self.precision0 = precision(x - self.mean0)
        return self

    @staticmethod
    def _md(x: np.ndarray, mean: np.ndarray, precision: np.ndarray) -> np.ndarray:
        r = x - mean
        return ((r @ precision) * r).sum(1)  # BLAS; 3-operand einsum is unoptimised

    def distances(self, x: np.ndarray) -> np.ndarray:
        """(n, C) squared (relative) Mahalanobis distances to every class."""
        x = np.asarray(x, dtype=np.float64)
        d = np.stack([self._md(x, m, p) for m, p in zip(self.means, self.precisions)], axis=1)
        if self.relative:
            d = d - self._md(x, self.mean0, self.precision0)[:, None]
        return d

    def score(self, x: np.ndarray, probs: np.ndarray, pred: np.ndarray, logits: np.ndarray) -> np.ndarray:
        return -self.distances(x)[np.arange(len(x)), pred]
