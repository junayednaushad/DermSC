import warnings

import faiss
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from dermsc.scorers.base import Scorer


def _index(x: np.ndarray) -> faiss.IndexFlatL2:
    idx = faiss.IndexFlatL2(x.shape[1])
    idx.add(np.ascontiguousarray(x, dtype=np.float32))
    return idx


def _nn_dist(idx: faiss.IndexFlatL2, x: np.ndarray, k: int) -> np.ndarray:
    """Distance to the k-th nearest indexed point (k=1: nearest)."""
    d, _ = idx.search(np.ascontiguousarray(x, dtype=np.float32), k)
    return np.sqrt(np.maximum(d[:, -1], 0.0))


class TrustScore(Scorer):
    """Jiang et al. 2018: ratio of the distance to the nearest training point of the closest other class over the
    distance to the nearest training point of the predicted class. `filtering` in {none, density, uncertainty}
    drops the `alpha` fraction of low-density / uncertain training points as in google/TrustScore."""

    def __init__(self, k: int = 10, alpha: float = 0.0, filtering: str = "none", min_dist: float = 1e-12):
        assert filtering in ("none", "density", "uncertainty"), filtering
        self.k, self.alpha, self.filtering, self.min_dist = k, alpha, filtering, min_dist

    def _filter_density(self, x: np.ndarray) -> np.ndarray:
        radius = _nn_dist(_index(x), x, min(self.k, len(x)))  # includes the point itself, as KDTree.query does
        return x[radius <= np.percentile(radius, (1 - self.alpha) * 100)]

    def _filter_uncertainty(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        proba = KNeighborsClassifier(n_neighbors=self.k).fit(x, y).predict_proba(x)
        conf = proba[np.arange(len(y)), np.searchsorted(np.unique(y), y)]
        keep = conf >= np.percentile(conf, self.alpha * 100)
        return x[keep], y[keep]

    def fit(self, x: np.ndarray, y: np.ndarray) -> "TrustScore":
        x, y = np.asarray(x, dtype=np.float32), np.asarray(y)
        self.n_classes = int(y.max()) + 1
        if self.filtering == "uncertainty":
            x, y = self._filter_uncertainty(x, y)
        self.indexes = []
        for c in range(self.n_classes):
            xc = x[y == c]
            if self.filtering == "density" and len(xc):
                xc = self._filter_density(xc)
            if len(xc) == 0:
                warnings.warn(f"TrustScore: no training points left for class {c}")
            self.indexes.append(_index(xc) if len(xc) else None)
        return self

    def distances(self, x: np.ndarray) -> np.ndarray:
        d = np.full((len(x), self.n_classes), np.inf)
        for c, idx in enumerate(self.indexes):
            if idx is not None:
                d[:, c] = _nn_dist(idx, x, 1)
        return d

    def score(self, x: np.ndarray, probs: np.ndarray, pred: np.ndarray, logits: np.ndarray) -> np.ndarray:
        d = self.distances(x)
        rows = np.arange(len(x))
        d_pred = d[rows, pred]
        d[rows, pred] = np.inf
        return d.min(1) / (d_pred + self.min_dist)
