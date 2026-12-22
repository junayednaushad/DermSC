import numpy as np

from dermsc.scorers.base import Scorer


class PredictiveEntropy(Scorer):
    """Negative Shannon entropy of the softmax vector, so higher = more confident like every other scorer."""

    def __init__(self, eps: float = 1e-12):
        self.eps = eps

    def score(self, x: np.ndarray, probs: np.ndarray, pred: np.ndarray, logits: np.ndarray) -> np.ndarray:
        p = np.clip(probs, self.eps, 1.0)
        return (p * np.log(p)).sum(1)
