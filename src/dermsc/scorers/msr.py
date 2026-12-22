import numpy as np

from dermsc.scorers.base import Scorer


class MSR(Scorer):
    def score(self, x: np.ndarray, probs: np.ndarray, pred: np.ndarray, logits: np.ndarray) -> np.ndarray:
        return probs.max(1)
