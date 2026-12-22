import numpy as np

from dermsc.scorers.base import Scorer


class MLS(Scorer):
    def score(self, x: np.ndarray, probs: np.ndarray, pred: np.ndarray, logits: np.ndarray) -> np.ndarray:
        return logits.max(1)
