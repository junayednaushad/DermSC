import numpy as np


class Scorer:
    """Confidence scoring function: fit on train embeddings + labels, then score test samples from their embeddings,
    probe softmax probabilities, predictions and probe logits (higher = more confident)."""

    def fit(self, x: np.ndarray, y: np.ndarray) -> "Scorer":
        return self

    def score(self, x: np.ndarray, probs: np.ndarray, pred: np.ndarray, logits: np.ndarray) -> np.ndarray:
        raise NotImplementedError
