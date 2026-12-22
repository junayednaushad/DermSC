import numpy as np
from sklearn.linear_model import LogisticRegression


def probe_outputs(clf: LogisticRegression, x: np.ndarray, n_classes: int) -> tuple[np.ndarray, np.ndarray]:
    """(logits, probs) with one column per dataset class; classes the probe never saw get logit -inf / prob 0.
    A binary probe yields a single margin `z` for its second class; it is split symmetrically into (-z/2, z/2) so
    MLS ranks by |z| rather than by max(0, z)."""
    logits = np.full((len(x), n_classes), -np.inf, dtype=np.float32)
    probs = np.zeros((len(x), n_classes), dtype=np.float32)
    z = clf.decision_function(x)
    if z.ndim == 1:
        z = np.column_stack([-z, z]) / 2
    logits[:, clf.classes_] = z
    probs[:, clf.classes_] = clf.predict_proba(x)
    return logits, probs
