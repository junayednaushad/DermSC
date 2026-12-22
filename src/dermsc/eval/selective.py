import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def _sorted(conf: np.ndarray, correct: np.ndarray, weights: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """(correct, weights) ordered by decreasing confidence (stable), weights normalised to sum 1."""
    conf, correct = np.asarray(conf, dtype=np.float64), np.asarray(correct, dtype=bool)
    w = np.ones(len(conf)) if weights is None else np.asarray(weights, dtype=np.float64)
    order = np.lexsort((np.arange(len(conf)), -conf))
    return correct[order], w[order] / w.sum()


def rc_curve(conf: np.ndarray, correct: np.ndarray, weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(coverage, selective risk, generalized risk) after accepting the i most confident samples, i = 1..n."""
    c, w = _sorted(conf, correct, weights)
    coverage = np.cumsum(w)
    err = np.cumsum(w * ~c)
    return coverage, err / coverage, err


def _operating_points(conf: np.ndarray, correct: np.ndarray, weights: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """(coverage, error mass) at every distinct confidence threshold, starting at (0, 0); tied samples are accepted together."""
    conf = np.asarray(conf, dtype=np.float64)
    c, w = _sorted(conf, correct, weights)
    end = np.r_[np.diff(np.sort(conf)[::-1]) != 0, True]
    return np.r_[0.0, np.cumsum(w)[end]], np.r_[0.0, np.cumsum(w * ~c)[end]]


def aurc(conf: np.ndarray, correct: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Trapezoidal area under the selective risk-coverage curve over distinct thresholds; risk at coverage 0 = first point's."""
    cov, err = _operating_points(conf, correct, weights)
    risk = err[1:] / cov[1:]
    return float(np.trapezoid(np.r_[risk[0], risk], cov))


def augrc(conf: np.ndarray, correct: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Area under the generalized risk-coverage curve (Traub et al. 2024), trapezoidal over distinct thresholds, so ties
    are not broken arbitrarily (= expected right-Riemann AUGRC over random tie order minus sum(w_i^2 err_i) / 2)."""
    cov, err = _operating_points(conf, correct, weights)
    return float(np.trapezoid(err, cov))


def eaurc(conf: np.ndarray, correct: np.ndarray, weights: np.ndarray | None = None) -> float:
    """AURC minus the AURC of the oracle ranking (all correct samples first)."""
    return aurc(conf, correct, weights) - aurc(np.asarray(correct, dtype=np.float64), correct, weights)


def auroc(conf: np.ndarray, correct: np.ndarray, weights: np.ndarray | None = None) -> float:
    return float(roc_auc_score(np.asarray(correct, dtype=int), conf, sample_weight=weights))


def auroc_blocks(conf: np.ndarray, correct: np.ndarray, shifted: np.ndarray,
                 weights: np.ndarray | None = None) -> dict[tuple[str, str], tuple[float, float]]:
    """Weighted AUROC_f split by the sets of the (correct, failure) pair: {(set of correct, set of failure): (share of the
    pair mass, AUROC of that block)}, sets "id" / "shift"; sum(share * AUROC) over blocks = `auroc(conf, correct, weights)`."""
    conf, correct, shifted = np.asarray(conf), np.asarray(correct, dtype=bool), np.asarray(shifted, dtype=bool)
    w = np.ones(len(conf)) if weights is None else np.asarray(weights, dtype=np.float64)
    sets = {"id": ~shifted, "shift": shifted}
    total = w[correct].sum() * w[~correct].sum()
    out = {}
    for a, ma in sets.items():
        for b, mb in sets.items():
            ok, err = ma & correct, mb & ~correct
            if ok.any() and err.any():
                m = ok | err
                out[(a, b)] = (float(w[ok].sum() * w[err].sum() / total), auroc(conf[m], correct[m], w[m]))
    return out


def fpr_at_tpr(conf: np.ndarray, correct: np.ndarray, weights: np.ndarray | None = None, tpr: float = 0.95) -> float:
    """Fraction of failures accepted at the threshold that accepts `tpr` of the correct predictions."""
    fpr, tpr_, _ = roc_curve(np.asarray(correct, dtype=int), conf, sample_weight=weights)
    return float(fpr[np.searchsorted(tpr_, tpr)])


def balanced_weights(y: np.ndarray) -> np.ndarray:
    """Inverse-frequency weights so that every class present in `y` carries equal total mass."""
    y = np.asarray(y)
    return 1.0 / np.bincount(y)[y]


def half_per_set(w: np.ndarray, shifted: np.ndarray, shift_frac: float = 0.5) -> np.ndarray:
    """Rescale `w` so that the shifted samples carry `shift_frac` of the total mass and the ID samples the rest
    (default: half each)."""
    shifted = np.asarray(shifted, dtype=bool)
    return np.where(shifted, shift_frac * w / w[shifted].sum(), (1 - shift_frac) * w / w[~shifted].sum())


def effective_number_weights(y: np.ndarray, beta: float) -> np.ndarray:
    """Per-sample Cui et al. (2019) weights (1 - beta) / (1 - beta^n_c): between unweighted (beta=0) and balanced (beta->1)."""
    y = np.asarray(y)
    n = np.bincount(y)[y].astype(np.float64)
    return (1 - beta) / (1 - np.power(beta, n))


WEIGHTINGS = {"balanced": "bal", "effective_number": "en"}  # weighting -> metric prefix


_METRICS = {"aurc": aurc, "augrc": augrc, "eaurc": eaurc, "auroc": auroc, "fpr95": fpr_at_tpr}


def eval_weights(y: np.ndarray, weighting: str | None, shifted: np.ndarray | None = None, beta: float = 0.999,
                 shift_frac: float = 0.5) -> np.ndarray | None:
    """Per-sample weights for one weighting (None = unweighted). With a `shifted` mask the weights are computed within each
    set and the shifted set carries `shift_frac` of the total mass (default: half each)."""
    y = np.asarray(y)

    def within(m: np.ndarray | slice) -> np.ndarray:
        if weighting is None:
            return np.ones(len(y))[m]
        return balanced_weights(y[m]) if weighting == "balanced" else effective_number_weights(y[m], beta)

    if shifted is None:
        return None if weighting is None else within(slice(None))
    shifted = np.asarray(shifted, dtype=bool)
    w = np.empty(len(y))
    for m in (shifted, ~shifted):
        w[m] = within(m)
    return half_per_set(w, shifted, shift_frac)


def selective_metrics(conf: np.ndarray, correct: np.ndarray, y: np.ndarray | None = None, metrics: tuple[str, ...] = ("aurc", "augrc"),
                      weightings: tuple[str, ...] = ("balanced",), beta: float = 0.999,
                      shifted: np.ndarray | None = None) -> dict[str, float]:
    """Requested metrics unweighted and, when `y` is given, once per class weighting (weights from `y`):
    `bal_` = balanced, `en_` = effective number with `beta`. With a `shifted` mask (combined ID + shifted eval), every
    weighting, including the unweighted one, is computed within each set and each set then carries half of the total mass.
    """
    correct = np.asarray(correct, dtype=bool)
    yy = np.zeros(len(correct), dtype=int) if y is None else np.asarray(y)
    out = {"n": int(len(correct))}
    for wt in (None, *(weightings if y is not None else ())):
        w, p = eval_weights(yy, wt, shifted, beta), "" if wt is None else f"{WEIGHTINGS[wt]}_"
        out[f"{p}acc"] = float(correct.mean() if w is None else np.sum(w * correct) / w.sum())
        for m in metrics:
            out[f"{p}{m}"] = _METRICS[m](conf, correct, w)
    return out
