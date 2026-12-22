import itertools

import numpy as np
from sklearn.metrics import balanced_accuracy_score

from dermsc.eval import augrc, aurc, auroc, auroc_blocks, eaurc, eval_weights, half_per_set, selective_metrics


def test_toy_unweighted():
    conf, correct = np.array([0.9, 0.8, 0.7, 0.6]), np.array([1, 0, 1, 1], dtype=bool)
    # trapezoid over (coverage, risk) points (.25, 0), (.5, .5), (.75, 1/3), (1, .25); flat to coverage 0
    assert abs(aurc(conf, correct) - 0.25 * ((0 + 0.5) / 2 + (0.5 + 1 / 3) / 2 + (1 / 3 + 0.25) / 2)) < 1e-12
    assert abs(augrc(conf, correct) - 0.15625) < 1e-12  # right-Riemann 0.1875 minus sum(w^2 err) / 2 = 1/32
    assert abs(eaurc(conf, correct) - (aurc(conf, correct) - 0.03125)) < 1e-12
    assert eaurc(correct.astype(float), correct) == 0.0


def test_balanced():
    conf, correct, y = np.array([0.9, 0.8, 0.7, 0.6]), np.array([1, 0, 1, 1], dtype=bool), np.array([0, 1, 1, 1])
    m = selective_metrics(conf, correct, y, ("aurc", "augrc"))
    assert set(m) == {"n", "acc", "aurc", "augrc", "bal_acc", "bal_aurc", "bal_augrc"}
    assert abs(m["bal_acc"] - balanced_accuracy_score(y, np.where(correct, y, 1 - y))) < 1e-12
    # weights (.5, 1/6, 1/6, 1/6): risk points (.5, 0), (2/3, .25), (5/6, .2), (1, 1/6)
    assert abs(m["bal_aurc"] - ((0 + 0.25) / 2 + (0.25 + 0.2) / 2 + (0.2 + 1 / 6) / 2) / 6) < 1e-12
    assert abs(m["bal_augrc"] - 5 / 72) < 1e-12
    m2 = selective_metrics(conf, correct, np.array([0, 0, 1, 1]), ("aurc", "augrc"))
    assert abs(m2["bal_aurc"] - m2["aurc"]) < 1e-12 and abs(m2["bal_augrc"] - m2["augrc"]) < 1e-12


def test_ties_one_block():
    conf, correct = np.array([0.5, 0.5, 0.5]), np.array([1, 0, 1], dtype=bool)
    assert abs(aurc(conf, correct) - 1 / 3) < 1e-12
    assert abs(augrc(conf, correct) - 1 / 6) < 1e-12


def _riemann_augrc(conf, correct, w):
    o = np.argsort(-conf, kind="stable")
    c, w = correct[o], w[o] / w.sum()
    return np.sum(np.cumsum(w * ~c) * w)


def test_ties_expected_order():
    # trapezoid + sum(w^2 err) / 2 = right-Riemann AUGRC averaged over every order of the tied samples
    rng = np.random.default_rng(1)
    conf, correct, w = np.array([3, 2, 2, 2, 1, 1, 0.0]), rng.random(7) > 0.5, rng.random(7) + 0.1
    vals = [_riemann_augrc(conf[list(p)], correct[list(p)], w[list(p)]) for p in itertools.permutations(range(7))]
    wn = w / w.sum()
    assert np.isclose(augrc(conf, correct, w) + 0.5 * np.sum(wn ** 2 * ~correct), np.mean(vals))


def test_order_invariant():
    rng = np.random.default_rng(2)
    conf, correct, w = rng.integers(0, 5, 50).astype(float), rng.random(50) > 0.3, rng.random(50)
    p = rng.permutation(50)
    for f in (aurc, augrc):
        assert np.isclose(f(conf, correct, w), f(conf[p], correct[p], w[p]))


def test_half_per_set():
    rng = np.random.default_rng(0)
    conf, correct, y = rng.random(10), rng.random(10) > 0.4, np.array([0, 0, 0, 1, 2, 0, 1, 1, 1, 1])
    shifted = np.arange(10) >= 5
    w = half_per_set(np.ones(10), shifted)
    assert np.isclose(w[shifted].sum(), 0.5) and np.isclose(w[~shifted].sum(), 0.5)
    m = selective_metrics(conf, correct, y, ("aurc", "augrc"), shifted=shifted)
    wb = np.r_[[1 / 18] * 3, 1 / 6, 1 / 6, 1 / 4, [1 / 16] * 4]  # within-set balanced, 0.5 per set
    assert np.isclose(m["bal_augrc"], augrc(conf, correct, wb)) and np.isclose(m["augrc"], augrc(conf, correct, w))
    # equal sizes and identical labels per set: same as the unsplit call
    y2 = np.r_[y[:5], y[:5]]
    a, b = selective_metrics(conf, correct, y2, shifted=shifted), selective_metrics(conf, correct, y2)
    assert all(np.isclose(a[k], b[k]) for k in a)


def test_shift_frac():
    rng = np.random.default_rng(3)
    conf, correct, y = rng.random(40), rng.random(40) > 0.4, rng.integers(0, 3, 40)
    sh = np.arange(40) >= 15
    for frac, m in ((0.0, ~sh), (1.0, sh)):
        w = eval_weights(y, "balanced", sh, shift_frac=frac)
        assert abs(augrc(conf, correct, w) - augrc(conf[m], correct[m], eval_weights(y[m], "balanced"))) < 1e-12
    assert np.allclose(eval_weights(y, "balanced", sh), eval_weights(y, "balanced", sh, shift_frac=0.5))
    assert abs(eval_weights(y, "balanced", sh, shift_frac=0.25)[sh].sum() - 0.25) < 1e-12


def test_auroc_blocks_sum():
    rng = np.random.default_rng(2)
    n = 400
    y, shifted = rng.integers(0, 4, n), rng.random(n) < 0.4
    correct = rng.random(n) < np.where(shifted, 0.5, 0.8)
    conf = rng.random(n) + correct + 0.3 * ~shifted
    w = eval_weights(y, "balanced", shifted)
    b = auroc_blocks(conf, correct, shifted, w)
    assert abs(sum(m for m, _ in b.values()) - 1) < 1e-12
    assert abs(sum(m * a for m, a in b.values()) - auroc(conf, correct, w)) < 1e-12


if __name__ == "__main__":
    for f in (test_toy_unweighted, test_balanced, test_ties_one_block, test_ties_expected_order, test_order_invariant,
              test_half_per_set, test_shift_frac, test_auroc_blocks_sum):
        f()
        print("ok", f.__name__)
