import numpy as np

from dermsc.scorers import MSR, Mahalanobis, TrustScore


def test_msr():
    p = np.array([[0.2, 0.7, 0.1], [0.5, 0.5, 0.0]])
    assert np.allclose(MSR().score(None, p, None, None), [0.7, 0.5])


def _gaussians(seed=0, n=50, d=3):
    rng = np.random.default_rng(seed)
    x = np.concatenate([rng.normal(0, 1, (n, d)), rng.normal(6, 1, (n, d))])
    y = np.repeat([0, 1], n)
    return x, y


def test_mahalanobis_matches_manual():
    x, y = _gaussians()
    m = Mahalanobis(tied=True, relative=False, shrinkage="none").fit(x, y)
    mu = np.stack([x[y == c].mean(0) for c in range(2)])
    res = x - mu[y]
    prec = np.linalg.inv(res.T @ res / len(x))
    manual = np.stack([np.einsum("ij,jk,ik->i", x - mu[c], prec, x - mu[c]) for c in range(2)], 1)
    assert np.allclose(m.distances(x), manual)
    assert np.allclose(m.score(x, None, y, None), -manual[np.arange(len(x)), y])
    assert np.allclose(m.score(mu, None, np.array([0, 1]), None), 0.0)
    u = Mahalanobis(tied=False, relative=False, shrinkage="none").fit(x, y)
    prec0 = np.linalg.inv(res[y == 0].T @ res[y == 0] / (y == 0).sum())
    assert np.allclose(u.distances(x)[:, 0], np.einsum("ij,jk,ik->i", x - mu[0], prec0, x - mu[0]))


def test_rmd():
    x, y = _gaussians()
    md = Mahalanobis(tied=True, relative=False, shrinkage="none").fit(x, y)
    rmd = Mahalanobis(tied=True, relative=True, shrinkage="none").fit(x, y)
    r0 = x - x.mean(0)
    md0 = np.einsum("ij,jk,ik->i", r0, np.linalg.inv(r0.T @ r0 / len(x)), r0)
    assert np.allclose(rmd.distances(x), md.distances(x) - md0[:, None])


def test_matched_shrinkage():
    x, y = _gaussians(d=6)
    a = Mahalanobis(relative=True, shrinkage="none").fit(x, y)
    b = Mahalanobis(relative=True, shrinkage="none", matched=True).fit(x, y)
    assert np.allclose(a.distances(x), b.distances(x))
    lw = Mahalanobis(relative=True, shrinkage="ledoit_wolf").fit(x, y)
    m = Mahalanobis(relative=True, shrinkage="ledoit_wolf", matched=True).fit(x, y)
    assert np.allclose(lw.precisions[0], m.precisions[0])          # within-class precision unchanged
    assert not np.allclose(lw.precision0, m.precision0)            # background now uses the within-class shrinkage
    f = Mahalanobis(relative=True, shrinkage=0.3, matched=True).fit(x, y)
    assert np.allclose(f.precisions[0], Mahalanobis(relative=False, shrinkage=0.3).fit(x, y).precisions[0])


def test_rmd_lda_subspace():
    rng = np.random.default_rng(2)
    d, c, n = 40, 4, 800
    y = rng.integers(0, c, n)
    x = rng.normal(0, 2, (c, d))[y] + rng.normal(size=(n, d)) @ rng.normal(size=(d, d)) / np.sqrt(d)
    m = Mahalanobis(tied=True, relative=True, shrinkage="ledoit_wolf", matched=True).fit(x, y)
    p = m.precisions[0]
    xt = rng.normal(0, 3, (200, d))
    q, _ = np.linalg.qr(p @ (m.means - m.mean0).T)
    v = rng.normal(0, 30, (200, d))
    v -= v @ q @ q.T                                                # P-orthogonal to every mu_c - mu_0
    assert np.allclose(m.distances(xt + v), m.distances(xt), atol=1e-6)
    lda = xt @ p @ m.means.T - 0.5 * np.einsum("cd,de,ce->c", m.means, p, m.means)
    h = -m.distances(xt) - 2 * lda                                  # -RM_c = 2 g_c - h(x)
    assert np.allclose(h, h[:, :1])
    unmatched = Mahalanobis(tied=True, relative=True, shrinkage="ledoit_wolf").fit(x, y)
    assert not np.allclose(unmatched.distances(xt + v), unmatched.distances(xt))


def test_shrinkage_small_class():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(40, 64))
    y = np.repeat([0, 1], 20)
    s = Mahalanobis(tied=False, relative=True, shrinkage="ledoit_wolf").fit(x, y).score(x, None, y, None)
    assert np.all(np.isfinite(s))


def test_trustscore():
    x = np.array([[0, 0], [1, 0], [5, 0], [6, 0]], dtype=float)
    y = np.array([0, 0, 1, 1])
    ts = TrustScore(k=2).fit(x, y)
    q = np.array([[2.0, 0.0]])
    assert np.allclose(ts.score(q, None, np.array([0]), None), 3.0)
    assert np.allclose(ts.score(q, None, np.array([1]), None), 1 / 3)
    xd = np.array([[0, 0], [1, 0], [10, 0], [5, 0], [6, 0]], dtype=float)
    yd = np.array([0, 0, 0, 1, 1])
    dens = TrustScore(k=2, alpha=0.34, filtering="density").fit(xd, yd)
    assert dens.indexes[0].ntotal == 2 and dens.indexes[1].ntotal == 2
    unc = TrustScore(k=2, alpha=0.2, filtering="uncertainty").fit(xd, yd)
    assert unc.indexes[0].ntotal + unc.indexes[1].ntotal == 4


if __name__ == "__main__":
    for f in (test_msr, test_mahalanobis_matches_manual, test_rmd, test_matched_shrinkage, test_shrinkage_small_class, test_trustscore):
        f()
        print("ok", f.__name__)
