import numpy as np
import pytest

from pyspat.core import MaskWindow, PPP
from pyspat.stats import Kest, Lest, pcf, Gest, Fest, Jest

def square_window(n=256, spacing=(1.0, 1.0), origin=(0.0, 0.0)):
    return MaskWindow(np.ones((n, n), dtype=bool), origin=origin, spacing=spacing)

def csr_ppp(lmbda: float, W: MaskWindow, rng: np.random.Generator) -> PPP:
    n = rng.poisson(lmbda * W.area())
    xy = W.sample_uniform(n, rng=rng)
    return PPP(xy, W)

def test_K_and_L_translation_match_CSR_in_square():
    rng = np.random.default_rng(7)
    W = square_window(256)
    lam = 0.05  # ~3.3k points
    p = csr_ppp(lam, W, rng)

    r = np.linspace(2.0, 40.0, 25)
    K_hat = Kest(p, r, correction="translation")
    K_theory = np.pi * r**2

    # Focus on mid-range radii to avoid tiny-r noise and boundary extremes
    mid = (r >= 5.0) & (r <= 30.0)
    rel_err = np.abs(K_hat[mid] / K_theory[mid] - 1.0)

    assert np.median(rel_err) < 0.07
    assert rel_err.max() < 0.15

    L_hat = Lest(p, r, correction="translation")
    # L(r) ~ r under CSR
    assert np.sqrt(((L_hat[mid] - r[mid]) ** 2).mean()) < 1.0  # RMS < 1 unit

def test_pcf_translation_near_unity_under_CSR():
    rng = np.random.default_rng(9)
    W = square_window(256)
    lam = 0.05
    p = csr_ppp(lam, W, rng)

    r_edges = np.linspace(2.0, 40.0, 80)
    r_mid, g = pcf(p, r_edges, correction="translation")

    mid = (r_mid >= 5.0) & (r_mid <= 30.0)
    assert np.all(np.isfinite(g))
    assert np.median(np.abs(g[mid] - 1.0)) < 0.08
    assert np.max(np.abs(g[mid] - 1.0)) < 0.20

def test_translation_vs_border_K_are_close_midrange():
    rng = np.random.default_rng(11)
    W = square_window(256)
    lam = 0.05
    p = csr_ppp(lam, W, rng)

    r = np.linspace(4.0, 25.0, 15)
    K_t = Kest(p, r, correction="translation")
    K_b = Kest(p, r, correction="border")

    rel = np.abs(K_t - K_b) / (np.pi * r**2)
    assert np.median(rel) < 0.10
    assert rel.max() < 0.25

def test_G_F_J_border_match_CSR():
    rng = np.random.default_rng(21)
    W = square_window(256)
    lam = 0.05
    p = csr_ppp(lam, W, rng)

    # Use radii where CSR F(r) is not near 0 or 1
    r = np.linspace(0.5, 8.0, 60)  # narrower, low-to-mid range
    G = Gest(p, r, method="border")
    F = Fest(p, r, method="border", nsamp=5000, rng=np.random.default_rng(123))
    J = Jest(p, r, method_G="border", method_F="border", nsamp_F=5000, rng=np.random.default_rng(123))

    theory = 1.0 - np.exp(-lam * np.pi * r**2)

    mask = np.isfinite(G) & np.isfinite(F)
    assert mask.any()

    # G and F close to CSR theory on this band
    assert np.median(np.abs(G[mask] - theory[mask])) < 0.08
    assert np.median(np.abs(F[mask] - theory[mask])) < 0.08

    # Only check J where denominator isn't tiny
    stable = (theory >= 0.1) & (theory <= 0.9)   # i.e., 0.1 ≤ F_theory ≤ 0.9
    jmask = mask & stable & np.isfinite(J)
    assert jmask.any()
    assert np.max(np.abs(J[jmask] - 1.0)) < 0.15

def test_border_methods_yield_nan_when_r_huge():
    rng = np.random.default_rng(0)
    W = square_window(64)
    lam = 0.02
    p = csr_ppp(lam, W, rng)
    r = np.array([1e9])  # absurdly large

    assert np.isnan(Gest(p, r, method="border")[0])
    assert np.isnan(Fest(p, r, method="border", nsamp=2000, rng=np.random.default_rng(1))[0])

def test_stats_edge_cases_empty_and_singleton():
    W = square_window(32)
    p_empty = PPP(np.empty((0, 2)), W)
    p_one = PPP(np.array([[1.0, 1.0]]), W)

    r = np.linspace(1.0, 5.0, 5)
    r_edges = np.linspace(1.0, 5.0, 6)

    # empty
    assert np.all(Kest(p_empty, r) == 0.0)
    assert np.all(Lest(p_empty, r) == 0.0)
    _, g0 = pcf(p_empty, r_edges)
    assert np.all(g0 == 0.0)
    assert np.all(Gest(p_empty, r) == 0.0)
    assert np.all(Fest(p_empty, r, nsamp=500, rng=np.random.default_rng(3)) == 0.0)
    J0 = Jest(p_empty, r, nsamp_F=500, rng=np.random.default_rng(3))
    assert np.allclose(J0, 1.0, equal_nan=False)

    # singleton
    assert np.all(Kest(p_one, r) == 0.0)
    assert np.all(Lest(p_one, r) == 0.0)
    _, g1 = pcf(p_one, r_edges)
    assert np.all(g1 == 0.0)
    G1 = Gest(p_one, r)
    assert np.all((G1 == 0.0) | np.isnan(G1))  # border can be NaN at large r
    F1 = Fest(p_one, r, nsamp=500, rng=np.random.default_rng(5))
    assert np.all(F1 >= 0.0) and np.all(F1 <= 1.0)
    J1 = Jest(p_one, r, nsamp_F=500, rng=np.random.default_rng(5))
    assert np.all(np.isfinite(J1[(J1 > 0) & (J1 < np.inf)]))

def test_bad_r_arrays_raise():
    rng = np.random.default_rng(2)
    W = square_window(64)
    p = csr_ppp(0.02, W, rng)

    with pytest.raises(ValueError):
        Kest(p, np.array([]))
    with pytest.raises(ValueError):
        Kest(p, np.array([5.0, 3.0, 4.0]))  # not increasing
    with pytest.raises(ValueError):
        Kest(p, np.array([0.0, 1.0]))       # non-positive

    with pytest.raises(ValueError):
        pcf(p, np.array([0.0, 1.0, 2.0]))
    with pytest.raises(ValueError):
        pcf(p, np.array([1.0, 1.0]))

def test_pcf_shapes_and_nonnegativity():
    rng = np.random.default_rng(4)
    W = square_window(128)
    p = csr_ppp(0.05, W, rng)

    r_edges = np.linspace(1.0, 25.0, 40)
    r_mid, g = pcf(p, r_edges, correction="translation")

    assert r_mid.shape == (r_edges.size - 1,)
    assert g.shape == (r_edges.size - 1,)
    assert np.all(g >= 0.0)

def test_monotonicity_K_G_F():
    rng = np.random.default_rng(0)
    W = square_window(256)
    lam = 0.03
    p = PPP(W.sample_uniform(rng.poisson(lam * W.area()), rng), W)

    r = np.linspace(1.0, 30.0, 40)
    for corr in ("translation", "border"):
        K = Kest(p, r, correction=corr)
        # allow NaNs (border) — check only finite subsequence
        finite = np.isfinite(K)
        assert np.all(np.diff(K[finite]) >= -1e-9)

    G = Gest(p, r, method="border")
    F = Fest(p, r, nsamp=4000, method="border", rng=np.random.default_rng(1))
    gf_mask = np.isfinite(G) & np.isfinite(F)
    assert np.all(np.diff(G[gf_mask]) >= -1e-9)
    assert np.all(np.diff(F[gf_mask]) >= -1e-9)

def test_K_translation_scales_correctly_under_rescale():
    rng = np.random.default_rng(1)
    W = square_window(256)
    xy = W.sample_uniform(5000, rng)
    p = PPP(xy, W)

    r = np.linspace(2.0, 25.0, 20)
    K0 = Kest(p, r, correction="translation")

    c = 2.0
    p2 = p.rescale(c)
    K2 = Kest(p2, c * r, correction="translation")

    # K scales as area → K2(c r) = c^2 K0(r)
    assert np.allclose(K2, (c * c) * K0, rtol=2e-2, atol=1e-8)

def test_pcf_integrates_to_K_differences():
    rng = np.random.default_rng(2)
    W = square_window(256)
    xy = W.sample_uniform(4000, rng)
    p = PPP(xy, W)

    # Shared edges for both estimators
    edges = np.linspace(1.0, 40.0, 80)
    centres, g = pcf(p, edges, correction="translation")
    K_edges = Kest(p, edges[1:], correction="translation")
    K_prev = Kest(p, edges[:-1], correction="translation")

    dK = K_edges - K_prev
    dr = np.diff(edges)
    approx = 2.0 * np.pi * centres * g * dr

    # Compare mid-range where variance is modest
    mid = (centres >= 5.0) & (centres <= 25.0)
    rel = np.abs(approx[mid] - dK[mid]) / np.maximum(1e-9, np.abs(dK[mid]))
    assert np.median(rel) < 0.15
    assert np.max(rel) < 0.35

def test_border_matches_translation_when_fully_interior_small_r():
    rng = np.random.default_rng(3)
    W = square_window(512)
    # Put points in a central 200x200 region → far from boundary
    inner = MaskWindow(np.pad(np.ones((200, 200), bool), 156), spacing=(1.0, 1.0))
    xy = inner.sample_uniform(10000, rng)
    p = PPP(xy, W)  # study window is big; all points are interior

    r = np.linspace(2.0, 12.0, 20)
    K_t = Kest(p, r, correction="translation")
    K_b = Kest(p, r, correction="border")

    rel = np.abs(K_t - K_b) / np.maximum(np.pi * r**2, 1e-9)
    assert np.median(rel) < 0.08
    assert np.max(rel) < 0.15

def test_pcf_border_close_to_translation_midrange():
    rng = np.random.default_rng(4)
    W = square_window(256)
    xy = W.sample_uniform(4000, rng)
    p = PPP(xy, W)

    edges = np.linspace(2.0, 35.0, 70)
    r_mid, g_t = pcf(p, edges, correction="translation")
    _, g_b = pcf(p, edges, correction="border")

    mask = np.isfinite(g_b) & (r_mid >= 5.0) & (r_mid <= 20.0)
    diff = np.abs(g_t[mask] - g_b[mask])
    assert np.median(diff) < 0.12
    assert np.max(diff) < 0.3

def test_K_border_nan_when_r_huge():
    rng = np.random.default_rng(5)
    W = square_window(64)
    xy = W.sample_uniform(200, rng)
    p = PPP(xy, W)
    r = np.array([1e9])
    Kb = Kest(p, r, correction="border")
    assert np.isnan(Kb[0])

def test_F_reproducible_with_same_seed():
    rng = np.random.default_rng(6)
    W = square_window(256)
    xy = W.sample_uniform(3000, rng)
    p = PPP(xy, W)

    r = np.linspace(1.0, 20.0, 30)
    seed = 12345
    F1 = Fest(p, r, nsamp=5000, method="border", rng=np.random.default_rng(seed))
    F2 = Fest(p, r, nsamp=5000, method="border", rng=np.random.default_rng(seed))
    assert np.allclose(F1, F2)
