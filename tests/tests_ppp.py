import numpy as np
import pytest
from pyspat.core import MaskWindow, PPP
from typing import cast

def square_window(n=64, spacing=(1.0, 1.0), origin = (0.0, 0.0)):
    mask = np.ones((n, n), bool)
    return MaskWindow(mask, origin=origin, spacing=spacing)

def test_ppp_construct_and_validate():
    W = square_window(8)
    xy = np.array([(1.0, 1.0), (2.5, 3.5), (6.9, 0.1)])
    p = PPP(xy, W, unit="µm")
    assert len(p) == 3
    assert p.intensity() == pytest.approx(3 / W.area())
    # outside point should error
    with pytest.raises(ValueError):
        PPP(np.array([(100.0, 0.0)]), W)

def test_ppp_nndist_matches_bruteforce_small():
    W = square_window(64, spacing=(0.1, 0.1))
    rng = np.random.default_rng(123)
    xy = rng.random((50, 2)) * 6.0  # inside given spacing and origin
    p = PPP(xy, W)
    d1 = p.nndist(k=1)
    # brute force
    diffs = xy[:, None, :] - xy[None, :, :]
    D = np.hypot(diffs[..., 0], diffs[..., 1])
    np.fill_diagonal(D, np.inf)
    d1_bf = D.min(axis=1)
    assert np.allclose(d1, d1_bf, rtol=0, atol=1e-12)

def test_ppp_thin_and_rescale():
    W = square_window(32)
    rng = np.random.default_rng(7)
    xy = rng.random((200, 2)) * 30.0  # fits into 32x32 window with spacing=1
    p = PPP(xy, W, unit="µm")
    q = p.thin(0.4, rng=np.random.default_rng(123))
    assert 0 <= len(q) <= len(p)
    # rescale by 2: coordinates and window spacing/origin double, area ×4
    r = p.rescale(2.0, to_unit="2µm")
    assert np.allclose(r.xy, p.xy * 2.0)
    mwin = cast(MaskWindow, r.window)
    assert mwin.spacing == (2.0, 2.0)
    assert mwin.origin == (0.0, 0.0)  # origin * factor (0 stays 0)
    assert r.intensity() == pytest.approx(len(p) / (W.area() * 4.0))

def test_ppp_rejects_outside_and_nonfinite():
    W = square_window(8)
    with pytest.raises(ValueError):
        PPP(np.array([[9.0, 1.0]]), W)  # outside
    with pytest.raises(ValueError):
        PPP(np.array([[np.nan, 0.0]]), W)  # non-finite
    with pytest.raises(ValueError):
        PPP(np.array([[0.0, 0.0, 0.0]]), W)  # bad shape

def test_ppp_marks_length_and_storage():
    W = square_window(8)
    xy = np.array([[1.0, 1.0], [2.0, 3.0]])
    marks = np.array([10, 20])
    p = PPP(xy, W, marks=marks, unit="µm")
    assert p.marks is not None and p.marks.shape == (2,)
    # Changing original marks shouldn't mutate PPP after rescale (rescale copies marks)
    r = p.rescale(2.0)
    marks[0] = 999
    assert r.marks[0] == 10

def test_ppp_len_bbox_intensity_basic():
    W = square_window(10, spacing=(0.5, 0.5))
    xy = np.array([[0.1, 0.1], [2.0, 3.0], [4.9, 0.2]])
    p = PPP(xy, W)
    assert len(p) == 3
    xmin, ymin, xmax, ymax = p.bbox()
    assert (xmin, ymin) == (0.1, 0.1)
    assert (xmax, ymax) == (4.9, 3.0)
    # intensity = n / area
    assert p.intensity() == pytest.approx(3 / W.area())

def test_intensity_zero_area_raises():
    Wempty = MaskWindow(np.zeros((4, 4), bool))  # area=0
    p = PPP(np.empty((0, 2)), Wempty)
    with pytest.raises(ValueError):
        p.intensity()

def test_thin_edges_and_rng_reproducible():
    W = square_window(32)
    rng = np.random.default_rng(42)
    xy = np.vstack([np.linspace(0.1, 30.9, 200), np.linspace(0.2, 30.8, 200)]).T
    p = PPP(xy, W)
    q1 = p.thin(0.3, rng=np.random.default_rng(123))
    q2 = p.thin(0.3, rng=np.random.default_rng(123))
    q3 = p.thin(0.3, rng=np.random.default_rng(124))
    # same seed -> identical selection
    assert np.array_equal(q1.xy, q2.xy)
    # different seed -> very likely different selection
    assert not np.array_equal(q1.xy, q3.xy)
    # p=0 and p=1 limits
    assert len(p.thin(0.0, rng).xy) == 0
    assert len(p.thin(1.0, rng).xy) == len(p)

def test_rescale_scales_geometry_and_contains():
    W = square_window(16)
    rng = np.random.default_rng(7)
    xy = rng.random((50, 2)) * 15.0
    p = PPP(xy, W, unit="µm")
    f = 2.0
    r = p.rescale(f, to_unit="2µm")
    # Points scaled and still inside the rescaled window
    assert np.allclose(r.xy, p.xy * f)
    assert r.window.contains(p.xy * f).all()
    # Intensity scales as 1/f^2 (area × f^2)
    assert r.intensity() == pytest.approx(p.intensity() / (f * f))

def test_nndist_shapes_and_ordering():
    W = square_window(64, spacing=(0.1, 0.1))
    rng = np.random.default_rng(1)
    xy = rng.random((40, 2)) * 5.0
    p = PPP(xy, W)
    d1 = p.nndist(1)
    d3 = p.nndist(3)
    assert d1.shape == (40,)
    assert d3.shape == (40, 3)
    # Non-decreasing along k
    assert np.all(np.diff(d3, axis=1) >= -1e-12)
    # d1 equals first column of d3
    assert np.allclose(d1, d3[:, 0])

def test_nndist_vs_bruteforce_small():
    W = square_window(64, spacing=(0.5, 0.5))
    rng = np.random.default_rng(9)
    xy = rng.random((25, 2)) * 30.0
    p = PPP(xy, W)
    d2 = p.nndist(2)
    # brute force
    diffs = xy[:, None, :] - xy[None, :, :]
    D = np.hypot(diffs[..., 0], diffs[..., 1])
    np.fill_diagonal(D, np.inf)
    D_sorted = np.sort(D, axis=1)
    assert np.allclose(d2[:, 0], D_sorted[:, 0])
    assert np.allclose(d2[:, 1], D_sorted[:, 1])

def test_nndist_singleton_and_large_k():
    W = square_window(8)
    p_single = PPP(np.array([[1.0, 1.0]]), W)
    assert np.isinf(p_single.nndist(1)[0])
    # For n=5, k > n-1 should pad with inf
    xy = np.array([[1.0, 1.0], [1.0, 2.0], [3.0, 1.0], [2.0, 3.0], [2.5, 2.1]])
    p = PPP(xy, W)
    d = p.nndist(10)
    assert d.shape == (5, 10)
    # last columns should be inf
    assert np.all(np.isinf(d[:, 4:]))

def test_ppp_empty_pattern_behaviour():
    W = square_window(8)
    p = PPP(np.empty((0, 2)), W)
    assert len(p) == 0
    assert p.nndist(1).shape == (0,)
    assert p.nndist(3).shape == (0, 3)
    # thinning/rescale are no-ops on empties
    q = p.thin(0.5, rng=np.random.default_rng(0))
    r = p.rescale(2.0)
    assert len(q) == 0 and len(r) == 0
    # bbox on empty: decide explicit behaviour; here we expect a ValueError
    with pytest.raises(ValueError):
        _ = p.bbox()

def test_ppp_duplicates_give_zero_nndist_and_sorted_cols():
    W = square_window(8)
    xy = np.array([[1.0, 1.0],
                   [1.0, 1.0],  # duplicate
                   [2.0, 1.0],
                   [4.0, 4.0]])
    p = PPP(xy, W)
    d = p.nndist(3)
    # two duplicates -> each has a zero neighbour
    assert np.all((d[:2, 0] == 0.0))
    # rows are non-decreasing along k
    assert np.all(np.diff(d, axis=1) >= -1e-12)

def test_thin_preserves_mark_alignment_and_length():
    W = square_window(32)
    rng = np.random.default_rng(123)
    xy = rng.random((200, 2)) * 30.0
    marks = np.arange(200)
    p = PPP(xy, W, marks=marks)
    seed = 999
    q = p.thin(0.4, rng=np.random.default_rng(seed))  # consumes 200 draws
    # Recreate the exact same Bernoulli mask with a *fresh* generator at the same seed
    keep_mask = np.random.default_rng(seed).random(200) < 0.4
    assert q.marks is not None
    assert np.array_equal(q.marks, marks[keep_mask])
    assert len(q) == keep_mask.sum()


def test_rescale_with_nonzero_origin_and_anisotropic_spacing():
    origin = (10.0, -3.0)
    spacing = (0.5, 2.0)
    W = square_window(32, spacing=spacing, origin=origin)
    rng = np.random.default_rng(7)
    xy = np.column_stack([
        origin[0] + rng.random(200) * spacing[0] * 30,
        origin[1] + rng.random(200) * spacing[1] * 30,
    ])
    p = PPP(xy, W)
    f = 3.0
    r = p.rescale(f, to_unit="scaled")
    # points scaled and contained
    assert np.allclose(r.xy, p.xy * f)
    assert r.window.contains(p.xy * f).all()
    # intensity scales by 1/f^2
    assert r.intensity() == pytest.approx(p.intensity() / (f * f))

def test_thin_yields_approximately_p_fraction():
    W = square_window(256)
    rng = np.random.default_rng(0)
    n = 10000
    xy = rng.random((n, 2)) * 200.0
    p = PPP(xy, W)
    p_keep = 0.25
    q = p.thin(p_keep, rng=np.random.default_rng(123))
    # allow 5 sigma deviation for Binomial(n, p)
    mean = n * p_keep
    sd = (n * p_keep * (1 - p_keep)) ** 0.5
    assert abs(len(q) - mean) <= 5 * sd

def test_nndist_pads_inf_when_k_exceeds_n_minus_1():
    W = square_window(16)
    xy = np.array([[0.5, 0.5], [1.5, 0.5], [0.5, 1.5]])
    p = PPP(xy, W)
    d = p.nndist(10)
    assert d.shape == (3, 10)
    # first two finite per row, rest inf
    assert np.all(np.isfinite(d[:, :2]))
    assert np.all(np.isinf(d[:, 2:]))
