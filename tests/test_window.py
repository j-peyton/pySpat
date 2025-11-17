import numpy as np
import pytest

from pyspat.core import MaskWindow


def test_area_and_contains_simple_mask():
    mask = np.array([[0, 1, 1],
                     [1, 1, 0],
                     [0, 1, 1]], dtype=bool)
    W = MaskWindow(mask, origin=(0.0, 0.0), spacing=(1.0, 1.0))

    assert W.area() == pytest.approx(mask.sum(), rel=0, abs=0)

    pts = np.array([
        (0.5, 1.5),   # inside (x=0,y=1)
        (1.5, 0.5),   # inside (x=1,y=0)
        (2.5, 1.5),   # outside (x=2,y=1) is False
        (3.0, 3.0),   # outside grid
        (-1.0, 0.0),  # outside grid
    ])
    inside = W.contains(pts)
    assert inside.tolist() == [True, True, False, False, False]


def test_sample_uniform_is_inside_and_spread():
    rng = np.random.default_rng(123)
    mask = np.zeros((20, 30), bool)
    mask[4:18, 5:25] = True
    W = MaskWindow(mask, origin=(0.0, 0.0), spacing=(0.5, 0.5))

    pts = W.sample_uniform(1000, rng)
    # all inside
    assert W.contains(pts).all()
    # bounding box sanity: x in [5,25) * 0.5 etc
    assert pts[:, 0].min() >= 5 * 0.5 and pts[:, 0].max() < 25 * 0.5 + 0.5
    assert pts[:, 1].min() >= 4 * 0.5 and pts[:, 1].max() < 18 * 0.5 + 0.5


def test_erode_removes_boundary_layers_and_handles_empty():
    mask = np.ones((10, 10), bool)   # solid block
    W = MaskWindow(mask, origin=(0.0, 0.0), spacing=(1.0, 1.0))

    # Erode by 1 pixel -> remove one ring -> (10-2)^2 = 64 pixels remain
    W1 = W.erode(1.0)
    assert W1.mask.sum() == 64
    assert W1.area() == pytest.approx(64.0)

    # Erode by something large -> empty
    Wbig = W.erode(100.0)
    assert Wbig.mask.sum() == 0
    assert Wbig.area() == 0.0


def test_distance_to_boundary_matches_expected_centre_distance():
    # Window with a True rectangle inside zeros, so distance is well-defined
    mask = np.zeros((21, 21), bool)
    mask[5:16, 5:16] = True  # 11x11 block; centre at (10,10)
    W = MaskWindow(mask, origin=(0.0, 0.0), spacing=(1.0, 1.0))

    dt_img = W.distance_to_boundary()
    dt = dt_img.values
    # Centre pixel index
    assert dt[10, 10] == pytest.approx(5.0)  # 5 pixels to the nearest zero along x/y
    # Edge-adjacent pixel distance is 1
    assert dt[5, 10] == pytest.approx(0.0)   # boundary pixels are distance 0
    assert dt[6, 10] == pytest.approx(1.0)


def test_overlap_fraction_zero_pad_shift_no_wrap():
    mask = np.zeros((6, 6), bool)
    mask[1:5, 1:5] = True   # 4x4 block => 16 pixels
    W = MaskWindow(mask)

    # No shift => full overlap
    assert W.overlap_fraction((0.0, 0.0)) == pytest.approx(1.0)

    # Shift by exactly one pixel right: overlap area is 3x4=12 over 16
    assert W.overlap_fraction((1.0, 0.0)) == pytest.approx(12/16)

    # Shift by big amount => zero overlap
    assert W.overlap_fraction((10.0, 0.0)) == pytest.approx(0.0)

def test_boundary_convention_left_bottom_inclusive_right_top_exclusive():
    mask = np.ones((4, 4), dtype=bool)
    W = MaskWindow(mask, origin=(0.0, 0.0), spacing=(1.0, 1.0))
    # Left/bottom edges inclusive
    pts_in = np.array([
        (0.0 + 1e-12, 0.0 + 1e-12),   # just inside bottom-left
        (0.0, 0.0),                   # exactly at bottom-left corner
        (3.999999999, 0.5),           # just inside right edge
        (0.5, 3.999999999),           # just inside top edge
    ])
    assert W.contains(pts_in).all()
    # Right/top edges exclusive
    pts_out = np.array([
        (4.0, 0.5),                   # exactly on right boundary -> out
        (0.5, 4.0),                   # exactly on top boundary -> out
        (4.0, 4.0),                   # top-right corner -> out
    ])
    assert (~W.contains(pts_out)).all()

def test_area_respects_spacing():
    mask = np.zeros((3, 5), bool)
    mask[1:, 2:] = True   # 2x3 = 6 pixels True
    W = MaskWindow(mask, origin=(0.0, 0.0), spacing=(2.0, 0.5))  # sx=2, sy=0.5
    expected_area = 6 * 2.0 * 0.5
    assert W.area() == pytest.approx(expected_area)

def test_sample_uniform_zero_and_empty_window_errors():
    mask = np.zeros((5, 5), bool)
    W = MaskWindow(mask)
    # n=0 returns empty (0,2)
    pts0 = W.sample_uniform(0)
    assert pts0.shape == (0, 2)
    # sampling from empty window raises
    with pytest.raises(ValueError):
        W.sample_uniform(10)

def test_erode_negative_radius_raises():
    W = MaskWindow(np.ones((3, 3), bool))
    with pytest.raises(ValueError):
        W.erode(-1.0)

def test_erode_additivity_integers_equal():
    mask = np.zeros((31, 31), bool); mask[4:27, 4:27] = True
    W = MaskWindow(mask, spacing=(1.0, 1.0))
    W_rs = W.erode(2.0).erode(3.0)
    W_sum = W.erode(5.0)
    assert np.array_equal(W_rs.mask, W_sum.mask)

def test_erode_monotone_subset():
    # Increasing radius shrinks the set: E_{r2} ⊆ E_{r1} for r2 > r1
    mask = np.zeros((31, 31), bool); mask[4:27, 4:27] = True
    W = MaskWindow(mask, spacing=(1.0, 1.0))
    A = W.erode(2.5).mask
    B = W.erode(4.0).mask
    # B ⊆ A and A ⊆ original
    assert np.all((~B) | A)
    assert np.all((~A) | W.mask)

def test_erode_noninteger_composition_close():
    # E_r(E_s) ≈ E_{r+s} up to a 1-pixel shell along the boundary.
    mask = np.zeros((31, 31), bool); mask[4:27, 4:27] = True
    W = MaskWindow(mask, spacing=(1.0, 1.0))
    A = W.erode(2.5).erode(1.5).mask
    B = W.erode(4.0).mask
    symdiff = np.logical_xor(A, B).sum()
    # Perimeter proxy ~ 4 * sqrt(area) for roughly convex shapes
    perim_proxy = int(4 * np.sqrt(B.sum()))
    assert symdiff <= perim_proxy



def test_distance_to_boundary_with_anisotropic_spacing():
    # spacing sx=2, sy=1; nearest boundary vertically should be closer
    mask = np.zeros((21, 21), bool)
    mask[5:16, 5:16] = True
    W = MaskWindow(mask, origin=(0.0, 0.0), spacing=(2.0, 1.0))  # (sx, sy)
    dt = W.distance_to_boundary().values
    # centre at (10,10) in index space
    assert dt[10, 10] == pytest.approx(5.0)  # 5*sy (vertical) is nearest
    # outside pixels report 0
    assert dt[0, 0] == pytest.approx(0.0)

def test_overlap_fraction_rounding_and_symmetry():
    mask = np.zeros((8, 8), bool); mask[2:6, 2:6] = True  # 4x4 block
    W = MaskWindow(mask, spacing=(1.0, 1.0))
    # Symmetry: shift left vs right
    assert W.overlap_fraction((1.0, 0.0)) == pytest.approx(W.overlap_fraction((-1.0, 0.0)))
    # Rounding: 0.49 -> 0 pixels; 0.51 -> 1 pixel
    f0 = W.overlap_fraction((0.49, 0.0))
    f1 = W.overlap_fraction((0.51, 0.0))
    assert f0 == pytest.approx(1.0)          # no effective shift
    assert f1 == pytest.approx(3*4/16)       # 3x4 overlap after 1-pixel shift = 12/16
