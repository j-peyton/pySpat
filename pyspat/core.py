from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


def _as_rng(rng: Optional[np.random.Generator]) -> np.random.Generator:
    """Return a NumPy Generator; accept None or a seed."""
    return rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)

def _require_scipy(feature: str) -> None:
    """Guard optional SciPy features."""
    try:
        import scipy
    except Exception as exc:
        raise RuntimeError(
            f"{feature} requires SciPy. Install with `pip install pyspat[fast]`."
        ) from exc

@dataclass(frozen=True)
class Image:
    """
    Minimal gridded image representation.

    origin: (x0, y0) world coordinate of pixel (0, 0) *corner* (lower-left).
    spacing: (sx, sy) pixel spacing in world units.
    values: (ny, nx) scalar at pixel centres.
    """
    origin: Tuple[float, float]
    spacing: Tuple[float, float]
    values: np.ndarray

    @property
    def shape(self) -> Tuple[int, int]:
        return self.values.shape

class Window(ABC):
    """Abstract window type - *geometry only*."""
    unit: str = "1" # purely informational (e.g. "µm")

    @abstractmethod
    def area(self) -> float:
        """Geometric area in squared world units"""

    @abstractmethod
    def contains(self, xy: np.ndarray) -> np.ndarray:
        """Vectorised membership test for points (n, 2) -> (n,) boolean."""

    @abstractmethod
    def sample_uniform(self, n: int, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """Draw `n` points uniformly from the window (world coordinates)."""

    @abstractmethod
    def erode(self, r: float) -> "Window":
        """Minkowski erosion by radius r, same concrete type."""

    @abstractmethod
    def distance_to_boundary(self) -> Image:
        """Image of distance (at pixel centres) to the nearest boundary inside the window."""

    @abstractmethod
    def rescaled(self, fcator: float) -> "Window":
        """Return a geometrically scaled copy of the window."""

    def overlap_fraction(self, shift: Tuple[float, float]) -> float:
        """
        Approximate |W ∩ (W + shift)| / |W|.
        Base fallback: crude Monte Carlo. Subclasses should override where possible.
        """
        rng = np.random.default_rng(12345)
        xy = self.sample_uniform(25_000, rng=rng)
        moved = xy + np.asarray(shift, float)
        return float(np.mean(self.contains(moved)))

class MaskWindow(Window):
    """
    Window defined by a binary mask on a regular grid.

    Interpretation:
        mask[yi, xi] == True -> that pixel is inside the window.
        World coordinates map to pixel index i = floor((x-x0)/sx), j=floor((y-y0)/sy).
        A point is inside if it falls into a True pixel; left/bottom edges inclusive, right/top exclusive.
    """

    def __init__(
        self,
        mask: np.ndarray,
        origin: Tuple[float, float] = (0.0, 0.0),
        spacing: Tuple[float, float] = (1.0, 1.0),
        unit: str = "1",
    ) -> None:
        m = np.asarray(mask, dtype=bool)
        if m.ndim != 2 or m.size == 0:
            raise ValueError("Mask must be a non-empty 2D array")
        self._mask = m
        self._origin = (float(origin[0]), float(origin[1]))
        self._spacing = (float(spacing[0]), float(spacing[1]))
        self._unit = unit

    @property
    def mask(self) -> np.ndarray:
        return self._mask

    @property
    def origin(self) -> Tuple[float, float]:
        return self._origin

    @property
    def spacing(self) -> Tuple[float, float]:
        return self._spacing

    @property
    def shape(self) -> Tuple[int, int]:
        return self._mask.shape

    def area(self) -> float:
        sx, sy = self.spacing
        return float(np.count_nonzero(self._mask)) * sx * sy

    def contains(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=float)
        if xy.ndim != 2 or xy.shape[1] != 2:
            raise ValueError("xy must have shape (n, 2)")
        x0, y0 = self._origin
        sx, sy = self._spacing
        ix = np.floor((xy[:, 0]-x0) / sx).astype(int)
        iy = np.floor((xy[:, 1] - y0) / sy).astype(int)
        inside_bounds = (
        (ix>=0) & (iy>=0)
        & (ix < self._mask.shape[1]) & (iy < self._mask.shape[0])
        )
        out = np.zeros(xy.shape[0], dtype=bool)
        if inside_bounds.any():
            out_idx = np.where(inside_bounds)[0]
            out[out_idx] = self._mask[iy[inside_bounds], ix[inside_bounds]]
        return out

    def sample_uniform(self, n: int, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        if n <= 0:
            return np.empty((0,2), float)
        rng = _as_rng(rng)
        y_idx, x_idx = np.nonzero(self._mask)
        if y_idx.size == 0:
            raise ValueError("Cannot sample from an empty window (mask has no True cells).")
        choose = rng.integers(0, y_idx.size, size=n)
        px = x_idx[choose].astype(float)
        py = y_idx[choose].astype(float)
        jitter = rng.random((n, 2))
        x0, y0 = self._origin
        sx, sy = self._spacing
        xs = x0 + (px + jitter[:, 0]) * sx
        ys = y0 + (py + jitter[:, 1]) * sy
        return np.column_stack([xs, ys])

    def distance_to_boundary(self) -> Image:
        _require_scipy("MaskWindow.distance_to_boundary")
        from scipy import ndimage as ndi

        m = self._mask
        ny, nx = m.shape
        # Treat outside-of-array as background: 1-pixel zero pad.
        mp = np.pad(m, ((1, 1), (1, 1)), mode="constant", constant_values=False)

        sx, sy = self._spacing
        dt_pad, inds = ndi.distance_transform_edt(
            mp, sampling=(sy, sx), return_indices=True
        )

        yy_int, xx_int = np.indices((ny, nx))
        yy_int += 1  # shift for pad
        xx_int += 1

        inds_y = inds[0, 1:-1, 1:-1]
        inds_x = inds[1, 1:-1, 1:-1]
        y_changed = inds_y != yy_int
        x_changed = inds_x != xx_int

        corr = np.zeros((ny, nx), dtype=float)
        corr[x_changed & ~y_changed] = sx
        corr[~x_changed & y_changed] = sy
        corr[x_changed & y_changed] = (sx * sx + sy * sy) ** 0.5

        dt = dt_pad[1:-1, 1:-1] - corr
        dt[~m] = 0.0
        dt = np.clip(dt, 0.0, None)
        return Image(origin=self._origin, spacing=self._spacing, values=dt)

    def erode(self, r: float) -> "MaskWindow":
        if r < 0:
            raise ValueError("Erosion radius must be non-negative.")
        if r == 0:
            return MaskWindow(self._mask.copy(), origin=self._origin, spacing=self._spacing, unit=self._unit)

        dtb = self.distance_to_boundary().values
        eroded = dtb >= float(r)

        if not eroded.any():
            eroded = np.zeros_like(self._mask, bool)
        return MaskWindow(eroded, self._origin, self._spacing, unit=self._unit)

    def overlap_fraction(self, shift: Tuple[float, float]) -> float:
        """Approximate |W ∩ (W + shift)| / |W| with *zero-padded* integer-pixel shift. No toroidal wrapping."""
        sx, sy = self._spacing
        off_x = int(np.rint(shift[0]  /sx))
        off_y = int(np.rint(shift[1] /sy))
        if off_x == 0 and off_y == 0:
            return 1.0
        ny, nx = self._mask.shape

        src_x0 = max(0, -off_x)
        src_x1 = min(nx, nx - off_x)
        dst_x0 = max(0, off_x)
        dst_x1 = min(nx, nx + off_x)

        src_y0 = max(0, -off_y)
        src_y1 = min(ny, ny - off_y)
        dst_y0 = max(0, off_y)
        dst_y1 = min(ny, ny + off_y)

        if src_x0 >= src_x1 or src_y0 >= src_y1:
            return 0.0

        shifted = np.zeros_like(self._mask, bool)
        shifted[dst_y0:dst_y1, dst_x0:dst_x1] = self._mask[src_y0:src_y1, src_x0:src_x1]
        inter = np.count_nonzero(self._mask & shifted)
        denom = np.count_nonzero(self._mask)
        return 0.0 if denom == 0 else float(inter) / float(denom)

    def rescaled(self, factor: float) -> "MaskWindow":
        if factor <= 0:
            raise ValueError("Rescaling factor must be positive.")
        ox, oy = self._origin
        sx, sy = self._spacing
        return MaskWindow(
            self._mask.copy(),
            origin=(ox * factor, oy * factor),
            spacing=(sx * factor, sy * factor),
            unit=self._unit,
        )

class PPP:
    """
    Point pattern (planar PPP) with a study window.

    :param xy: Point coordinates in world units (float).
    :type xy: ndarray, shape (n, 2)
    :param window: Study region. All points must lie inside.
    :type window: Window.
    :param marks: Optional per-point marks. Length must be n if provided.
    :type marks: ndarray | None
    :param unit: Informational unit label (e.g. "µm")
    :type unit: str
    """
    def __init__(
            self,
            xy: np.ndarray,
            window: Window,
            marks: Optional[np.ndarray] = None,
            unit: str = "1",
    ) -> None:
        arr = np.asarray(xy, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError("xy must have shape (n, 2).")
        if not np.isfinite(arr).all():
            raise ValueError("xy contains non-finite values.")
        self._xy = arr
        self._window = window
        self._unit = unit
        if marks is not None:
            m = np.asarray(marks)
            if m.shape[0] != arr.shape[0]:
                raise ValueError("Marks length must match the number of points.")
            self._marks = m
        else:
            self._marks = None
        inside = window.contains(self._xy)
        if not bool(np.all(inside)):
            bad = int((~inside).sum())
            raise ValueError(f"{bad} points lie outside the window.")

    @property
    def xy(self) -> np.ndarray:
        return self._xy

    @property
    def window(self) -> Window:
        return self._window

    @property
    def marks(self) -> Optional[np.ndarray]:
        return self._marks

    @property
    def unit(self) -> str:
        return self._unit

    def __len__(self) -> int:
        return int(self._xy.shape[0])

    def bbox(self) -> Tuple[float, float, float, float]:
        """Axis-aligned bounding box (xmin, ymin, xmax, ymax)."""
        x = self._xy[:, 0]; y = self._xy[:, 1]
        return float(x.min()), float(y.min()), float(x.max()), float(y.max())

    def intensity(self) -> float:
        """Homogeneous intensity estimate n / |W|."""
        area = self._window.area()
        if area <= 0:
            raise ValueError("Area must be greater than zero.")
        return float(len(self)) / float(area)

    def thin(self, p: float, rng: Optional[np.random.Generator] = None) -> "PPP":
        """Independent thinning with retention probability p \in (0.0, 1.0)"""
        if not (0.0 <= p <= 1.0):
            raise ValueError("p must be in [0, 1]")
        if len(self) == 0:
            return PPP(self._xy.copy(), self.window, self.marks, unit=self.unit)
        g = _as_rng(rng)
        keep = g.random(len(self)) < p
        new_xy = self._xy[keep]
        new_marks = (self._marks[keep] if self._marks is not None else None)
        return PPP(new_xy, self._window, new_marks, unit=self.unit)

    def rescale(self, factor: float, to_unit: Optional[str] = None) -> "PPP":
        """Return a rescaled copy (coordinates and window scaled by a `factor`)."""
        if factor <= 0:
            raise ValueError("Factor must be positive.")
        new_xy = self._xy * factor
        new_win = self._window.rescaled(factor)
        return PPP(new_xy, new_win, None if self._marks is None else self._marks.copy(), unit=(to_unit or self._unit))


    def nndist(self, k:int = 1) -> np.ndarray:
        """Nearest-neighbour distances per-point.

        :param k: Number of nearest neighbours to return. k=1 returns n.
        :type k: int
        """
        n = len(self)
        if n == 0:
            return np.empty((0,) if k==1 else (0, k), float)
        if k < 1:
            raise ValueError("k must be >=1.")
        if n == 1:
            return np.array([np.inf]) if k==1 else np.full((1, k), np.inf)

        from scipy.spatial import cKDTree
        tree = cKDTree(self._xy)
        d, _ = tree.query(self._xy, k=k+1)
        if k == 1:
            return d[:, 1]
        else:
            return d[:, 1: k+1]
