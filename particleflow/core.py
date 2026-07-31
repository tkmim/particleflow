"""Particle advection and plotting utilities.

"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional, cast
import warnings

import numpy as np
import matplotlib as mpl
from matplotlib.collections import LineCollection
from matplotlib.colors import Colormap, Normalize
from matplotlib.cm import ScalarMappable

try:
    from numba import njit  # type: ignore
    NUMBA_AVAILABLE = True
except ImportError:
    njit = None
    NUMBA_AVAILABLE = False

try:
    import cartopy.crs as ccrs  # type: ignore
    CARTOPY_AVAILABLE = True
except ImportError:
    ccrs = None
    CARTOPY_AVAILABLE = False


SeedType = Literal["speed_weighted", "uniform_random", "regular_grid"]
ColorMode = Literal["single", "initial_speed", "local_speed"]


@dataclass
class SeedState:
    """Container for the active particle positions and reseeding state.

    Parameters
    ----------
    px : numpy.ndarray
        Current x positions for all particles.
    py : numpy.ndarray
        Current y positions for all particles.
    seed_pool_x : numpy.ndarray or None
        Optional x coordinates used when reseeding from a fixed pool.
    seed_pool_y : numpy.ndarray or None
        Optional y coordinates used when reseeding from a fixed pool.
    prob : numpy.ndarray
        Probability weights used by speed-weighted reseeding.
    """

    px: np.ndarray
    py: np.ndarray
    seed_pool_x: Optional[np.ndarray]
    seed_pool_y: Optional[np.ndarray]
    prob: np.ndarray


def bilinear_interpolate_grid(
    xi: np.ndarray | float,
    yi: np.ndarray | float,
    x: np.ndarray,
    y: np.ndarray,
    field: np.ndarray,
) -> np.ndarray:
    """Interpolate a scalar field on a regular grid with bilinear weights.

    Parameters
    ----------
    xi : numpy.ndarray or float
        X coordinate or coordinates to sample.
    yi : numpy.ndarray or float
        Y coordinate or coordinates to sample.
    x : numpy.ndarray
        One-dimensional x coordinates of the source grid.
    y : numpy.ndarray
        One-dimensional y coordinates of the source grid.
    field : numpy.ndarray
        Two-dimensional field defined on ``(y, x)``.

    Returns
    -------
    numpy.ndarray
        Interpolated values with the same shape as the broadcast input
        coordinates.
    """
    # Normalise scalar and array inputs into a single vectorised code path.
    xi_arr = np.asarray(xi, dtype=np.float64)
    yi_arr = np.asarray(yi, dtype=np.float64)
    orig_shape = xi_arr.shape

    xi_1d = xi_arr.ravel()
    yi_1d = yi_arr.ravel()

    nx = x.size
    ny = y.size
    dx = x[1] - x[0]
    dy = y[1] - y[0]

    ix = (xi_1d - x[0]) / dx
    iy = (yi_1d - y[0]) / dy
    ix0 = np.clip(np.floor(ix).astype(np.int64), 0, nx - 2)
    iy0 = np.clip(np.floor(iy).astype(np.int64), 0, ny - 2)

    # Clamp to the interior cell so interpolation remains well-defined at edges.
    tx = (xi_1d - (x[0] + ix0 * dx)) / dx
    ty = (yi_1d - (y[0] + iy0 * dy)) / dy

    f00 = field[iy0, ix0]
    f10 = field[iy0, ix0 + 1]
    f01 = field[iy0 + 1, ix0]
    f11 = field[iy0 + 1, ix0 + 1]

    out = (1.0 - tx) * (1.0 - ty) * f00 + tx * (1.0 - ty) * f10 + (1.0 - tx) * ty * f01 + tx * ty * f11
    return out.reshape(orig_shape)


def _build_numba_kernels() -> tuple[Any, Any]:
    """Build optional Numba kernels lazily at import time.

    Returns
    -------
    tuple[Any, Any]
        Interpolation and RK4 stepping kernels. Both entries are ``None`` when
        Numba is unavailable.

    Notes
    -----
    The decorators are applied only inside this factory so the module can still
    import cleanly when Numba is not installed.
    """
    if not NUMBA_AVAILABLE or njit is None:
        return None, None

    njit_local = njit

    @njit_local
    def _interp_numba(xi: np.ndarray, yi: np.ndarray, x0: float, y0: float, dx: float, dy: float, nx: int, ny: int, field: np.ndarray) -> np.ndarray:
        # Mirror the NumPy interpolation logic, but keep everything in a JIT-safe loop.
        out = np.empty(xi.shape[0], dtype=np.float64)
        for i in range(xi.shape[0]):
            xv = xi[i]
            yv = yi[i]
            ix = int(np.floor((xv - x0) / dx))
            iy = int(np.floor((yv - y0) / dy))

            if ix < 0:
                ix = 0
            elif ix > nx - 2:
                ix = nx - 2

            if iy < 0:
                iy = 0
            elif iy > ny - 2:
                iy = ny - 2

            tx = (xv - (x0 + ix * dx)) / dx
            ty = (yv - (y0 + iy * dy)) / dy

            f00 = field[iy, ix]
            f10 = field[iy, ix + 1]
            f01 = field[iy + 1, ix]
            f11 = field[iy + 1, ix + 1]
            out[i] = (1.0 - tx) * (1.0 - ty) * f00 + tx * (1.0 - ty) * f10 + (1.0 - tx) * ty * f01 + tx * ty * f11
        return out

    @njit_local
    def _rk4_numba(px: float, py: float, dt: float, x0: float, y0: float, dx: float, dy: float, nx: int, ny: int, u_field: np.ndarray, v_field: np.ndarray) -> tuple[float, float]:
        # Evaluate the velocity field at the four RK4 stages for one particle.
        u1 = _interp_numba(np.array([px]), np.array([py]), x0, y0, dx, dy, nx, ny, u_field)[0]
        v1 = _interp_numba(np.array([px]), np.array([py]), x0, y0, dx, dy, nx, ny, v_field)[0]

        x1 = px + 0.5 * dt * u1
        y1 = py + 0.5 * dt * v1
        u2 = _interp_numba(np.array([x1]), np.array([y1]), x0, y0, dx, dy, nx, ny, u_field)[0]
        v2 = _interp_numba(np.array([x1]), np.array([y1]), x0, y0, dx, dy, nx, ny, v_field)[0]

        x2 = px + 0.5 * dt * u2
        y2 = py + 0.5 * dt * v2
        u3 = _interp_numba(np.array([x2]), np.array([y2]), x0, y0, dx, dy, nx, ny, u_field)[0]
        v3 = _interp_numba(np.array([x2]), np.array([y2]), x0, y0, dx, dy, nx, ny, v_field)[0]

        x3 = px + dt * u3
        y3 = py + dt * v3
        u4 = _interp_numba(np.array([x3]), np.array([y3]), x0, y0, dx, dy, nx, ny, u_field)[0]
        v4 = _interp_numba(np.array([x3]), np.array([y3]), x0, y0, dx, dy, nx, ny, v_field)[0]

        newx = px + dt * (u1 + 2.0 * u2 + 2.0 * u3 + u4) / 6.0
        newy = py + dt * (v1 + 2.0 * v2 + 2.0 * v3 + v4) / 6.0
        return newx, newy

    return _interp_numba, _rk4_numba


NUMBA_INTERP, NUMBA_RK4 = _build_numba_kernels()


def _rk4_numpy(
    px: float,
    py: float,
    dt: float,
    x: np.ndarray,
    y: np.ndarray,
    u_field: np.ndarray,
    v_field: np.ndarray,
) -> tuple[float, float]:
    """Advance one particle with a fourth-order Runge-Kutta step.

    Parameters
    ----------
    px : float
        Current particle x position.
    py : float
        Current particle y position.
    dt : float
        Time step used for the advection step.
    x : numpy.ndarray
        One-dimensional x coordinates of the velocity grid.
    y : numpy.ndarray
        One-dimensional y coordinates of the velocity grid.
    u_field : numpy.ndarray
        Zonal velocity component on ``(y, x)``.
    v_field : numpy.ndarray
        Meridional velocity component on ``(y, x)``.

    Returns
    -------
    tuple[float, float]
        Updated x and y particle positions.
    """
    # Sample the local velocity field at the four RK4 stages.
    u1 = bilinear_interpolate_grid(px, py, x, y, u_field)
    v1 = bilinear_interpolate_grid(px, py, x, y, v_field)

    x1 = px + 0.5 * dt * u1
    y1 = py + 0.5 * dt * v1
    u2 = bilinear_interpolate_grid(x1, y1, x, y, u_field)
    v2 = bilinear_interpolate_grid(x1, y1, x, y, v_field)

    x2 = px + 0.5 * dt * u2
    y2 = py + 0.5 * dt * v2
    u3 = bilinear_interpolate_grid(x2, y2, x, y, u_field)
    v3 = bilinear_interpolate_grid(x2, y2, x, y, v_field)

    x3 = px + dt * u3
    y3 = py + dt * v3
    u4 = bilinear_interpolate_grid(x3, y3, x, y, u_field)
    v4 = bilinear_interpolate_grid(x3, y3, x, y, v_field)

    newx = px + dt * (u1 + 2.0 * u2 + 2.0 * u3 + u4) / 6.0
    newy = py + dt * (v1 + 2.0 * v2 + 2.0 * v3 + v4) / 6.0
    return float(newx), float(newy)


def _validate_inputs(
    x: np.ndarray,
    y: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    seed_type: SeedType,
    color_mode: ColorMode,
) -> None:
    """Check the minimal structural assumptions for the advection inputs.

    Parameters
    ----------
    x : numpy.ndarray
        One-dimensional x coordinates.
    y : numpy.ndarray
        One-dimensional y coordinates.
    u : numpy.ndarray
        Zonal velocity field on ``(y, x)``.
    v : numpy.ndarray
        Meridional velocity field on ``(y, x)``.
    seed_type : {"speed_weighted", "uniform_random", "regular_grid"}
        Strategy used to place or reseed particles.
    color_mode : {"single", "initial_speed", "local_speed"}
        Strategy used to colour the trajectories.

    Raises
    ------
    ValueError
        Raised when array shapes or mode names are inconsistent.
    """
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("x and y must be 1D arrays")
    if x.size < 2 or y.size < 2:
        raise ValueError("x and y must have at least 2 points")
    if u.shape != (y.size, x.size) or v.shape != (y.size, x.size):
        raise ValueError("u and v must have shape (len(y), len(x))")
    if seed_type not in ("speed_weighted", "uniform_random", "regular_grid"):
        raise ValueError(f"Unknown seed_type: {seed_type}")
    if color_mode not in ("single", "initial_speed", "local_speed"):
        raise ValueError(f"Unknown color_mode: {color_mode}")


def _compute_seed_state(
    x: np.ndarray,
    y: np.ndarray,
    flat_speed: np.ndarray,
    nx: int,
    n_particles: int,
    seed_type: SeedType,
) -> SeedState:
    """Create the initial particle positions and any reseeding metadata.

    Parameters
    ----------
    x : numpy.ndarray
        One-dimensional x coordinates.
    y : numpy.ndarray
        One-dimensional y coordinates.
    flat_speed : numpy.ndarray
        Flattened speed field used to derive sampling weights.
    nx : int
        Number of grid points along the x axis.
    n_particles : int
        Requested number of particles.
    seed_type : {"speed_weighted", "uniform_random", "regular_grid"}
        Strategy used to generate the initial seeds.

    Returns
    -------
    SeedState
        Particle positions together with any state needed for later reseeding.
    """
    speed_sum = float(flat_speed.sum())
    if speed_sum > 0.0:
        prob = flat_speed / speed_sum
    else:
        prob = np.full(flat_speed.size, 1.0 / flat_speed.size, dtype=np.float64)

    if seed_type == "regular_grid":
        # A fixed lattice is also kept as the reseeding pool for this mode.
        n_side = max(1, int(np.sqrt(n_particles)))
        xs = np.linspace(x[0], x[-1], n_side)
        ys = np.linspace(y[0], y[-1], n_side)
        px2d, py2d = np.meshgrid(xs, ys)
        px = px2d.ravel()
        py = py2d.ravel()
        return SeedState(px=px, py=py, seed_pool_x=px.copy(), seed_pool_y=py.copy(), prob=prob)

    if seed_type == "speed_weighted":
        idx = np.random.choice(np.arange(flat_speed.size), size=n_particles, p=prob)
    else:
        idx = np.random.randint(0, flat_speed.size, size=n_particles)

    iy = idx // nx
    ix = idx % nx
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    # Add a small random offset so particles do not all start at cell centres.
    px = x[ix] + (np.random.rand(n_particles) - 0.5) * dx
    py = y[iy] + (np.random.rand(n_particles) - 0.5) * dy
    return SeedState(px=px, py=py, seed_pool_x=None, seed_pool_y=None, prob=prob)


def _reseed_one(
    x: np.ndarray,
    y: np.ndarray,
    nx: int,
    flat_speed_size: int,
    seed_type: SeedType,
    seed_state: SeedState,
) -> tuple[float, float]:
    """Generate one replacement particle position after domain exit.

    Parameters
    ----------
    x : numpy.ndarray
        One-dimensional x coordinates.
    y : numpy.ndarray
        One-dimensional y coordinates.
    nx : int
        Number of grid points along the x axis.
    flat_speed_size : int
        Number of entries in the flattened speed field.
    seed_type : {"speed_weighted", "uniform_random", "regular_grid"}
        Reseeding strategy to apply.
    seed_state : SeedState
        Shared particle seeding metadata.

    Returns
    -------
    tuple[float, float]
        New x and y coordinates for the reseeded particle.
    """
    dx = x[1] - x[0]
    dy = y[1] - y[0]

    if seed_type == "speed_weighted":
        # Reuse the precomputed probability weights instead of rebuilding them.
        j = int(np.random.choice(np.arange(flat_speed_size), p=seed_state.prob))
        iy = j // nx
        ix = j % nx
        return float(x[ix] + (np.random.rand() - 0.5) * dx), float(y[iy] + (np.random.rand() - 0.5) * dy)

    if seed_type == "uniform_random":
        j = int(np.random.randint(0, flat_speed_size))
        iy = j // nx
        ix = j % nx
        return float(x[ix] + (np.random.rand() - 0.5) * dx), float(y[iy] + (np.random.rand() - 0.5) * dy)

    if seed_state.seed_pool_x is None or seed_state.seed_pool_y is None:
        # Fall back to a grid point if a dedicated reseeding pool is not available.
        j = int(np.random.randint(0, flat_speed_size))
        iy = j // nx
        ix = j % nx
        return float(x[ix]), float(y[iy])

    k = int(np.random.randint(0, seed_state.seed_pool_x.size))
    return float(seed_state.seed_pool_x[k]), float(seed_state.seed_pool_y[k])


def _compute_boundary_intersection(
    x0p: float,
    y0p: float,
    x1p: float,
    y1p: float,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> Optional[tuple[float, float]]:
    """Find the first intersection between a segment and the domain box.

    Parameters
    ----------
    x0p : float
        Start x coordinate of the segment.
    y0p : float
        Start y coordinate of the segment.
    x1p : float
        End x coordinate of the segment.
    y1p : float
        End y coordinate of the segment.
    xmin : float
        Minimum x value of the domain.
    xmax : float
        Maximum x value of the domain.
    ymin : float
        Minimum y value of the domain.
    ymax : float
        Maximum y value of the domain.

    Returns
    -------
    tuple[float, float] or None
        First boundary intersection point, or ``None`` if the segment never
        crosses the box.
    """
    dx = x1p - x0p
    dy = y1p - y0p
    candidates: list[tuple[float, float, float]] = []

    if dx != 0.0:
        for xb in (xmin, xmax):
            t = (xb - x0p) / dx
            if 0.0 < t <= 1.0:
                y_at = y0p + t * dy
                if ymin <= y_at <= ymax:
                    candidates.append((t, xb, y_at))

    if dy != 0.0:
        for yb in (ymin, ymax):
            t = (yb - y0p) / dy
            if 0.0 < t <= 1.0:
                x_at = x0p + t * dx
                if xmin <= x_at <= xmax:
                    candidates.append((t, x_at, yb))

    if not candidates:
        return None

    # Use the earliest valid crossing so the plotted segment ends at the wall.
    candidates.sort(key=lambda item: item[0])
    _, xi, yi = candidates[0]
    return float(xi), float(yi)


def _wrap_position(
    xp: float,
    yp: float,
    x: np.ndarray,
    y: np.ndarray,
    periodic_x: bool,
    periodic_y: bool,
) -> tuple[float, float]:
    """Wrap a point back into the domain for periodic boundaries.

    Parameters
    ----------
    xp : float
        Candidate x position after stepping.
    yp : float
        Candidate y position after stepping.
    x : numpy.ndarray
        One-dimensional x coordinates.
    y : numpy.ndarray
        One-dimensional y coordinates.
    periodic_x : bool
        Whether the x direction is periodic.
    periodic_y : bool
        Whether the y direction is periodic.

    Returns
    -------
    tuple[float, float]
        Wrapped x and y positions inside the domain.
    """
    wx = xp
    wy = yp
    if periodic_x:
        width_x = x[-1] - x[0]
        if width_x != 0.0:
            wx = x[0] + ((xp - x[0]) % width_x)
    if periodic_y:
        height_y = y[-1] - y[0]
        if height_y != 0.0:
            wy = y[0] + ((yp - y[0]) % height_y)
    return float(wx), float(wy)


def _split_into_segment_blocks(xs: list[float], ys: list[float], cs: list[float]) -> list[np.ndarray]:
    """Convert NaN-delimited trajectories into drawable segment blocks.

    Parameters
    ----------
    xs : list[float]
        Trajectory x coordinates, including NaN separators.
    ys : list[float]
        Trajectory y coordinates, including NaN separators.
    cs : list[float]
        Trajectory colour coordinates, including NaN separators.

    Returns
    -------
    list[numpy.ndarray]
        Segment arrays shaped for ``LineCollection`` construction.
    """
    xs_arr = np.asarray(xs, dtype=np.float64)
    ys_arr = np.asarray(ys, dtype=np.float64)
    cs_arr = np.asarray(cs, dtype=np.float64)

    # NaNs mark reseeds or wraps, so they naturally split the visible path.
    good = np.isfinite(xs_arr) & np.isfinite(ys_arr) & np.isfinite(cs_arr)
    if not np.any(good):
        return []

    idx = np.where(good)[0]
    blocks = np.split(idx, np.where(np.diff(idx) != 1)[0] + 1)

    seg_blocks: list[np.ndarray] = []
    for b in blocks:
        if b.size < 2:
            continue
        # Keep colour values aligned with each segment endpoint pair.
        pts = np.stack([xs_arr[b], ys_arr[b], cs_arr[b]], axis=1)
        seg_blocks.append(np.stack([pts[:-1], pts[1:]], axis=1))
    return seg_blocks


def _resolve_cmap(cmap: str | Colormap) -> Colormap:
    """Resolve a colour map name or instance to a concrete object.

    Parameters
    ----------
    cmap : str or matplotlib.colors.Colormap
        Requested colour map.

    Returns
    -------
    matplotlib.colors.Colormap
        Resolved colour map instance.
    """
    if isinstance(cmap, str):
        if hasattr(mpl, "colormaps"):
            return mpl.colormaps.get_cmap(cmap)
        # Fallback for older matplotlib releases.
        return cast(Colormap, mpl.colormaps.get_cmap(cmap))
    return cmap


def _segment_colors(
    segs: np.ndarray,
    color_mode: ColorMode,
    single_color: tuple[float, float, float],
    cmap: Colormap,
    norm: Normalize,
    s0i: float,
    x: np.ndarray,
    y: np.ndarray,
    speeds_grid: np.ndarray,
    alpha_min: float,
    alpha_max: float,
) -> np.ndarray:
    """Compute RGBA colours for a block of trajectory segments.

    Parameters
    ----------
    segs : numpy.ndarray
        Segment endpoints with shape ``(n_segments, 2, 3)``.
    color_mode : {"single", "initial_speed", "local_speed"}
        Colouring mode used for the trajectories.
    single_color : tuple[float, float, float]
        RGB colour used when ``color_mode`` is ``"single"``.
    cmap : matplotlib.colors.Colormap
        Colour map used for scalar-based colouring.
    norm : matplotlib.colors.Normalize
        Normalisation mapping speeds into the colour map.
    s0i : float
        Initial speed assigned to the particle.
    x : numpy.ndarray
        One-dimensional x coordinates of the speed grid.
    y : numpy.ndarray
        One-dimensional y coordinates of the speed grid.
    speeds_grid : numpy.ndarray
        Speed magnitude on ``(y, x)``.
    alpha_min : float
        Starting alpha applied to the path.
    alpha_max : float
        Final alpha applied to the path.

    Returns
    -------
    numpy.ndarray
        RGBA values for each segment.
    """
    nseg = segs.shape[0]
    if nseg == 0:
        return np.zeros((0, 4), dtype=np.float64)

    if color_mode == "single":
        # Fade in along the track while keeping the requested fixed colour.
        rgba = np.zeros((nseg, 4), dtype=np.float64)
        rgba[:, :3] = np.asarray(single_color, dtype=np.float64)
        rgba[:, 3] = np.linspace(alpha_min, alpha_max, nseg)
        return rgba

    if color_mode == "initial_speed":
        # Colour the whole path by the speed at the starting point.
        rgba = np.zeros((nseg, 4), dtype=np.float64)
        rgba[:, :3] = np.asarray(cmap(norm(s0i)))[:3]
        rgba[:, 3] = np.linspace(alpha_min, alpha_max, nseg)
        return rgba

    # For local-speed colouring, sample the field at segment midpoints.
    xm = 0.5 * (segs[:, 0, 0] + segs[:, 1, 0])
    ym = 0.5 * (segs[:, 0, 1] + segs[:, 1, 1])
    sp_mid = bilinear_interpolate_grid(xm, ym, x, y, speeds_grid)
    rgba = np.asarray(cmap(norm(sp_mid)), dtype=np.float64)
    rgba[:, 3] = rgba[:, 3] * np.linspace(alpha_min, alpha_max, nseg)
    return rgba


def advect_and_plot(
    ax: Any,
    x: np.ndarray,
    y: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    N_particles: int = 1000,
    seed_type: SeedType = "speed_weighted",
    color_mode: ColorMode = "local_speed",
    single_color: tuple[float, float, float] = (1.0, 1.0, 1.0),
    cmap: str | Colormap = "viridis",
    color_vmin: Optional[float] = None,
    color_vmax: Optional[float] = None,
    base_steps: int = 100,
    min_steps: int = 10,
    max_steps: int = 300,
    dt: Optional[float] = None,
    projection: Optional[Any] = None,
    steps_to_advect: int = 10,
    linewidth: float = 0.9,
    alpha_min: float = 0.05,
    alpha_max: float = 1.0,
    use_steps_each: bool = True,
    periodic_x: bool = False,
    periodic_y: bool = False,
    use_numba: bool = True,
) -> tuple[Any, ScalarMappable]:
    """Advect particles on a regular grid and plot their trajectories.

    Parameters
    ----------
    ax : Any
        Matplotlib or Cartopy axis that receives the trajectory collection.
    x : numpy.ndarray
        One-dimensional x coordinates of the velocity grid.
    y : numpy.ndarray
        One-dimensional y coordinates of the velocity grid.
    u : numpy.ndarray
        Zonal velocity component on ``(y, x)``.
    v : numpy.ndarray
        Meridional velocity component on ``(y, x)``.
    N_particles : int, default=1000
        Number of particles to initialise.
    seed_type : {"speed_weighted", "uniform_random", "regular_grid"}, default="speed_weighted"
        Particle seeding strategy.
    color_mode : {"single", "initial_speed", "local_speed"}, default="local_speed"
        Strategy used to colour each trajectory.
    single_color : tuple[float, float, float], default=(1.0, 1.0, 1.0)
        RGB colour used when ``color_mode`` is ``"single"``.
    cmap : str or matplotlib.colors.Colormap, default="viridis"
        Colour map used for scalar-based colouring.
    color_vmin : float or None, default=None
        Lower bound for colour normalisation. Uses the data minimum when omitted.
    color_vmax : float or None, default=None
        Upper bound for colour normalisation. Uses the data maximum when omitted.
    base_steps : int, default=100
        Reference number of steps used for speed-scaled path lengths.
    min_steps : int, default=10
        Lower clamp for the per-particle life step count.
    max_steps : int, default=300
        Upper clamp for the per-particle life step count.
    dt : float or None, default=None
        Time step for each RK4 update. Computed from the grid spacing when omitted.
    projection : Any or None, default=None
        Map transform passed to ``LineCollection`` when plotting on projected axes.
    steps_to_advect : int, default=10
        Fixed number of steps per particle when ``use_steps_each`` is false.
    linewidth : float, default=0.9
        Width of the plotted trajectory lines.
    alpha_min : float, default=0.05
        Minimum opacity applied at the start of a trajectory.
    alpha_max : float, default=1.0
        Maximum opacity applied at the end of a trajectory.
    use_steps_each : bool, default=True
        Whether to scale the number of steps by the initial particle speed.
    periodic_x : bool, default=False
        Whether particles wrap across the x boundaries.
    periodic_y : bool, default=False
        Whether particles wrap across the y boundaries.
    use_numba : bool, default=True
        Whether to use the optional Numba RK4 kernel when available.

    Returns
    -------
    tuple[Any, matplotlib.cm.ScalarMappable]
        The axis passed in and a scalar mappable suitable for colour bars.

    Raises
    ------
    ValueError
        Raised when the grid or colour normalisation inputs are invalid.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    u_arr = np.asarray(u, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)

    # Validate once up front so the numerical loop can stay focused on stepping.
    _validate_inputs(x_arr, y_arr, u_arr, v_arr, seed_type, color_mode)

    nx = x_arr.size
    ny = y_arr.size
    dx = x_arr[1] - x_arr[0]
    dy = y_arr[1] - y_arr[0]

    cmap_obj = _resolve_cmap(cmap)
    speeds_grid = np.hypot(u_arr, v_arr)

    # Build a single shared normalisation so all particles use the same colour scale.
    speed_min = float(np.nanmin(speeds_grid))
    speed_max = float(np.nanmax(speeds_grid))
    norm_vmin = speed_min if color_vmin is None else float(color_vmin)
    norm_vmax = speed_max if color_vmax is None else float(color_vmax)
    if norm_vmax <= norm_vmin:
        raise ValueError("color_vmax must be greater than color_vmin")
    norm = Normalize(vmin=norm_vmin, vmax=norm_vmax)

    flat_speed = np.where(np.isfinite(speeds_grid.ravel()) & (speeds_grid.ravel() > 0.0), speeds_grid.ravel(), 0.0)
    seed_state = _compute_seed_state(x_arr, y_arr, flat_speed, nx, int(N_particles), seed_type)

    px = seed_state.px.copy()
    py = seed_state.py.copy()
    n_particles = px.size

    s0 = bilinear_interpolate_grid(px, py, x_arr, y_arr, speeds_grid)
    s_max = float(np.nanpercentile(s0, 98))
    if s_max <= 0.0:
        s_max = float(np.nanmax(s0)) + 1e-6

    # Faster initial particles can be given longer visible tracks if requested.
    steps_each = np.clip((base_steps * (s0 / s_max)).astype(np.int64), min_steps, max_steps)
    if use_steps_each:
        steps_for_particle = steps_each
    else:
        steps_for_particle = np.full(n_particles, int(steps_to_advect), dtype=np.int64)

    if dt is None:
        overall_max_speed = float(np.nanmax(speeds_grid))
        if overall_max_speed <= 0.0:
            overall_max_speed = 1.0
        # Use a conservative CFL-like estimate to keep the RK4 step stable.
        dt = min(abs(dx), abs(dy)) / (overall_max_speed * 5.0)
    dt_value = float(cast(float, dt))

    if projection is None and CARTOPY_AVAILABLE and ccrs is not None:
        projection = ccrs.PlateCarree()

    if projection is None and (periodic_x or periodic_y):
        warnings.warn("Using periodic boundaries without a map projection transform.")

    trajs_x: list[list[float]] = [[float(px[i])] for i in range(n_particles)]
    trajs_y: list[list[float]] = [[float(py[i])] for i in range(n_particles)]
    trajs_c: list[list[float]] = [[0.0] for _ in range(n_particles)]
    color_step = 1.0

    can_use_numba = bool(use_numba and NUMBA_AVAILABLE and (NUMBA_RK4 is not None))
    x0 = float(x_arr[0])
    y0 = float(y_arr[0])

    # Step each particle independently so reseeds and wraps stay local to that path.
    for i in range(n_particles):
        steps_i = int(steps_for_particle[i])
        for _ in range(steps_i):
            if can_use_numba:
                newx, newy = NUMBA_RK4(float(px[i]), float(py[i]), dt_value, x0, y0, float(dx), float(dy), int(nx), int(ny), u_arr, v_arr)
            else:
                newx, newy = _rk4_numpy(float(px[i]), float(py[i]), dt_value, x_arr, y_arr, u_arr, v_arr)

            in_domain = (x_arr[0] <= newx <= x_arr[-1]) and (y_arr[0] <= newy <= y_arr[-1])
            if in_domain:
                # The common case: append the new point and continue the same trajectory.
                px[i], py[i] = newx, newy
                trajs_x[i].append(float(px[i]))
                trajs_y[i].append(float(py[i]))
                trajs_c[i].append(float(trajs_c[i][-1] + color_step))
                continue

            if periodic_x or periodic_y:
                # Close the visible segment at the boundary before wrapping to the far side.
                bnd = _compute_boundary_intersection(float(px[i]), float(py[i]), float(newx), float(newy), float(x_arr[0]), float(x_arr[-1]), float(y_arr[0]), float(y_arr[-1]))
                if bnd is not None:
                    bx, by = bnd
                    trajs_x[i].append(bx)
                    trajs_y[i].append(by)
                    trajs_c[i].append(float(trajs_c[i][-1] + color_step))

                trajs_x[i].append(float("nan"))
                trajs_y[i].append(float("nan"))
                trajs_c[i].append(float("nan"))

                # Restart the visible path after the wrap so the line does not jump across the plot.
                wx, wy = _wrap_position(float(newx), float(newy), x_arr, y_arr, periodic_x, periodic_y)
                px[i], py[i] = wx, wy
                prev_c = trajs_c[i][-2] if len(trajs_c[i]) >= 2 and np.isfinite(trajs_c[i][-2]) else 0.0
                trajs_x[i].append(float(px[i]))
                trajs_y[i].append(float(py[i]))
                trajs_c[i].append(float(prev_c + color_step))
                continue

            trajs_x[i].append(float("nan"))
            trajs_y[i].append(float("nan"))
            trajs_c[i].append(float("nan"))

            # Non-periodic exits are handled by reseeding into a fresh starting point.
            rx, ry = _reseed_one(x_arr, y_arr, nx, flat_speed.size, seed_type, seed_state)
            px[i], py[i] = rx, ry

            prev_c = trajs_c[i][-2] if len(trajs_c[i]) >= 2 and np.isfinite(trajs_c[i][-2]) else 0.0
            trajs_x[i].append(float(px[i]))
            trajs_y[i].append(float(py[i]))
            trajs_c[i].append(float(prev_c + color_step))

    for i in range(n_particles):
        seg_blocks = _split_into_segment_blocks(trajs_x[i], trajs_y[i], trajs_c[i])
        if not seg_blocks:
            continue

        for segs in seg_blocks:
            # Colour each contiguous block separately so NaN splits remain invisible.
            rgba = _segment_colors(
                segs=segs,
                color_mode=color_mode,
                single_color=single_color,
                cmap=cmap_obj,
                norm=norm,
                s0i=float(s0[i]),
                x=x_arr,
                y=y_arr,
                speeds_grid=speeds_grid,
                alpha_min=alpha_min,
                alpha_max=alpha_max,
            )

            lc_kwargs: dict[str, Any] = {
                "colors": rgba,
                "linewidths": linewidth,
                "zorder": 2,
            }
            if projection is not None:
                lc_kwargs["transform"] = projection

                # LineCollection expects only the spatial coordinates, not the stored colour coordinate.
            segs_for_lc = cast(Any, segs[:, :, :2])
            lc = LineCollection(segs_for_lc, **lc_kwargs)
            ax.add_collection(lc)

            # Return a scalar mappable so the caller can add a matching colour bar if desired.
    sm = ScalarMappable(norm=norm, cmap=cmap_obj)
    sm.set_array([])
    return ax, sm
