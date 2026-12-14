"""P1: seeded 3-D "bar forest" with a known map.

The flight space is ``SPACE`` (x, y in +-4 m, z 0-3 m) inside the 10 x 10 m arena. Obstacles are
straight bars (cylinders of radius 0.05-0.15 m): vertical ones over the full height and short
horizontal ones (1-4 m) along x or y at 0.5-2.5 m height. Bars stay in |x| <= ``BAR_X`` so the
start (x = -3.5 m) and the goal (x = +3.5 m) zones are free. The drone does not see the bars: the
planner gets the exact map, plans once, the controller flies the result.

Clearances: a flown position collides when it is closer than ``DRONE_RADIUS`` to a bar surface;
the planners keep ``DRONE_RADIUS + MARGIN`` (the occupancy grid is inflated by that) and the
smooth trajectories at least ``DRONE_RADIUS + MARGIN / 2``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np

from dronelab.core.tasks.gates import DRONE_RADIUS

SPACE = np.array([[-4.0, 4.0], [-4.0, 4.0], [0.0, 3.0]])
Z_FLY = (0.3, 2.7)  # allowed height of planned paths [m]
BAR_X = 3.0  # bars only in |x| <= BAR_X: free start and goal zones
MARGIN = 0.10  # [m] safety distance of the planners on top of the drone radius
RES = 0.1  # [m] grid cell
DENSITIES = {"sparse": (20, 20), "mid": (40, 40), "dense": (60, 60)}  # (vertical, horizontal) bars
_DENSITY_ID = {k: i for i, k in enumerate(DENSITIES)}


@dataclass(frozen=True)
class Bars:
    """Bars as segments a -> b with radius r (arrays of shape (n, 3), (n, 3), (n,))."""

    a: np.ndarray
    b: np.ndarray
    r: np.ndarray

    def distance(self, p: np.ndarray) -> np.ndarray:
        """Distance of point(s) ``p`` (..., 3) to the nearest bar surface (< 0: inside)."""
        p = np.asarray(p, float)
        q = p.reshape(-1, 1, 3)
        ab = self.b - self.a
        t = np.clip(np.einsum("pnk,nk->pn", q - self.a, ab) / np.einsum("nk,nk->n", ab, ab),
                    0.0, 1.0)
        d = np.linalg.norm(q - (self.a + t[..., None] * ab), axis=-1) - self.r
        return d.min(axis=1).reshape(p.shape[:-1])

    def nearest(self, p: np.ndarray) -> tuple[float, np.ndarray]:
        """Distance of one point ``p`` (3,) to the nearest bar surface and the unit vector from
        ``p`` towards that bar."""
        ab = self.b - self.a
        t = np.clip(((p - self.a) * ab).sum(1) / (ab * ab).sum(1), 0.0, 1.0)
        v = self.a + t[:, None] * ab - p
        n = np.linalg.norm(v, axis=1)
        i = int(np.argmin(n - self.r))
        return float(n[i] - self.r[i]), v[i] / max(n[i], 1e-9)

    def hit(self, p: np.ndarray, radius: float = DRONE_RADIUS) -> bool:
        """True if a sphere of ``radius`` [m] at ``p`` (3,) touches a bar."""
        return bool(self.distance(p) < radius)

    @cached_property
    def _axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Per bar: axis index, mask of the two cross coordinates, axis interval."""
        k = np.argmax(np.abs(self.b - self.a), axis=1)
        m = np.ones_like(self.a)
        m[np.arange(len(k)), k] = 0.0
        i = np.arange(len(k))
        return k, m, np.minimum(self.a, self.b)[i, k], np.maximum(self.a, self.b)[i, k]

    def ray_distances(self, origin: np.ndarray, dirs: np.ndarray, max_range: float) -> np.ndarray:
        """Distance along each unit ray ``dirs`` (k, 3) from ``origin`` to the first bar surface,
        ``max_range`` if none (an ideal depth sensor). Bars are axis-aligned capsules, as in
        :meth:`distance`: a cylinder around the axis plus a sphere at each end."""
        ab = self.b - self.a  # only bars within range can be hit: skip the others (speed)
        t = np.clip(((origin - self.a) * ab).sum(1) / (ab * ab).sum(1), 0.0, 1.0)
        near = np.linalg.norm(self.a + t[:, None] * ab - origin, axis=1) - self.r < max_range
        if not near.any():
            return np.full(len(dirs), float(max_range))
        k, m, lo, hi = (x[near] for x in self._axes)
        a, b, r2 = self.a[near], self.b[near], self.r[near] ** 2

        def first_hit(A, B, C):
            disc = B * B - 4 * A * C
            t = (-B - np.sqrt(np.maximum(disc, 0.0))) / (2 * np.maximum(A, 1e-12))
            t = np.where(C <= 0.0, 0.0, t)  # origin inside
            return np.where((disc >= 0.0) & (t >= 0.0) & (A > 1e-12), t, np.inf)

        oc = (origin - a) * m  # (n, 3)
        dd = (dirs ** 2) @ m.T  # (k, n): squared ray direction across each bar axis
        t = first_hit(dd, 2 * (dirs @ oc.T), (oc * oc).sum(1) - r2)
        with np.errstate(invalid="ignore"):  # inf * 0 for a miss parallel to the axis
            ax = origin[k] + t * dirs[:, k]  # axial coordinate of the hit
        t = np.where((ax >= lo) & (ax <= hi), t, np.inf)
        for end in (a, b):
            oe = origin - end
            t = np.minimum(t, first_hit(1.0, 2 * (dirs @ oe.T), (oe * oe).sum(1) - r2))
        return np.minimum(t.min(axis=1), max_range)


@dataclass
class Forest:
    seed: int
    density: str
    bars: Bars
    start: np.ndarray
    goal: np.ndarray
    occ: np.ndarray  # (nx, ny, nz) bool, inflated by DRONE_RADIUS + MARGIN, outside Z_FLY blocked

    def free_segment(self, p: np.ndarray, q: np.ndarray, clearance: float | None = None) -> bool:
        """True if the straight segment p -> q keeps ``clearance`` to every bar and stays in
        the flight space."""
        c = DRONE_RADIUS + MARGIN if clearance is None else clearance
        n = max(2, int(np.ceil(np.linalg.norm(q - p) / (RES / 2))) + 1)
        pts = p + np.linspace(0.0, 1.0, n)[:, None] * (q - p)
        return free_points(self, pts, c)

    def cell(self, p: np.ndarray) -> tuple[int, int, int]:
        """Index of the occupancy-grid cell that contains point ``p`` (clamped to the grid)."""
        i = np.floor((np.asarray(p) - SPACE[:, 0]) / RES).astype(int)
        return tuple(int(v) for v in np.clip(i, 0, np.array(self.occ.shape) - 1))

    def center(self, idx) -> np.ndarray:
        """Centre point [m] of the grid cell with index ``idx``."""
        return SPACE[:, 0] + (np.asarray(idx, float) + 0.5) * RES


def free_points(forest: Forest, pts: np.ndarray, clearance: float) -> bool:
    """True if all points ``pts`` (n, 3) are inside the flight space and at least ``clearance``
    [m] away from every bar surface.
    """
    inside = (np.all(pts[:, :2] >= SPACE[:2, 0]) and np.all(pts[:, :2] <= SPACE[:2, 1])
              and np.all(pts[:, 2] >= Z_FLY[0]) and np.all(pts[:, 2] <= Z_FLY[1]))
    return bool(inside and forest.bars.distance(pts).min() >= clearance)


def _sample_bars(rng: np.random.Generator, n_vert: int, n_hor: int) -> Bars:
    a, b, r = [], [], []
    while len(r) < n_vert + n_hor:
        rad = rng.uniform(0.05, 0.15)
        if len(r) < n_vert:
            x, y = rng.uniform(-BAR_X, BAR_X), rng.uniform(-3.8, 3.8)
            p, q = np.array([x, y, SPACE[2, 0]]), np.array([x, y, SPACE[2, 1]])
        else:
            ax = int(rng.integers(2))  # 0: along x, 1: along y
            length = rng.uniform(1.0, 4.0)
            c = np.array([rng.uniform(-BAR_X, BAR_X), rng.uniform(-3.8, 3.8),
                          rng.uniform(0.5, 2.5)])
            d = np.zeros(3)
            d[ax] = length / 2
            p, q = c - d, c + d
            p[0], q[0] = np.clip([p[0], q[0]], -BAR_X, BAR_X)
        a.append(p)
        b.append(q)
        r.append(rad)
    return Bars(np.array(a), np.array(b), np.array(r))


def _occupancy(bars: Bars) -> np.ndarray:
    n = np.round((SPACE[:, 1] - SPACE[:, 0]) / RES).astype(int)
    axes = [SPACE[k, 0] + (np.arange(n[k]) + 0.5) * RES for k in range(3)]
    occ = np.zeros(n, bool)
    gx, gy = np.meshgrid(axes[0], axes[1], indexing="ij")
    for k, z in enumerate(axes[2]):  # layer by layer: keeps the distance arrays small
        if not Z_FLY[0] <= z <= Z_FLY[1]:
            occ[:, :, k] = True
            continue
        pts = np.stack([gx, gy, np.full_like(gx, z)], axis=-1)
        occ[:, :, k] = bars.distance(pts) < DRONE_RADIUS + MARGIN
    return occ


@lru_cache(maxsize=64)
def make_forest_cached(seed: int, density: str) -> Forest:
    """``make_forest(seed, density)``, cached per worker process: every candidate of a benchmark
    flies the same few maps.
    """
    return make_forest(seed, density)


def make_forest(seed: int, density: str = "mid", max_tries: int = 50) -> Forest:
    """Deterministic map for ``(seed, density)``; resampled until A* finds a path.

    Args:
        seed: map seed.
        density: ``"sparse"``, ``"mid"`` or ``"dense"`` (number of vertical and horizontal
            bars, see ``DENSITIES``).
        max_tries: resampling attempts before giving up.
    """
    from dronelab.planning.search import astar

    rng = np.random.default_rng([seed, _DENSITY_ID[density], 4242])
    n_vert, n_hor = DENSITIES[density]
    for _ in range(max_tries):
        start = np.array([-3.5, rng.uniform(-2.0, 2.0), rng.uniform(0.7, 2.3)])
        goal = np.array([3.5, rng.uniform(-2.0, 2.0), rng.uniform(0.7, 2.3)])
        bars = _sample_bars(rng, n_vert, n_hor)
        f = Forest(seed, density, bars, start, goal, _occupancy(bars))
        if astar(f) is not None:
            return f
    raise RuntimeError(f"no reachable {density} forest for seed {seed}")
