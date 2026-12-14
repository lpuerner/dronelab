"""P2 back ends: waypoints -> flyable course with acceleration budget a = acc_frac * g.

* ``spline`` – the A1 planner: cubic spline through the waypoints, curvature-limited speed
  profile (forward / backward pass, friction circle).
* ``minsnap`` – minimum snap (Mellinger & Kumar 2011): one 7th-order polynomial per segment,
  at rest at both ends, C6-continuous at the waypoints (the unconstrained optimum of the snap
  integral, Richter et al. 2016, so a linear solve suffices). Segment times proportional to
  segment length, then all scaled by one factor until the peak acceleration equals the budget
  (and the speed stays <= v_max); scaling time does not change the geometry.
* ``minsnap_opt`` – the same with optimised relative segment times (shortest total time after
  the scaling).

Both get a fly-through end: the path continues ``RUN_OUT`` m along +x behind the goal (the
episode ends when the drone reaches the goal). A smooth trajectory that comes closer than
``DRONE_RADIUS + MARGIN / 2`` to a bar gets the midpoint of the offending straight segment as
an extra waypoint (at most ``REPAIRS`` rounds, else the plan fails); the same if it first
crosses the goal plane more than ``GOAL_TOL`` from the goal.
"""

from __future__ import annotations

from math import factorial

import numpy as np

from dronelab.autonomy.planner import curvature_profile
from dronelab.core.tasks.courses import Course, CourseLimits, G, _difficulty, _Path
from dronelab.core.tasks.gates import DRONE_RADIUS
from dronelab.planning.forest import MARGIN, Forest

RUN_OUT = 1.0  # [m] behind the goal
REPAIRS = 10
SMOOTH_CLEARANCE = DRONE_RADIUS + MARGIN / 2
ORDER = 7
GOAL_TOL = 0.10  # [m] planned goal-plane crossing from the window centre (window half 0.25 m)


class TableProfile:
    """Arc length, speed and tangential acceleration over time from sampled tables (same
    interface as the speed profiles of ``dronelab.core.tasks.courses``)."""

    def __init__(self, t: np.ndarray, s: np.ndarray, sd: np.ndarray, sdd: np.ndarray):
        self._t, self._s, self._sd, self._sdd = t, s, sd, sdd
        self.length = float(s[-1])
        self.v = float(sd.max())

    @property
    def t_end(self) -> float:
        return float(self._t[-1])

    def many(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t = np.atleast_1d(t)
        return (np.interp(t, self._t, self._s), np.interp(t, self._t, self._sd),
                np.interp(t, self._t, self._sdd))

    def __call__(self, t: float) -> tuple[float, float, float]:
        s, sd, sdd = self.many(np.array([t]))
        return float(s[0]), float(sd[0]), float(sdd[0])


# ------------------------------------------------------------------------- minimum snap
_K = np.arange(ORDER + 1)
_FAC = np.array([[factorial(k) / factorial(k - r) if k >= r else 0.0 for k in _K]
                 for r in range(ORDER + 1)])


def _dpow(r: int, tau):
    """r-th derivative of [1, tau, ..., tau^ORDER] w.r.t. tau (tau scalar or (k,))."""
    tau = np.asarray(tau, float)
    return _FAC[r] * tau[..., None] ** np.maximum(_K - r, 0)


def minsnap_coeffs(pts: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Coefficients (m, ORDER + 1, 3) in normalised time tau = t / T_i of every segment.

    Args:
        pts: waypoints (m + 1, 3) [m]; the drone is at rest at the first and the last.
        T: duration of each of the m segments [s].
    """
    m, n = len(T), ORDER + 1
    A = np.zeros((n * m, n * m))
    b = np.zeros((n * m, 3))
    row = 0

    def put(seg, vec, rhs=None):
        nonlocal row
        A[row, seg * n:(seg + 1) * n] = vec
        if rhs is not None:
            b[row] = rhs
        row += 1

    for i in range(m):  # positions at both ends of every segment
        put(i, _dpow(0, 0.0), pts[i])
        put(i, _dpow(0, 1.0), pts[i + 1])
    for r in (1, 2, 3):  # at rest at start and end
        put(0, _dpow(r, 0.0) / T[0] ** r)
        put(m - 1, _dpow(r, 1.0) / T[-1] ** r)
    for i in range(m - 1):  # derivatives 1..6 continuous at inner waypoints
        for r in range(1, ORDER):
            A[row, i * n:(i + 1) * n] = _dpow(r, 1.0) / T[i] ** r
            A[row, (i + 1) * n:(i + 2) * n] = -_dpow(r, 0.0) / T[i + 1] ** r
            row += 1
    return np.linalg.solve(A, b).reshape(m, n, 3)


def minsnap_eval(c: np.ndarray, T: np.ndarray, t: np.ndarray, r: int = 0) -> np.ndarray:
    """r-th time derivative at times t (clipped to the trajectory).

    Args:
        c: coefficients from ``minsnap_coeffs``.
        T: segment durations [s].
        t: times [s].
        r: derivative order (0 = position).
    """
    edges = np.concatenate([[0.0], np.cumsum(T)])
    t = np.clip(t, 0.0, edges[-1])
    i = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, len(T) - 1)
    tau = (t - edges[i]) / T[i]
    basis = _dpow(r, tau)  # (k, ORDER + 1)
    return np.einsum("kn,knd->kd", basis, c[i]) / T[i][:, None] ** r


def _scale(pts: np.ndarray, T: np.ndarray, a: float, v_max: float) -> float:
    """Factor k for the segment times so that peak acceleration = a (speed <= v_max)."""
    c = minsnap_coeffs(pts, T)
    ts = np.linspace(0.0, T.sum(), 1000)
    acc = np.linalg.norm(minsnap_eval(c, T, ts, 2), axis=1).max()
    vel = np.linalg.norm(minsnap_eval(c, T, ts, 1), axis=1).max()
    return max(np.sqrt(acc / a), vel / v_max)  # acc ~ 1/k^2, vel ~ 1/k; same geometry


def _times(pts: np.ndarray, a: float, v_max: float, optimize: bool) -> np.ndarray:
    """Segment times: proportional to length, or (``optimize``) the relative times that give
    the shortest total time after scaling (Powell on log T, Richter et al. 2016 idea)."""
    T = np.maximum(np.linalg.norm(np.diff(pts, axis=0), axis=1), 0.05)
    if optimize:
        from scipy.optimize import minimize

        def total(x):
            Tx = np.exp(x)
            return _scale(pts, Tx, a, v_max) * Tx.sum()

        x = minimize(total, np.log(T), method="Powell",
                     options={"maxfev": 60 * len(T), "xtol": 1e-2, "ftol": 1e-3}).x
        T = np.exp(x) if total(x) < total(np.log(T)) else T
    return T * _scale(pts, T, a, v_max)


# ------------------------------------------------------------------------------ repair
def _first_violation(forest: Forest, pos: np.ndarray) -> int | None:
    bad = forest.bars.distance(pos) < SMOOTH_CLEARANCE
    lo, hi = np.array([-4.0, -4.0, 0.2]), np.array([4.0 + RUN_OUT + 0.6, 4.0, 2.8])
    bad |= np.any(pos < lo, axis=1) | np.any(pos > hi, axis=1)
    # the first crossing of the goal plane must go through the goal window (an overshooting
    # polynomial can cross beside it before it comes back to the goal)
    cross = np.nonzero((pos[:-1, 0] < forest.goal[0]) & (pos[1:, 0] >= forest.goal[0]))[0]
    if len(cross) and np.abs(pos[cross[0] + 1, 1:] - forest.goal[1:]).max() > GOAL_TOL:
        bad[cross[0] + 1] = True
    idx = np.nonzero(bad)[0]
    return int(idx[0]) if len(idx) else None


def _insert(pts: np.ndarray, seg: int) -> np.ndarray:
    return np.insert(pts, seg + 1, (pts[seg] + pts[seg + 1]) / 2, axis=0)


def _spline(forest, pts, a, v_max):
    for _ in range(REPAIRS + 1):
        path = _Path(pts)
        bad = _first_violation(forest, path.pos)
        if bad is None:
            return path, curvature_profile(path, a, v_max), pts
        # waypoint i sits at the path sample closest to it (monotone along the path)
        s_wp = [int(np.argmin(np.linalg.norm(path.pos - p, axis=1))) for p in pts]
        pts = _insert(pts, int(np.searchsorted(s_wp, bad, side="right")) - 1)
    return None


def _minsnap(forest, pts, a, v_max, optimize=False):
    for _ in range(REPAIRS + 1):
        T = _times(pts, a, v_max, optimize)
        c = minsnap_coeffs(pts, T)
        t = np.arange(0.0, T.sum(), 0.002)
        pos = minsnap_eval(c, T, t)
        bad = _first_violation(forest, pos)
        if bad is None:
            break
        edges = np.cumsum(T)
        pts = _insert(pts, int(np.searchsorted(edges, t[bad])))
    else:
        return None
    vel, acc = minsnap_eval(c, T, t, 1), minsnap_eval(c, T, t, 2)
    sd = np.linalg.norm(vel, axis=1)
    sdd = np.einsum("kd,kd->k", vel, acc) / np.maximum(sd, 1e-6)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pos, axis=0), axis=1))])
    keep = np.concatenate([[0], np.nonzero(np.diff(np.floor(s / 0.05)))[0] + 1, [len(s) - 1]])
    path = _Path(pos[np.unique(keep)])  # arc-length spline through the samples (every 5 cm)
    return path, TableProfile(t, s * path.length / s[-1], sd, sdd), pts


def _minsnap_opt(forest, pts, a, v_max):
    return _minsnap(forest, pts, a, v_max, optimize=True)


BACKENDS = {"spline": _spline, "minsnap": _minsnap, "minsnap_opt": _minsnap_opt}


def flight_course(forest: Forest, waypoints: np.ndarray, backend: str, acc_frac: float,
                  v_max: float = 5.0) -> Course | None:
    """Course from start through the waypoints to the goal and RUN_OUT beyond, or None.

    Args:
        forest: map (start, goal, collision check of the smoothed path).
        waypoints: front-end waypoints (k, 3) from start to goal.
        backend: ``"spline"``, ``"minsnap"`` or ``"minsnap_opt"`` (see ``BACKENDS``).
        acc_frac: acceleration budget as a fraction of g.
        v_max: upper speed limit [m/s].
    """
    pts = np.vstack([waypoints, forest.goal + np.array([RUN_OUT, 0.0, 0.0])])
    out = BACKENDS[backend](forest, pts, acc_frac * G, v_max)
    if out is None:
        return None
    path, profile, used = out
    course = Course(family="forest", seed=forest.seed, speed=v_max, start=forest.start.copy(),
                    params={"density": forest.density, "backend": backend,
                            "acc_frac": acc_frac, "waypoints": len(used)},
                    hold_time=1.0, path=path, profile=profile, speed_profile=backend)
    course.difficulty = _difficulty(course, CourseLimits())
    return course

