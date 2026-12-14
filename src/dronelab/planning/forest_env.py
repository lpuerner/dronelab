"""RL on the bar forest: gymnasium environment (PPO), shared observation and validation score.

Task as in P: start at rest at the map start, fly through the goal window (0.5 x 0.5 m at
x = +3.5 m) as fast as possible; touching a bar (closer than ``DRONE_RADIUS``), the ground or
the ceiling at the top of the bars (``CEILING``; without it runs 2 and 3 learned to fly over
the forest), tilting over or crossing the goal plane outside the window is a crash. Time
limit: the duration of a straight 1 m/s course from start through the goal (``goal_course``),
~10 s. Maps: random density, seeds ``SEED0`` + 0..``N_SEEDS``-1 (disjoint from the P
validation 40 000+ and test 41 000+ maps), generated once into ``MAPS``
(``projects/planning/scripts/rl_maps.py``): building a map with its solvability check takes
~0.6 s, longer than an early training episode.
The action is the one of R3 / A2 (collective thrust + body rates through the tuned PID rate
loop).

The policy does not get the map or a path. It sees what an ideal depth sensor on board would
measure: ``n_az`` x ``len(elev)`` rays in the yaw frame (azimuths evenly around, elevations in
degrees; with ``cam`` also a forward depth camera, see :func:`ray_dirs`), distance to the first
bar surface (with ``room: true`` also floor and ceiling), capped at ``range`` and divided by it.
Observation:
goal centre relative to the drone (body frame), rays, body velocity, attitude (first two columns
of R), body rates, height, last action; optionally the last ``history`` steps of body velocity
and action (:class:`~dronelab.autonomy.gate_env.History`), so a later disturbance study can
start from the same observation space.

Reward per step: ``W_PROG`` x progress towards the goal centre - ``W_RATE`` |omega|^2 -
``W_DACT`` |delta a| - ``w_near`` x max(0, ``D_NEAR`` - clearance) (optional), + ``GOAL_BONUS``
on reaching the goal, - ``CRASH_PENALTY`` and episode end on a crash (as A2). Options of the
second run (literature in the planning README):
- ``crash_v``: the crash penalty grows with the speed, - ``crash_v`` |v|^2 on top (Zhao 2024);
- ``w_approach``: - ``w_approach`` x v_c dt x max(0, 1 - gap / ``D_APPROACH``)^2, v_c the speed
  towards the nearest bar and gap its clearance minus the drone radius (after Lee 2026): passing
  a bar costs nothing, flying at it does; at contact it cancels a progress reward of the same
  speed when ``w_approach`` = ``W_PROG``; with ``rays.room`` floor and ceiling count as well;
- ``curriculum``: [[from_step, [densities]], ...], the densities drawn for training from that
  total step on (validation always flies all three).
Options of the imitation run (``rl_il``): ``rays.window``: the rays also see the goal wall (the
goal plane outside the window, crossing it there is a crash); ``goal_bonus`` instead of
``GOAL_BONUS``; ``w_time``: - ``w_time`` per second; ``timeout_penalty`` at the time limit;
``w_align``: potential-based pull towards the window centre in the last ``D_ALIGN`` before the
goal plane, Phi = -``w_align`` x max(0, 1 - (x_goal - x) / ``D_ALIGN``) x |lateral offset|.
``rays.stack``: the camera images of the last ``stack`` steps (:class:`CamStack`), for the CNN
policy (``dronelab.planning.forest_net``).
"""

from __future__ import annotations

import statistics
from functools import cache
from pathlib import Path

import gymnasium as gym
import numpy as np

from dronelab.autonomy.gate_env import HIST_FEATURES, History
from dronelab.control.rl_env import MAX_RATE, TrackingEnv
from dronelab.core.backends.base import DroneState
from dronelab.core.config import DisturbanceConfig, InitNoiseConfig
from dronelab.core.eval.parallel import EpisodeSpec
from dronelab.core.eval.runner import check_crash, sample_initial_state
from dronelab.core.models.rigid_body import quat_to_rot
from dronelab.core.tasks.courses import Course, CourseLimits, _Path, _SpeedProfile
from dronelab.core.tasks.gates import DRONE_RADIUS, Gate
from dronelab.planning.forest import DENSITIES, Bars, Forest, make_forest

SEED0, N_SEEDS = 42_000, 500  # training maps per density
MAPS = Path("data/forest_maps/train.npz")
VAL_SEEDS = range(40_000, 40_020)  # the P validation maps, every density
RUN_OUT = 1.0  # [m] the time-limit course continues behind the goal (as the P plans)
W_PROG, GOAL_BONUS, CRASH_PENALTY = 10.0, 5.0, 20.0
W_RATE, W_DACT = 0.002, 0.05
D_NEAR = 0.30  # [m] clearance below which the optional proximity penalty starts
D_APPROACH = 1.0  # [m] gap (clearance - drone radius) below which approaching a bar is penalised
V_YAW = 0.5  # [m/s] ``yaw_follow``: below this speed the camera turns towards the goal
D_ALIGN = 1.0  # [m] before the goal plane: ``w_align`` pulls towards the window centre
CEILING = 3.0  # [m] top of the bars and of the flight space: higher is a crash (``ceiling``)
RAYS = {"n_az": 16, "elev": [-30.0, 0.0, 30.0], "range": 3.0}
BASE_DIM = 3 + 3 + 6 + 3 + 1 + 4  # goal, velocity, attitude, rates, height, last action


def ray_dirs(n_az: int, elev: list[float], cam: dict | None = None) -> np.ndarray:
    """Unit rays in the yaw frame: ``n_az`` x ``len(elev)`` evenly around, plus (``cam``) a
    forward depth camera of ``nx`` x ``ny`` rays over ``h_fov`` x ``v_fov`` degrees."""
    az = np.arange(n_az) * 2 * np.pi / n_az
    el = np.radians(elev)
    if cam:
        h, v = np.radians(cam["h_fov"]) / 2, np.radians(cam["v_fov"]) / 2
        az = np.concatenate([az, np.linspace(-h, h, cam["nx"])])
        el = np.concatenate([el, np.linspace(-v, v, cam["ny"])])
    ring = [(a, e) for a in az[:n_az] for e in el[:len(elev)]]
    grid = [(a, e) for a in az[n_az:] for e in el[len(elev):]]
    a, e = np.array(ring + grid).T
    return np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1)


def sensor_dirs(rays: dict) -> np.ndarray:
    """Ray directions (n, 3) in the yaw frame for a sensor config ``rays`` (see ``ray_dirs``)."""
    return ray_dirs(rays["n_az"], rays["elev"], rays.get("cam"))


def n_cam(rays: dict) -> int:
    """Number of camera rays (``nx * ny``) in the sensor config ``rays``; 0 without camera."""
    c = rays.get("cam")
    return c["nx"] * c["ny"] if c else 0


def obs_dim(rays: dict, history: int) -> int:
    """Length of the observation vector for the sensor config ``rays`` and ``history`` past steps
    (including the stacked camera frames).
    """
    return (BASE_DIM + len(sensor_dirs(rays)) + HIST_FEATURES * history
            + n_cam(rays) * (int(rays.get("stack", 1)) - 1))


class CamStack:
    """Appends the camera images of the previous ``stack - 1`` steps (newest first) to the
    observation (after the history); right after ``reset`` they repeat the current image."""

    def __init__(self, rays: dict):
        self.k, self.n = int(rays.get("stack", 1)) - 1, n_cam(rays)
        self.at = 3 + rays["n_az"] * len(rays["elev"])  # camera image after goal + ring rays
        self.buf = np.zeros((max(self.k, 0), self.n), np.float32)
        self.fresh = True

    def reset(self) -> None:
        self.fresh = True

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if self.k <= 0:
            return obs
        img = obs[self.at:self.at + self.n]
        if self.fresh:
            self.buf[:], self.fresh = img, False
        out = np.concatenate([obs, self.buf.ravel()])
        self.buf = np.roll(self.buf, 1, axis=0)
        self.buf[0] = img
        return out


def make_history(rays: dict, history: int) -> History:
    """History buffer of ``history`` past steps for the sensor config ``rays``."""
    return History(history, vel_at=3 + len(sensor_dirs(rays)))


def room_ray_distances(origin: np.ndarray, dirs: np.ndarray, max_range: float) -> np.ndarray:
    """Distance along each unit ray to the floor (z = 0) or the ceiling (``CEILING``).

    Args:
        origin: ray origin (3,) [m].
        dirs: unit ray directions (n, 3) in the world frame.
        max_range: distances are capped here [m].
    """
    dz = dirs[:, 2]
    with np.errstate(divide="ignore"):
        t = np.where(dz < 0, -origin[2] / dz, np.where(dz > 0, (CEILING - origin[2]) / dz, np.inf))
    return np.minimum(np.maximum(t, 0.0), max_range)


def window_ray_distances(origin: np.ndarray, dirs: np.ndarray, goal: np.ndarray,
                         max_range: float) -> np.ndarray:
    """Distance along each unit ray to the goal wall: the plane x = goal x outside the window
    (rays through the window opening see nothing).

    Args:
        origin: ray origin (3,) [m].
        dirs: unit ray directions (n, 3) in the world frame.
        goal: centre of the goal window (3,) [m].
        max_range: distances are capped here [m].
    """
    gate = goal_gate(goal)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (goal[0] - origin[0]) / dirs[:, 0]
        q = origin + t[:, None] * dirs
        inside = ((np.abs(q[:, 1] - goal[1]) < gate.width / 2)
                  & (np.abs(q[:, 2] - goal[2]) < gate.height / 2))
        hit = (dirs[:, 0] > 0) & (t >= 0) & ~inside
    return np.where(hit, np.minimum(t, max_range), max_range)


def forest_observation(s: DroneState, bars: Bars, goal: np.ndarray, dirs: np.ndarray,
                       max_range: float, last_action: np.ndarray,
                       room: bool = False, window: bool = False) -> np.ndarray:
    """Observation of the forest policy, shared by the environment and the benchmark wrapper.

    Args:
        s: current state.
        bars: obstacles of the map.
        goal: goal position (3,) [m].
        dirs: ray directions (n, 3) in the yaw frame (``sensor_dirs``); rotated with the yaw.
        max_range: sensor range [m]; distances are divided by it.
        last_action: the previous policy action (4,).
        room: the rays also see floor and ceiling.
        window: the rays also see the goal wall around the window.

    Returns goal direction (body frame), ray distances, velocity (body frame), the first two
    columns of the attitude, body rates, height and the last action.
    """
    R = quat_to_rot(s.quat)
    c, sn = np.cos(s.rpy[2]), np.sin(s.rpy[2])
    yaw = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
    origin, d = np.asarray(s.pos, float), dirs @ yaw.T
    rays = bars.ray_distances(origin, d, max_range)
    if room:
        rays = np.minimum(rays, room_ray_distances(origin, d, max_range))
    if window:
        rays = np.minimum(rays, window_ray_distances(origin, d, goal, max_range))
    rays = rays / max_range
    return np.concatenate([R.T @ (goal - s.pos), rays, R.T @ s.vel, R[:, :2].T.ravel(),
                           R.T @ s.ang_vel, [s.pos[2]], last_action]).astype(np.float32)


def yaw_follow(a: np.ndarray, s: DroneState, goal: np.ndarray, gain: float) -> np.ndarray:
    """Replace the yaw-rate action so the forward camera looks along the horizontal flight
    direction (towards the goal below ``V_YAW``); ``gain`` [1/s] on the heading error.
    shortcut: flying backwards faster than V_YAW turns the drone round; add hysteresis if the
    policy brakes that hard."""
    v = np.asarray(s.vel[:2], float)
    d = v if np.hypot(*v) > V_YAW else (np.asarray(goal) - s.pos)[:2]
    err = (np.arctan2(d[1], d[0]) - s.rpy[2] + np.pi) % (2 * np.pi) - np.pi
    a = np.array(a, np.float32)
    a[3] = np.clip(gain * err / MAX_RATE[2], -1.0, 1.0)
    return a


class WithCeiling:
    """Obstacles of a policy flight for ``run_episode``: the bars and the ceiling (closer than
    ``DRONE_RADIUS`` to either is a crash, reported as ``obstacle``)."""

    def __init__(self, bars: Bars):
        self.bars = bars

    def distance(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, float)
        return np.minimum(self.bars.distance(p), CEILING - p[..., 2])


def goal_gate(goal: np.ndarray) -> Gate:
    """Frameless gate (window) at ``goal`` facing +x: crossing its plane ends the flight."""
    return Gate(center=np.asarray(goal, float), normal=np.array([1.0, 0.0, 0.0]))


def goal_course(seed: int, density: str, start: np.ndarray, goal: np.ndarray) -> Course:
    """Straight 1 m/s course start -> goal -> RUN_OUT: start point and time limit of a flight
    (the policy ignores its reference).

    Args:
        seed: map seed (stored in the course).
        density: map density (stored in the course params).
        start: start position (3,) [m].
        goal: goal position (3,) [m].
    """
    path = _Path(np.array([start, (start + goal) / 2, goal, goal + [RUN_OUT, 0.0, 0.0]]))
    return Course(family="forest", seed=seed, speed=1.0, start=np.asarray(start, float),
                  params={"density": density}, hold_time=1.0, path=path,
                  profile=_SpeedProfile(path.length, 1.0, CourseLimits().ramp_acc))


def map_arrays(seed: int, density: str) -> dict:
    """Bars, start and goal of the map ``(seed, density)`` as arrays (the planners' occupancy grid
    is not kept).
    """
    f = make_forest(seed, density)
    return {"a": f.bars.a, "b": f.bars.b, "r": f.bars.r, "start": f.start, "goal": f.goal}


@cache
def _training_maps() -> dict:
    if not MAPS.exists():
        raise FileNotFoundError(f"{MAPS} missing: python projects/planning/scripts/rl_maps.py")
    return dict(np.load(MAPS))


def _training_map(i: int, density: str) -> tuple[Bars, np.ndarray, np.ndarray]:
    m = _training_maps()
    return (Bars(m[f"{density}_a"][i], m[f"{density}_b"][i], m[f"{density}_r"][i]),
            m[f"{density}_start"][i], m[f"{density}_goal"][i])


class ForestEnv(TrackingEnv):
    def __init__(self, rank: int = 0, stream: int = 0, seed0: int = SEED0,
                 rays: dict | None = None, history: int = 0, w_near: float = 0.0,
                 crash_v: float = 0.0, w_approach: float = 0.0,
                 curriculum: list | None = None, n_envs: int = 1, t0: int = 0,
                 goal_bonus: float = GOAL_BONUS, w_time: float = 0.0,
                 timeout_penalty: float = 0.0, w_align: float = 0.0, yaw_follow: float = 0.0,
                 **kw):
        super().__init__(rank=rank, stream=stream, seed0=seed0, **kw)
        self.rays = {**RAYS, **(rays or {})}
        self.dirs = sensor_dirs(self.rays)
        self.hist = make_history(self.rays, history)
        self.stack = CamStack(self.rays)
        self.w_near, self.crash_v, self.w_approach = w_near, crash_v, w_approach
        self.goal_bonus, self.w_time = goal_bonus, w_time
        self.timeout_penalty, self.w_align = timeout_penalty, w_align
        self.yaw_follow = yaw_follow  # gain [1/s], 0: the policy turns itself
        self.curriculum = curriculum or [[0, list(DENSITIES)]]
        # total training steps ~ t0 (resume point) + all envs stepping in lockstep
        self.n_envs, self.t0_steps, self.own_steps = n_envs, t0, 0
        self.observation_space = gym.spaces.Box(-np.inf, np.inf,
                                                (obs_dim(self.rays, history),), np.float32)

    def densities(self) -> list[str]:
        total = self.t0_steps + self.n_envs * self.own_steps
        return [d for s, d in self.curriculum if s <= total][-1]

    def _sample_task(self, rng: np.random.Generator) -> None:
        ds = self.densities()
        self.density = ds[int(rng.integers(len(ds)))]
        i = int(rng.integers(N_SEEDS))
        self.bars, start, self.goal = _training_map(i, self.density)
        self.map_seed = SEED0 + i  # make_forest(map_seed, density) is this map (imitation expert)
        self.course = goal_course(self.seed0 + i, self.density, start, self.goal)
        self.gate, self.t0 = goal_gate(self.goal), 0.0

    def _obs(self, s: DroneState) -> np.ndarray:
        return self.stack(self.hist(forest_observation(s, self.bars, self.goal, self.dirs,
                                            self.rays["range"], self.act_map.a_f,
                                            self.rays.get("room", False),
                                            self.rays.get("window", False))))

    def _align(self, p: np.ndarray) -> float:
        """Potential of the ``w_align`` shaping term."""
        ramp = max(0.0, 1.0 - (self.goal[0] - p[0]) / D_ALIGN) if p[0] < self.goal[0] else 0.0
        return -self.w_align * ramp * float(np.linalg.norm(p[1:] - self.goal[1:]))

    def _nearest(self, p: np.ndarray, d: float, u: np.ndarray) -> tuple[float, np.ndarray]:
        """Clearance to and direction of the nearest surface for the approach penalty: the bar
        (``d``, ``u``) or, with ``rays.room``, floor or ceiling if closer."""
        if self.rays.get("room", False):
            for dz, uz in ((p[2], -1.0), (CEILING - p[2], 1.0)):
                if dz < d:
                    d, u = dz, np.array([0.0, 0.0, uz])
        return d, u

    def reset(self, seed: int | None = None, options=None):
        gym.Env.reset(self, seed=seed)
        rng = np.random.default_rng([self.seed0, self.stream, self.rank, self.n_episodes])
        self.n_episodes += 1
        self._sample_task(rng)
        self.be.set_disturbances(DisturbanceConfig(**self._disturbances(rng)))
        ep_seed = int(rng.integers(2**31))
        p0, rpy0, v0 = sample_initial_state(self.course.start, ep_seed,
                                            InitNoiseConfig(enabled=True))
        self.state = self.be.reset(p0, seed=ep_seed, init_rpy=rpy0, init_vel=v0)
        self.act_map.reset()
        self.hist.reset()
        self.stack.reset()
        self.k = 0
        self.ep_terms = {}
        self.n_steps = int(self.course.duration / self.dt)
        self.last_action = np.zeros(self.act_map.n, np.float32)
        self.d_prev = float(np.linalg.norm(self.goal - self.state.pos))
        self.phi_prev = self._align(self.state.pos)
        return self._obs(self.be.observe()), {}

    def step(self, action):
        a = np.clip(np.asarray(action, np.float32), -1.0, 1.0)
        p0 = self.state.pos.copy()
        seen = self.be.observe()
        if self.yaw_follow:
            a = yaw_follow(a, seen, self.goal, self.yaw_follow)
        rpm = self.act_map(a, seen)
        self.state = self.be.step(rpm)
        self.k += 1
        self.own_steps += 1
        s = self.state
        d = float(np.linalg.norm(self.goal - s.pos))
        w = quat_to_rot(s.quat).T @ s.ang_vel
        clearance, u_bar = self.bars.nearest(s.pos)
        surface, toward = self._nearest(s.pos, clearance, u_bar)
        gap = surface - DRONE_RADIUS
        terms = {"progress": W_PROG * (self.d_prev - d), "rate": -W_RATE * float(w @ w),
                 "dact": -W_DACT * float(np.linalg.norm(a - self.last_action)),
                 "near": -self.w_near * max(0.0, D_NEAR - clearance),
                 "approach": -self.w_approach * max(0.0, float(s.vel @ toward)) * self.dt
                 * max(0.0, 1.0 - gap / D_APPROACH) ** 2,
                 "goal": 0.0, "crash": 0.0, "time": -self.w_time * self.dt,
                 "align": 0.0, "timeout": 0.0}
        phi = self._align(s.pos)
        terms["align"], self.phi_prev = phi - self.phi_prev, phi
        self.d_prev, self.last_action = d, a
        crash = check_crash(self.k * self.dt, s.pos, s.rpy, self.arena)
        if not crash and clearance < DRONE_RADIUS:
            crash = "obstacle"
        if not crash and s.pos[2] > CEILING - DRONE_RADIUS:
            crash = "ceiling"
        cross = None if crash else self.gate.crossing(p0, s.pos)
        reached = cross is not None and cross[0]
        if cross is not None and not reached:
            crash = "goal_missed"
        if reached:
            terms["goal"] = self.goal_bonus
        if crash:
            terms["crash"] = -CRASH_PENALTY - self.crash_v * float(s.vel @ s.vel)
        terminated = bool(crash) or reached
        truncated = not terminated and self.k >= self.n_steps
        if truncated:
            terms["timeout"] = -self.timeout_penalty
        for k, v in terms.items():
            self.ep_terms[k] = self.ep_terms.get(k, 0.0) + v
        info = {"crash": crash, "reached": reached}
        if terminated or truncated:  # episode sums per term, logged by train_rl
            info["terms"] = {**self.ep_terms, "steps": self.k, "reached": float(reached),
                             "crashed": float(bool(crash)),
                             "end_speed": float(np.linalg.norm(s.vel))}
        return self._obs(self.be.observe()), float(sum(terms.values())), terminated, truncated, info


# ------------------------------------------------------------------------------ validation
def validation_specs(controller: str, gains: dict | None, seeds=VAL_SEEDS,
                     **kw) -> list[EpisodeSpec]:
    """The P validation maps (every density), flown by a policy (no waypoints).

    Args:
        controller: controller name.
        gains: policy parameters (model and normaliser paths).
        seeds: map seeds per density.
        **kw: passed on to every ``EpisodeSpec``.
    """
    return [EpisodeSpec(controller, "forest", 0.0, s, gains=gains, forest={"density": d},
                        tags={"density": d}, **kw) for d in DENSITIES for s in seeds]


def forest_score(rows: list[dict]) -> dict:
    """Keys as :func:`dronelab.autonomy.race.race_score` (``lap_median`` = median time to goal),
    so its selection rule ``better`` applies; J: mean time with a failure counted as the time
    limit."""
    ok = [r for r in rows if r.get("goal_reached") in (1.0, "1.0", True)]
    times = [float(r["goal_time"]) if r in ok else float(r["time_limit"]) for r in rows]
    return {"success": len(ok) / len(rows),
            "lap_median": statistics.median(float(r["goal_time"]) for r in ok) if ok
            else float("nan"),
            "crash_rate": sum(float(r["crashed"]) for r in rows) / len(rows),
            "J": sum(times) / len(times)}


def forest_of(course: Course) -> Forest:
    """The map of a forest course (from its seed and density)."""
    from dronelab.planning.forest import make_forest_cached

    return make_forest_cached(course.seed, course.params["density"])
