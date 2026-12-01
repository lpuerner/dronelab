"""RL on the bar forest: gymnasium environment (PPO), shared observation and validation score.

Task as in P: start at rest at the map start, fly through the goal window (0.5 x 0.5 m at
x = +3.5 m) as fast as possible; touching a bar (closer than ``DRONE_RADIUS``), the ground,
tilting over or crossing the goal plane outside the window is a crash. Time limit: the duration
of a straight 1 m/s course from start through the goal (``goal_course``), ~10 s. Maps: random
density, seeds ``SEED0`` + 0..``N_SEEDS``-1 (disjoint from the P validation 40 000+ and test
41 000+ maps), generated once into ``MAPS`` (``projects/planning/scripts/rl_maps.py``): building
a map with its solvability check takes ~0.6 s, longer than an early training episode.
The action is the one of R3 / A2 (collective thrust + body rates through the tuned PID rate
loop).

The policy does not get the map or a path. It sees what an ideal depth sensor on board would
measure: ``n_az`` x ``len(elev)`` rays in the yaw frame (azimuths evenly around, elevations in
degrees), distance to the first bar surface, capped at ``range`` and divided by it. Observation:
goal centre relative to the drone (body frame), rays, body velocity, attitude (first two columns
of R), body rates, height, last action; optionally the last ``history`` steps of body velocity
and action (:class:`~dronelab.autonomy.gate_env.History`), so a later disturbance study can
start from the same observation space.

Reward per step: ``W_PROG`` x progress towards the goal centre - ``W_RATE`` |omega|^2 -
``W_DACT`` |delta a| - ``w_near`` x max(0, ``D_NEAR`` - clearance) (optional), + ``GOAL_BONUS``
on reaching the goal, - ``CRASH_PENALTY`` and episode end on a crash (as A2).
"""

from __future__ import annotations

import statistics
from functools import cache
from pathlib import Path

import gymnasium as gym
import numpy as np

from dronelab.autonomy.gate_env import HIST_FEATURES, History
from dronelab.control.rl_env import TrackingEnv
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
RAYS = {"n_az": 16, "elev": [-30.0, 0.0, 30.0], "range": 3.0}
BASE_DIM = 3 + 3 + 6 + 3 + 1 + 4  # goal, velocity, attitude, rates, height, last action


def ray_dirs(n_az: int, elev: list[float]) -> np.ndarray:
    """(n_az * len(elev), 3) unit rays in the yaw frame."""
    az = np.arange(n_az) * 2 * np.pi / n_az
    el = np.radians(elev)
    a, e = np.meshgrid(az, el, indexing="ij")
    return np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1).reshape(-1, 3)


def obs_dim(rays: dict, history: int) -> int:
    return BASE_DIM + rays["n_az"] * len(rays["elev"]) + HIST_FEATURES * history


def make_history(rays: dict, history: int) -> History:
    return History(history, vel_at=3 + rays["n_az"] * len(rays["elev"]))


def forest_observation(s: DroneState, bars: Bars, goal: np.ndarray, dirs: np.ndarray,
                       max_range: float, last_action: np.ndarray) -> np.ndarray:
    """Observation of the forest policy, shared by the environment and the benchmark wrapper."""
    R = quat_to_rot(s.quat)
    c, sn = np.cos(s.rpy[2]), np.sin(s.rpy[2])
    yaw = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
    rays = bars.ray_distances(np.asarray(s.pos, float), dirs @ yaw.T, max_range) / max_range
    return np.concatenate([R.T @ (goal - s.pos), rays, R.T @ s.vel, R[:, :2].T.ravel(),
                           R.T @ s.ang_vel, [s.pos[2]], last_action]).astype(np.float32)


def goal_gate(goal: np.ndarray) -> Gate:
    return Gate(center=np.asarray(goal, float), normal=np.array([1.0, 0.0, 0.0]))


def goal_course(seed: int, density: str, start: np.ndarray, goal: np.ndarray) -> Course:
    """Straight 1 m/s course start -> goal -> RUN_OUT: start point and time limit of a flight
    (the policy ignores its reference)."""
    path = _Path(np.array([start, (start + goal) / 2, goal, goal + [RUN_OUT, 0.0, 0.0]]))
    return Course(family="forest", seed=seed, speed=1.0, start=np.asarray(start, float),
                  params={"density": density}, hold_time=1.0, path=path,
                  profile=_SpeedProfile(path.length, 1.0, CourseLimits().ramp_acc))


def map_arrays(seed: int, density: str) -> dict:
    """Bars, start and goal of a map (the planners' occupancy grid is not kept)."""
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
                 rays: dict | None = None, history: int = 0, w_near: float = 0.0, **kw):
        super().__init__(rank=rank, stream=stream, seed0=seed0, **kw)
        self.rays = {**RAYS, **(rays or {})}
        self.dirs = ray_dirs(self.rays["n_az"], self.rays["elev"])
        self.hist = make_history(self.rays, history)
        self.w_near = w_near
        self.observation_space = gym.spaces.Box(-np.inf, np.inf,
                                                (obs_dim(self.rays, history),), np.float32)

    def _sample_task(self, rng: np.random.Generator) -> None:
        self.density = list(DENSITIES)[int(rng.integers(len(DENSITIES)))]
        i = int(rng.integers(N_SEEDS))
        self.bars, start, self.goal = _training_map(i, self.density)
        self.course = goal_course(self.seed0 + i, self.density, start, self.goal)
        self.gate, self.t0 = goal_gate(self.goal), 0.0

    def _obs(self, s: DroneState) -> np.ndarray:
        return self.hist(forest_observation(s, self.bars, self.goal, self.dirs,
                                            self.rays["range"], self.act_map.a_f))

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
        self.k = 0
        self.n_steps = int(self.course.duration / self.dt)
        self.last_action = np.zeros(self.act_map.n, np.float32)
        self.d_prev = float(np.linalg.norm(self.goal - self.state.pos))
        return self._obs(self.be.observe()), {}

    def step(self, action):
        a = np.clip(np.asarray(action, np.float32), -1.0, 1.0)
        p0 = self.state.pos.copy()
        rpm = self.act_map(a, self.be.observe())
        self.state = self.be.step(rpm)
        self.k += 1
        s = self.state
        d = float(np.linalg.norm(self.goal - s.pos))
        r = W_PROG * (self.d_prev - d)
        w = quat_to_rot(s.quat).T @ s.ang_vel
        r -= W_RATE * float(w @ w) + W_DACT * float(np.linalg.norm(a - self.last_action))
        clearance = float(self.bars.distance(s.pos))
        if self.w_near:
            r -= self.w_near * max(0.0, D_NEAR - clearance)
        self.d_prev, self.last_action = d, a
        crash = check_crash(self.k * self.dt, s.pos, s.rpy, self.arena)
        if not crash and clearance < DRONE_RADIUS:
            crash = "obstacle"
        cross = None if crash else self.gate.crossing(p0, s.pos)
        reached = cross is not None and cross[0]
        if cross is not None and not reached:
            crash = "goal_missed"
        if reached:
            r += GOAL_BONUS
        if crash:
            r -= CRASH_PENALTY
        terminated = bool(crash) or reached
        truncated = not terminated and self.k >= self.n_steps
        info = {"crash": crash, "reached": reached}
        return self._obs(self.be.observe()), float(r), terminated, truncated, info


# ------------------------------------------------------------------------------ validation
def validation_specs(controller: str, gains: dict | None, seeds=VAL_SEEDS,
                     **kw) -> list[EpisodeSpec]:
    """The P validation maps (every density), flown by a policy (no waypoints)."""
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
    from dronelab.planning.forest import make_forest_cached

    return make_forest_cached(course.seed, course.params["density"])
