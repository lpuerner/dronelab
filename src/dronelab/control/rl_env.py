"""R3: gymnasium environment for a PPO path-tracking policy (thrust + body rates).

The policy outputs a in [-1, 1]^4: collective thrust T = m g (1 + a_0) and desired body rates
a_1..3 * MAX_RATE; the rate loop of the tuned cascaded PID (:meth:`CascadedPID.rate_control`)
turns them into motor speeds, as in Kaufmann et al. 2023 and the MPPI of R4.

Observation (all world vectors rotated into the yaw frame): position / velocity error,
reference acceleration, reference positions 0.2 / 0.4 / 0.6 s ahead relative to the drone,
attitude as 6D rotation (first two columns of R in the yaw frame), body rates, height, last
action. :func:`observation` is shared with the benchmark wrapper :mod:`dronelab.control.rl_policy`.

Episodes: a random tuning-family course (seeds 10 000-10 999), speed U(0.25, 1.5) m/s, a random
start time on the course and a random start offset, ``EPISODE_S`` long, `real` world, nominal.
``randomize=True`` (domain randomisation variant) also draws mass, constant wind and motor lag.

``objective="j"`` (R3 variant): a per-step form of the tuning objective J, and episodes like the
validation ones (whole course from its start, hover take-off from 0.1 m), see ``_reward_j``.

``residual`` > 0 (residual RL): the tuned INDI flies and the policy only adds a[0:3] * residual
[m/s^2] (yaw frame) to its desired acceleration; zero action = plain INDI.

Subclasses (the gate environment of the autonomy subproject) override ``_sample_task``,
``_obs`` and ``_reward``.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import yaml

from dronelab.control.pid import CascadedPID
from dronelab.core.backends.base import DroneState
from dronelab.core.config import ArenaConfig, DisturbanceConfig, InitNoiseConfig, SimConfig
from dronelab.core.controller import Reference
from dronelab.core.eval.runner import check_crash, sample_initial_state
from dronelab.core.models.rigid_body import quat_to_rot
from dronelab.core.tasks.courses import TUNE_FAMILIES, make_course
from dronelab.core.world import resolve

PID_GAINS = "projects/control/results/tuning_real/pid/best_params.yaml"
INDI_GAINS = "projects/control/results/tuning_real/indi/best_params.yaml"
MAX_RATE = np.array([6.0, 6.0, 3.0])  # [rad/s] body-rate command range (roll, pitch, yaw)
PREVIEW = (0.2, 0.4, 0.6)  # [s]
OBS_DIM = 32  # with 4 actions (residual: 3)
EPISODE_S = 10.0
SEED0, N_SEEDS = 10_000, 1_000
SPEED_RANGE = (0.25, 1.5)
CRASH_PENALTY = 50.0
MAX_ERR = 1.0  # [m] tracking lost -> end of episode (counted as a crash)
W_ERR, W_DACT, W_RATE = 1 / 0.3, 0.1, 0.005  # reward weights (see TrackingEnv._reward)
# objective "j": reward C_MAX - min(cost, C_MAX) >= 0, so surviving always pays and a crash
# (CRASH_PENALTY, episode ends) never does. Earlier pre-checks: reward -cost with a crash penalty
# of C_MAX x 50 steps -> the policy learned to crash early (discounted horizon ~100 steps);
# white action noise of std 0.035 alone gives a delta rpm of ~14 x the reference, hence the
# action filter (ActionMap). Error and smoothness are capped separately (C_ERR, C_SMOOTH): with
# one common cap of 5, the exploration noise (~14 x reference delta rpm, cost ~4.3) saturated it
# and the error had no gradient (pre-check v3: smooth, no crashes, 49 cm RMSE). Error cost
# linear in q like J is in RMSE: log(1 + q^2) was too flat at large errors (pre-check v4:
# 23 cm RMSE, smoother than the reference).
C_ERR, C_SMOOTH = 8.0, 6.0
C_MAX = C_ERR + C_SMOOTH
MAX_ERR_J = 1.5  # [m] hover take-off starts 1.2 m below the reference


def load_pid_gains(path: str = PID_GAINS) -> dict:
    """Read a gains YAML (default: the tuned PID, whose rate loop runs below the PPO policy)."""
    with open(path) as f:
        return yaml.safe_load(f)


def _yaw_frame(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def observation(s: DroneState, ref: Reference, preview: list[np.ndarray],
                last_action: np.ndarray) -> np.ndarray:
    """Observation vector (32 values) of the tracking policy, in the yaw frame of the drone.

    Args:
        s: current state.
        ref: reference now (position, velocity, acceleration).
        preview: reference positions 0.2, 0.4 and 0.6 s ahead (world frame).
        last_action: the previous policy action (4,).

    Returns position and velocity error, reference acceleration, the three preview points
    relative to the drone, the first two columns of the attitude, body rates, height and the
    last action.
    """
    R = quat_to_rot(s.quat)
    Ry = _yaw_frame(float(s.rpy[2])).T  # world -> yaw frame
    rel = [Ry @ (p - s.pos) for p in preview]
    return np.concatenate([
        Ry @ (ref.pos - s.pos), Ry @ (ref.vel - s.vel), Ry @ ref.acc, *rel,
        (Ry @ R)[:, :2].T.ravel(), R.T @ s.ang_vel, [s.pos[2]], last_action,
    ]).astype(np.float32)


class ActionMap:
    """Policy action -> motor speeds through the tuned PID rate loop. ``tau`` > 0: first-order
    low-pass on the action (time constant [s]); ``a_f`` is its state and part of the observation.
    ``residual`` > 0: 3 actions, an acceleration offset of up to ``residual`` [m/s^2] (yaw frame)
    for the tuned INDI, which turns it into motor speeds.
    """

    def __init__(self, params, dt: float, tau: float = 0.0, residual: float = 0.0):
        self.p, self.residual = params, residual
        if residual > 0:
            from dronelab.control.indi import INDIController

            self.indi = INDIController(params, dt, load_pid_gains(INDI_GAINS))
        else:
            self.pid = CascadedPID(params, dt, load_pid_gains())
        self.n = 3 if residual > 0 else 4
        self.alpha = float(np.exp(-dt / tau)) if tau > 0 else 0.0
        self.reset()

    def reset(self) -> None:
        (self.indi if self.residual > 0 else self.pid).reset()
        self.a_f = np.zeros(self.n, np.float32)

    def __call__(self, a: np.ndarray, s: DroneState, ref: Reference | None = None) -> np.ndarray:
        self.a_f = (self.alpha * self.a_f + (1 - self.alpha) * np.clip(a, -1.0, 1.0)).astype(
            np.float32)
        a = self.a_f
        if self.residual > 0:
            self.indi.acc_offset = _yaw_frame(float(s.rpy[2])) @ (self.residual * a)
            return self.indi.act(s, ref)
        thrust = self.p.mass * self.p.gravity * (1.0 + a[0])
        return self.pid.rate_control(thrust, a[1:] * MAX_RATE, s)


class TrackingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, rank: int = 0, world: str = "real", randomize: bool = False,
                 seed0: int = SEED0, stream: int = 0, w_dact: float = W_DACT,
                 objective: str = "r3", action_tau: float = 0.0, residual: float = 0.0):
        """``rank``: worker index; ``stream``: training seed (own episode sequence per seed);
        ``w_dact``: weight of the action-change penalty (R3 ablation); ``objective``: ``"r3"``
        (default reward, random 10 s pieces) or ``"j"`` (J-like reward, whole courses);
        ``action_tau``: time constant of the action low-pass [s] (0 = off); ``residual``:
        residual RL on INDI, maximum acceleration offset [m/s^2] (0 = off)."""
        from dronelab.control.tuning.protocol import REF_RMSE, REF_SMOOTH, W_SMOOTH
        from dronelab.core.backends.pybullet_backend import PyBulletBackend

        self.physics, self.world_dist = resolve(world)
        self.be = PyBulletBackend(sim=SimConfig(physics=self.physics))
        self.p, self.dt = self.be.params, self.be.dt
        self.act_map = ActionMap(self.p, self.dt, action_tau, residual)
        self.rank, self.randomize, self.seed0, self.stream = rank, randomize, seed0, stream
        self.w_dact = w_dact
        assert objective in ("r3", "j"), objective
        self.j = objective == "j"
        self.ref_rmse, self.ref_smooth, self.w_smooth = REF_RMSE[world], REF_SMOOTH[world], W_SMOOTH
        self.arena = ArenaConfig()
        self.n_episodes = 0
        n = self.act_map.n
        self.action_space = gym.spaces.Box(-1.0, 1.0, (n,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM - 4 + n,), np.float32)

    # ------------------------------------------------------------- hooks
    def _sample_task(self, rng: np.random.Generator) -> None:
        """Set ``self.course`` and the start time ``self.t0`` on it."""
        family = TUNE_FAMILIES[int(rng.integers(len(TUNE_FAMILIES)))]
        speed = float(rng.uniform(*SPEED_RANGE)) if family != "hover" else 0.0
        seed = self.seed0 + int(rng.integers(N_SEEDS))
        self.family, self.course = family, make_course(family, speed, seed)
        self.t0 = 0.0 if self.j else float(
            rng.uniform(0.0, max(self.course.duration - EPISODE_S, 0.0)))

    def _obs(self, s: DroneState) -> np.ndarray:
        t = self.t0 + self.k * self.dt
        prev = [self.course.reference(t + tau).pos for tau in PREVIEW]
        return observation(s, self.course.reference(t), prev, self.act_map.a_f)

    def _reward(self, s: DroneState, a: np.ndarray) -> tuple[float, bool]:
        """Analog of the tuning objective J: tracking error, command change, body rates."""
        ref = self.course.reference(self.t0 + self.k * self.dt)
        err = float(np.linalg.norm(ref.pos - s.pos))
        w = quat_to_rot(s.quat).T @ s.ang_vel
        r = (1.0 - min(W_ERR * err, 1.0) - self.w_dact * float(np.linalg.norm(a - self.last_action))
             - W_RATE * float(w @ w))
        return r, err > MAX_ERR

    def _reward_j(self, s: DroneState, rpm: np.ndarray) -> tuple[float, bool]:
        """Per-step J: q = error / RMSE_ref of the family, s = mean |delta rpm| / max_rpm (as in
        ``compute_metrics``). Cost q + W_SMOOTH * s / smooth_ref (per-step form of J), each
        capped; reward = C_MAX - cost. No body-rate term (not in J)."""
        ref = self.course.reference(self.t0 + self.k * self.dt)
        err = float(np.linalg.norm(ref.pos - s.pos))
        q = err / self.ref_rmse[self.family]
        d = 0.0 if self.last_rpm is None else float(
            np.mean(np.abs(rpm - self.last_rpm))) / self.p.max_rpm
        cost = (min(q, C_ERR)
                + min(self.w_smooth * d / self.ref_smooth[self.family], C_SMOOTH))
        return C_MAX - cost, err > MAX_ERR_J

    def _disturbances(self, rng: np.random.Generator) -> dict:
        dist = dict(self.world_dist)
        if self.randomize:
            phi = rng.uniform(0, 2 * np.pi)
            wind = rng.uniform(0.0, 0.09)  # [N], up to the strongest benchmark wind
            dist.update(mass_scale=float(rng.uniform(0.8, 1.3)),
                        wind_force=(wind * np.cos(phi), wind * np.sin(phi), 0.0),
                        motor_tau=float(rng.uniform(0.02, 0.06)))
        return dist

    # ------------------------------------------------------------- gym API
    def reset(self, seed: int | None = None, options=None):
        super().reset(seed=seed)
        rng = np.random.default_rng([self.seed0, self.stream, self.rank, self.n_episodes])
        self.n_episodes += 1
        self._sample_task(rng)
        self.be.set_disturbances(DisturbanceConfig(**self._disturbances(rng)))
        ref = self.course.reference(self.t0)
        ep_seed = int(rng.integers(2**31))
        start = self.course.start if self.j else ref.pos  # j: hover starts near the ground
        p0, rpy0, v0 = sample_initial_state(start, ep_seed, InitNoiseConfig(enabled=True))
        self.state = self.be.reset(p0, seed=ep_seed, init_rpy=rpy0, init_vel=ref.vel + v0)
        self.act_map.reset()
        self.k = 0
        horizon = self.course.duration if self.j else EPISODE_S
        self.n_steps = int(min(horizon, self.course.duration - self.t0) / self.dt)
        self.last_action = np.zeros(self.act_map.n, np.float32)
        self.last_rpm = None
        return self._obs(self.be.observe()), {}

    def step(self, action):
        a = np.clip(np.asarray(action, np.float32), -1.0, 1.0)
        ref = self.course.reference(self.t0 + self.k * self.dt)
        rpm = self.act_map(a, self.be.observe(), ref)
        self.state = self.be.step(rpm)
        self.k += 1
        r, lost = self._reward_j(self.state, rpm) if self.j else self._reward(self.state, a)
        self.last_action, self.last_rpm = a, rpm
        crash = check_crash(self.k * self.dt, self.state.pos, self.state.rpy, self.arena)
        terminated = bool(crash) or lost
        if terminated:
            r -= CRASH_PENALTY
        truncated = not terminated and self.k >= self.n_steps
        return self._obs(self.be.observe()), float(r), terminated, truncated, {"crash": crash}

    def close(self):
        self.be.close()
