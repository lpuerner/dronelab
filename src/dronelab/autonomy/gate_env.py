"""A2: gymnasium environment for gate racing without a given path (PPO).

The task is a `gates` course (the geometry of its 1 m/s version, seeds 11 000+, disjoint from R3):
start at rest at the course start, pass the gates in order as fast as possible; touching a gate
frame, the ground or leaving the arena is a crash. The time limit is the course duration at 1 m/s.
The action is the one of R3 (collective thrust + body rates through the tuned PID rate loop).

Observation (body frame): the 4 opening corners of the next two gates relative to the drone
(beyond the last gate: a virtual gate FINISH_DIST behind it), velocity, attitude (first two
columns of R), body rates, height, last action. The corners are what a gate detector delivers
later (vision subproject). Pre-check with the last gate repeated instead: the policy stopped
0.35 m in front of the last gate (both slots showed the same gate: "the gate after next is
right here").

Reward per step: W_PROG x progress towards the centre of the next gate (Zhao et al. 2025, Eq. 6-7)
- W_RATE |omega|^2 - W_DACT |delta a|, + GATE_BONUS per gate passed, - CRASH_PENALTY and episode
end on a crash; the episode also ends when the last gate is passed. Progress is the only positive
term, so crashing never pays more than flying on.
"""

from __future__ import annotations

from dataclasses import replace

import gymnasium as gym
import numpy as np

from dronelab.control.rl_env import TrackingEnv
from dronelab.core.backends.base import DroneState
from dronelab.core.config import DisturbanceConfig, InitNoiseConfig
from dronelab.core.eval.runner import check_crash, sample_initial_state
from dronelab.core.models.rigid_body import quat_to_rot
from dronelab.core.tasks.courses import make_course
from dronelab.core.tasks.gates import Gate, GateTracker

SEED0, N_SEEDS = 11_000, 1_000
SPEED = 1.0  # [m/s] the course geometry (and time limit) of the 1 m/s course, as in A1
N_NEXT = 2  # gates in the observation
OBS_DIM = N_NEXT * 12 + 3 + 6 + 3 + 1 + 4
W_PROG, GATE_BONUS, CRASH_PENALTY = 10.0, 5.0, 20.0
W_RATE, W_DACT = 0.002, 0.05
FINISH_DIST = 1.5  # [m] virtual gate behind the last one (observation only)
HIST_FEATURES = 7  # per past step: body velocity (3) + action (4)


class History:
    """Optional observation history (A2 ablation): appends the body velocity and action of the
    last ``n`` control steps, so the policy can see how the drone answered its commands (e.g. a
    constant wind or extra mass). Call once per control step with the base observation; the body
    velocity sits at ``vel_at`` in it, the action at the end."""

    def __init__(self, n: int = 0, vel_at: int = N_NEXT * 12):
        self.n, self.vel_at = n, vel_at
        self.buf = np.zeros((n, HIST_FEATURES), np.float32)

    def reset(self) -> None:
        self.buf[:] = 0.0

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if not self.n:
            return obs
        out = np.concatenate([obs, self.buf.ravel()])
        self.buf = np.roll(self.buf, 1, axis=0)
        self.buf[0] = np.concatenate([obs[self.vel_at:self.vel_at + 3], obs[-4:]])
        return out


def gate_corners(g: Gate) -> np.ndarray:
    """(4, 3) corners of the opening (world)."""
    up = np.array([0.0, 0.0, 1.0])
    return np.array([g.center + a * g.width / 2 * g.lateral + b * g.height / 2 * up
                     for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def gate_observation(s: DroneState, gates: list[Gate], nxt: int,
                     last_action: np.ndarray) -> np.ndarray:
    """Observation of the gate policy, shared by the environment and the benchmark wrapper.

    Args:
        s: current state.
        gates: all gates of the course, in passing order.
        nxt: index of the next gate to pass; behind the last gate a virtual finish gate
            ``FINISH_DIST`` beyond it is shown.
        last_action: the previous policy action (4,).

    Returns the corners of the next ``N_NEXT`` gates relative to the drone (body frame), then
    velocity (body frame), the first two columns of the attitude, body rates, height and the
    last action.
    """
    R = quat_to_rot(s.quat)
    last = gates[-1]
    finish = replace(last, center=last.center + FINISH_DIST * last.normal)
    seen = [gates[i] if i < len(gates) else finish for i in range(nxt, nxt + N_NEXT)]
    corners = [(R.T @ (gate_corners(g) - s.pos).T).T.ravel() for g in seen]
    return np.concatenate([*corners, R.T @ s.vel, R[:, :2].T.ravel(), R.T @ s.ang_vel,
                           [s.pos[2]], last_action]).astype(np.float32)


class GateEnv(TrackingEnv):
    def __init__(self, rank: int = 0, stream: int = 0, seed0: int = SEED0,
                 gate_noise: float = 0.0, history: int = 0, **kw):
        """``gate_noise`` (ablation): std [m] of a per-episode offset of every observed gate
        centre; collisions, passes and the reward use the true gates. ``history``: see
        :class:`History`."""
        super().__init__(rank=rank, stream=stream, seed0=seed0, **kw)
        self.gate_noise = gate_noise
        self.hist = History(history)
        dim = OBS_DIM + HIST_FEATURES * history
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (dim,), np.float32)

    def _sample_task(self, rng: np.random.Generator) -> None:
        seed = self.seed0 + int(rng.integers(N_SEEDS))
        self.family, self.course, self.t0 = "gates", make_course("gates", SPEED, seed), 0.0

    def _obs(self, s: DroneState) -> np.ndarray:
        return self.hist(gate_observation(s, self.seen, self.tracker.next, self.act_map.a_f))

    def _dist(self, pos: np.ndarray) -> float:
        g = self.course.gates[min(self.tracker.next, len(self.course.gates) - 1)]
        return float(np.linalg.norm(g.center - pos))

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
        self.tracker = GateTracker(list(self.course.gates))
        # own stream: the same courses and starts with and without gate noise
        b = np.random.default_rng([self.seed0, self.stream, self.rank, self.n_episodes, 1]).normal(
            0.0, self.gate_noise, (len(self.course.gates), 3))
        self.seen = [replace(g, center=g.center + d) for g, d in zip(self.course.gates, b,
                                                                     strict=True)]
        self.k = 0
        self.n_steps = int(self.course.duration / self.dt)
        self.last_action = np.zeros(self.act_map.n, np.float32)
        self.d_prev = self._dist(self.state.pos)
        return self._obs(self.be.observe()), {}

    def step(self, action):
        a = np.clip(np.asarray(action, np.float32), -1.0, 1.0)
        p0 = self.state.pos.copy()
        rpm = self.act_map(a, self.be.observe())
        self.state = self.be.step(rpm)
        self.k += 1
        s = self.state
        passed = self.tracker.update(p0, s.pos, (self.k - 1) * self.dt, self.dt)
        d = self._dist(s.pos)
        # after a pass the distance refers to the new next gate: no progress jump
        r = (W_PROG * (self.d_prev - d) if not passed else GATE_BONUS)
        w = quat_to_rot(s.quat).T @ s.ang_vel
        r -= W_RATE * float(w @ w) + W_DACT * float(np.linalg.norm(a - self.last_action))
        self.d_prev, self.last_action = d, a
        crash = check_crash(self.k * self.dt, s.pos, s.rpy, self.arena)
        if not crash and any(g.frame_hit(s.pos) for g in self.course.gates):
            crash = "gate_frame"
        if crash:
            r -= CRASH_PENALTY
        terminated = bool(crash) or self.tracker.done
        truncated = not terminated and self.k >= self.n_steps
        info = {"crash": crash, "gates": self.tracker.next}
        return self._obs(self.be.observe()), float(r), terminated, truncated, info
