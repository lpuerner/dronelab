"""Imitation start for the forest policy (DAgger, Ross et al. 2011).

Expert: the P planner (A* + line-of-sight shortcut + spline at budget ``ACC_FRAC``) tracked by
the tuned PID cascade. Its outer loops give the collective thrust and body-rate setpoints, which
are exactly the policy's action (:class:`~dronelab.control.rl_env.ActionMap` runs the same PID
rate loop), so the expert labels any state the student visits with an action in the student's
space.

:class:`Expert` plans once on the whole map. :class:`LocalExpert` knows only the bars the
student's sensor has seen so far (any ray hit them) and re-plans from the current state when it
sees a new one: its choices can be explained from what the student sees and remembers, whereas
the map expert's left / right decisions can depend on bars the student never saw (the student
then learns their average, straight on).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from dronelab.control.pid import CascadedPID
from dronelab.control.rl_env import MAX_RATE, load_pid_gains
from dronelab.core.models.rigid_body import quat_to_rot
from dronelab.planning.forest import Bars, Forest, _occupancy, make_forest_cached
from dronelab.planning.search import astar, shortcut
from dronelab.planning.trajectory import SMOOTH_CLEARANCE, flight_course

ACC_FRAC = 0.5  # budget of A* + spline + LQI in P (fraction of g)
LOOKAHEAD = 48  # [steps] how far ahead of the last reference index the nearest point is sought
V_LOCAL = 1.5  # [m/s] speed cap of the local expert: it must stop for a bar seen 3 m ahead
REPLAN_EVERY = 12  # [steps] at most one re-plan per 0.25 s
BLEND = 12  # [steps] after a re-plan the action fades from the old course to the new one
# no bar seen yet: one bar far outside the arena keeps the Bars arrays non-empty
_NOWHERE = Bars(np.array([[100.0, 100.0, 0.0]]), np.array([[100.0, 100.0, 1.0]]),
                np.array([0.01]))


@lru_cache(maxsize=1600)
def expert_course(seed: int, density: str, acc_frac: float = ACC_FRAC):
    """The planned flight course of map ``(seed, density)`` (A* + shortcut + spline), or None if
    the back end fails.

    Args:
        seed: map seed.
        density: map density.
        acc_frac: acceleration budget as a fraction of g.
    """
    f = make_forest_cached(seed, density)
    return flight_course(f, shortcut(f, astar(f)), "spline", acc_frac)


class Expert:
    """Action (thrust + body rates in [-1, 1]^4) of the PID cascade tracking ``course`` from the
    nearest point ahead on it (from index ``i0`` on), so a student that drifted off the path is
    led back to it."""

    def __init__(self, course, params, dt: float, i0: int = 0):
        self.pid = CascadedPID(params, dt, load_pid_gains())
        self.refs = [course.reference(t) for t in np.arange(0.0, course.profile.t_end, dt)]
        self.pos = np.array([r.pos for r in self.refs])
        self.mg = params.mass * params.gravity
        self.i = min(i0, len(self.refs) - 1)

    def __call__(self, s) -> np.ndarray:
        hi = min(self.i + LOOKAHEAD, len(self.pos))
        self.i += int(np.argmin(np.linalg.norm(self.pos[self.i:hi] - s.pos, axis=1)))
        ref = self.refs[min(self.i + 1, len(self.refs) - 1)]
        f = self.pid.position_control(s, ref)
        R = quat_to_rot(s.quat)
        w = self.pid.attitude_control(R, self.pid.desired_rotation(f, ref.yaw))
        a = np.concatenate([[max(float(f @ R[:, 2]), 0.0) / self.mg - 1.0], w / MAX_RATE])
        return np.clip(a, -1.0, 1.0).astype(np.float32)


class LocalExpert:
    """Expert on the bars seen so far by the rays ``dirs`` (yaw frame, ``max_range``); re-plans
    from the current position when a newly seen bar blocks the rest of its course (closer than
    the planners' clearance; at most every ``REPLAN_EVERY`` steps),
    entering the new course at the point whose planned speed matches the current one (the
    course starts from rest). The action fades linearly from the old course's to the new one's
    over ``BLEND`` steps (no jump in the labels). Keeps its last course if a re-plan fails."""

    def __init__(self, bars: Bars, goal: np.ndarray, seed: int, density: str, params,
                 dt: float, dirs: np.ndarray, max_range: float):
        self.bars, self.goal, self.seed, self.density = bars, goal, seed, density
        self.params, self.dt, self.dirs, self.range = params, dt, dirs, max_range
        self.seen = np.zeros(len(bars.r), bool)
        self.expert, self.since, self.dirty = None, REPLAN_EVERY, True
        self.old, self.fade = None, BLEND
        self.n_plans = self.n_failed = 0

    def _look(self, s) -> None:
        ab = self.bars.b - self.bars.a
        t = np.clip(((s.pos - self.bars.a) * ab).sum(1) / (ab * ab).sum(1), 0.0, 1.0)
        gap = np.linalg.norm(self.bars.a + t[:, None] * ab - s.pos, axis=1) - self.bars.r
        c, sn = np.cos(s.rpy[2]), np.sin(s.rpy[2])
        d = self.dirs @ np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]]).T
        for i in np.flatnonzero(~self.seen & (gap < self.range)):
            one = Bars(self.bars.a[i:i + 1], self.bars.b[i:i + 1], self.bars.r[i:i + 1])
            if one.ray_distances(s.pos, d, self.range).min() < self.range:
                self.seen[i], self.dirty = True, True

    def _plan(self, s) -> None:
        self.n_plans += 1
        known = (Bars(self.bars.a[self.seen], self.bars.b[self.seen], self.bars.r[self.seen])
                 if self.seen.any() else _NOWHERE)
        f = Forest(self.seed, self.density, known, np.asarray(s.pos, float).copy(), self.goal,
                   _occupancy(known))
        raw = astar(f)
        course = None if raw is None else flight_course(f, shortcut(f, raw), "spline", ACC_FRAC,
                                                      v_max=V_LOCAL)
        if course is None:
            self.n_failed += 1
            return
        e = Expert(course, self.params, self.dt)
        speed = np.array([np.linalg.norm(r.vel) for r in e.refs])
        e.i = int(np.argmax(speed >= min(np.linalg.norm(s.vel), speed.max()) - 1e-6))
        self.old, self.fade, self.expert = self.expert, 0, e

    def _blocked(self) -> bool:
        e = self.expert
        if e is None:
            return True
        known = Bars(self.bars.a[self.seen], self.bars.b[self.seen], self.bars.r[self.seen])
        return bool(known.distance(e.pos[e.i:]).min() < SMOOTH_CLEARANCE - 0.01)

    def __call__(self, s) -> np.ndarray | None:
        self._look(s)
        self.since += 1
        if self.dirty and self.seen.any() and self.expert is not None and not self._blocked():
            self.dirty = False  # the new bars do not touch the current course
        if self.dirty and (self.expert is None or self.since >= REPLAN_EVERY):
            self._plan(s)
            self.since, self.dirty = 0, False
        if self.expert is None:
            return None
        a = self.expert(s)
        if self.old is not None and self.fade < BLEND:
            self.fade += 1
            w = self.fade / BLEND
            a = (1.0 - w) * self.old(s) + w * a
        return a


def rollout(env, student, beta: float, rng: np.random.Generator,
            local: bool = False) -> dict | None:
    """One episode with a mix of expert and student actions, every step labelled by the expert.

    Args:
        env: a ForestEnv.
        student: ``student(obs) -> action``; None flies the expert only.
        beta: probability that the expert's action is executed in a step (else the student's,
            marked ``own``).
        rng: random generator for that choice.
        local: label with :class:`LocalExpert` (knows only the bars seen so far), else with
            the map expert.

    Returns a dict with observations, expert actions (labels), rewards, the ``own`` mask,
    whether the goal was reached, the crash reason and the density; None if the expert has no
    plan at the start.
    """
    obs, _ = env.reset()
    if local:
        expert = LocalExpert(env.bars, env.goal, env.map_seed, env.density, env.p, env.dt,
                             env.dirs, env.rays["range"])
        if expert(env.state) is None:  # first plan on what is seen from the start
            return None
    else:
        course = expert_course(env.map_seed, env.density)
        if course is None:
            return None
        expert = Expert(course, env.p, env.dt)
    obs_l, A, Rw, own = [], [], [], []
    done, info = False, {}
    while not done:
        a_exp = expert(env.state)
        mine = student is not None and rng.random() >= beta
        a = student(obs) if mine else a_exp
        own.append(mine)
        obs_l.append(obs)
        A.append(a_exp)
        obs, r, te, tr, info = env.step(a)
        Rw.append(r)
        done = te or tr
    out = {"obs": np.array(obs_l, np.float32), "act": np.array(A, np.float32),
           "rew": np.array(Rw, np.float32), "own": np.array(own),
           "reached": bool(info.get("reached")), "crash": info.get("crash") or "",
           "density": env.density}
    if local:
        out |= {"plans": expert.n_plans, "plans_failed": expert.n_failed}
    return out
