"""A trained bar-forest PPO policy behind the common :class:`Controller` interface.

``gains`` as for :class:`~dronelab.control.rl_policy.PPOController` plus ``rays`` and
``history`` of the training run; the map comes from the course (``set_course``, a
:func:`~dronelab.planning.forest_env.goal_course` of the map), the reference is ignored.
"""

from __future__ import annotations

import numpy as np

from dronelab.control.rl_policy import PPOController
from dronelab.core.backends.base import DroneState
from dronelab.core.controller import Reference
from dronelab.planning.forest_env import (
    RAYS,
    CamStack,
    forest_observation,
    forest_of,
    make_history,
    sensor_dirs,
    yaw_follow,
)


class PPOForestController(PPOController):
    name = "ppo_forest"

    def __init__(self, params, ctrl_dt: float, gains: dict):
        g = gains or {}
        self.rays = {**RAYS, **(g.get("rays") or {})}
        self.dirs = sensor_dirs(self.rays)
        self.hist = make_history(self.rays, int(g.get("history", 0)))  # before super().reset
        self.stack = CamStack(self.rays)
        self.yaw_gain = float(g.get("yaw_follow", 0.0))
        super().__init__(params, ctrl_dt, gains)

    def reset(self) -> None:
        super().reset()
        self.hist.reset()
        self.stack.reset()
        self.forest = None

    def set_course(self, course) -> None:
        super().set_course(course)
        self.forest = forest_of(course)

    def act(self, state: DroneState, ref: Reference) -> np.ndarray:
        if self.forest is None:
            raise ValueError("ppo_forest needs the map (set_course with a forest course)")
        f = self.forest
        base = forest_observation(state, f.bars, f.goal, self.dirs, self.rays["range"],
                                  self.act_map.a_f, self.rays.get("room", False),
                                  self.rays.get("window", False))
        obs = self.stack(self.hist(base))
        obs = np.clip((obs - self.mean) / self.std, -self.clip, self.clip)
        a, _ = self.model.predict(obs.astype(np.float32), deterministic=True)
        self.last_action = np.clip(a, -1.0, 1.0).astype(np.float32)
        if self.yaw_gain:
            self.last_action = yaw_follow(self.last_action, state, f.goal, self.yaw_gain)
        self.k += 1
        return self.act_map(self.last_action, state, ref)
