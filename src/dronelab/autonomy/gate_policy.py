"""A2: a trained gate-racing PPO policy behind the common :class:`Controller` interface.

``gains`` as for :class:`~dronelab.control.rl_policy.PPOController`; the gates come from the
course (``set_course``), the reference is ignored. The next gate advances with the flown path
exactly as in :class:`~dronelab.autonomy.gate_env.GateEnv`.
"""

from __future__ import annotations

import numpy as np

from dronelab.autonomy.gate_env import History, gate_observation
from dronelab.control.rl_policy import PPOController
from dronelab.core.backends.base import DroneState
from dronelab.core.controller import Reference
from dronelab.core.tasks.gates import GateTracker


class PPOGateController(PPOController):
    name = "ppo_gates"

    def __init__(self, params, ctrl_dt: float, gains: dict):
        self.hist = History(int((gains or {}).get("history", 0)))  # before super() calls reset
        super().__init__(params, ctrl_dt, gains)

    def reset(self) -> None:
        super().reset()
        self.hist.reset()
        self.tracker, self.p_prev = None, None

    def set_course(self, course) -> None:
        """Keep the gates of ``course`` and start counting passed gates from the first."""
        super().set_course(course)
        self.tracker = GateTracker(list(course.gates))

    def act(self, state: DroneState, ref: Reference) -> np.ndarray:
        if self.tracker is None:
            raise ValueError("ppo_gates needs the course (set_course) for its gates")
        if self.p_prev is not None:
            self.tracker.update(self.p_prev, state.pos, (self.k - 1) * self.dt, self.dt)
        self.p_prev = np.array(state.pos, float)
        obs = self.hist(gate_observation(state, self.course.gates, self.tracker.next,
                                         self.act_map.a_f))
        obs = np.clip((obs - self.mean) / self.std, -self.clip, self.clip)
        a, _ = self.model.predict(obs.astype(np.float32), deterministic=True)
        self.last_action = np.clip(a, -1.0, 1.0).astype(np.float32)
        self.k += 1
        return self.act_map(self.last_action, state, ref)
