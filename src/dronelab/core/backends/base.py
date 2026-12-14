"""Simulator-agnostic backend interface.

Every simulator (PyBullet now, maybe a vectorised NumPy sim later) implements
:class:`Backend`. Controllers, environments and benchmarks only talk to this API.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class DroneState:
    pos: np.ndarray  # (3,) world frame [m]
    quat: np.ndarray  # (4,) x, y, z, w
    rpy: np.ndarray  # (3,) roll, pitch, yaw [rad]
    vel: np.ndarray  # (3,) world frame [m/s]
    ang_vel: np.ndarray  # (3,) world frame [rad/s]


def _cf2x_rotors() -> np.ndarray:
    # Propeller positions (x, y) in the body frame, order 0..3 as in gym-pybullet-drones cf2x.urdf
    return np.array([[0.028, -0.028], [-0.028, -0.028], [-0.028, 0.028], [0.028, 0.028]])


@dataclass(frozen=True)
class ImuMeasurement:
    """Body-frame IMU reading (interface for the state-estimation subproject)."""

    t: float  # [s]
    specific_force: np.ndarray  # (3,) accelerometer, body frame [m/s^2]
    gyro: np.ndarray  # (3,) angular rate, body frame [rad/s]


@dataclass(frozen=True)
class DroneParams:
    """Nominal parameters (what a model-based controller may 'know')."""

    mass: float  # [kg]
    arm: float  # [m]
    kf: float  # thrust coefficient, F = kf * rpm^2
    km: float  # torque coefficient, M = km * rpm^2
    inertia: np.ndarray  # (3,) diagonal [kg m^2]
    max_rpm: float
    hover_rpm: float
    gravity: float = 9.8
    rotor_xy: np.ndarray = field(default_factory=_cf2x_rotors)  # (4, 2) [m]
    # sign of each rotor's reaction torque about body z (PyBullet: -T0 + T1 - T2 + T3)
    yaw_sign: np.ndarray = field(default_factory=lambda: np.array([-1.0, 1.0, -1.0, 1.0]))

    @property
    def max_thrust(self) -> float:
        return 4 * self.kf * self.max_rpm**2


class Backend(ABC):
    """One simulated quadrotor. Actions are motor speeds in RPM, shape (4,)."""

    @property
    @abstractmethod
    def ctrl_freq(self) -> int: ...

    @property
    def dt(self) -> float:
        return 1.0 / self.ctrl_freq

    @property
    @abstractmethod
    def params(self) -> DroneParams: ...

    @property
    @abstractmethod
    def time(self) -> float:
        """Simulated time since the last reset [s]."""

    @abstractmethod
    def reset(
        self,
        init_pos: np.ndarray,
        seed: int | None = None,
        init_rpy: np.ndarray | None = None,
        init_vel: np.ndarray | None = None,
        init_ang_vel: np.ndarray | None = None,
    ) -> DroneState:
        """Start a new episode and return the true initial state.

        Args:
            init_pos: start position (x, y, z) in the world frame [m].
            seed: seeds the random parts of the episode (gusts, sensor noise); ``None`` keeps the
                current random generator.
            init_rpy: start attitude as roll, pitch, yaw [rad]; default level, yaw 0.
            init_vel: start velocity in the world frame [m/s]; default 0.
            init_ang_vel: start body rates [rad/s]; default 0.
        """

    @property
    @abstractmethod
    def last_applied_rpm(self) -> np.ndarray:
        """Motor speeds actually applied in the last step (after motor lag)."""

    @abstractmethod
    def step(self, rpm: np.ndarray) -> DroneState:
        """Advance one control step and return the *true* state.

        Args:
            rpm: commanded motor speeds [RPM], shape (4,), motor order of the CF2X URDF; clipped
                to [0, max_rpm] and passed through the motor lag before they act.
        """

    @abstractmethod
    def observe(self) -> DroneState:
        """Current state as seen by the controller (sensor noise applied)."""

    # Optional sensors – implemented in later subprojects (estimation, vision).
    def read_imu(self) -> ImuMeasurement:
        """IMU reading at the current step."""
        raise NotImplementedError(f"{type(self).__name__} has no IMU model yet")

    def render_camera(self, width: int = 96, height: int = 96) -> np.ndarray:
        """Onboard camera image, (height, width, 3) uint8."""
        raise NotImplementedError(f"{type(self).__name__} has no camera yet")

    def close(self) -> None:  # noqa: B027 - optional hook
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
