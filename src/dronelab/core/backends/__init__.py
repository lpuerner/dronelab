from dronelab.core.backends.base import Backend, DroneParams, DroneState, ImuMeasurement

__all__ = ["Backend", "DroneParams", "DroneState", "ImuMeasurement", "make_backend"]


def make_backend(name: str = "pybullet", **kwargs) -> Backend:
    """Create a simulator backend, so that controllers and benchmarks never import one directly.

    Args:
        name: backend name; only ``"pybullet"`` exists.
        **kwargs: passed on to the backend, for PyBullet ``sim`` (``SimConfig``) and
            ``dist`` (``DisturbanceConfig``).
    """
    if name == "pybullet":
        from dronelab.core.backends.pybullet_backend import PyBulletBackend

        return PyBulletBackend(**kwargs)
    raise ValueError(f"unknown backend {name!r}")
