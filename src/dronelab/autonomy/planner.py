"""A1 planner baseline: a spline through the gates, flown as fast as an acceleration budget allows.

* **A1** keeps the course's spline through the gate centres and replaces its speed profile by a
  curvature-limited one: v <= sqrt(a / kappa), forward / backward pass with the tangential
  remainder of the budget (friction circle). ``acc_frac`` scales the budget a = acc_frac * g
  (a = g is 45 deg tilt in level flight), it is the only parameter and is swept on validation seeds.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from dronelab.core.tasks.courses import (
    Course,
    CourseLimits,
    G,
    _difficulty,
    _Path,
    _VariableSpeedProfile,
)


def curvature_profile(path: _Path, a: float, v_max: float) -> _VariableSpeedProfile:
    """Speed profile along ``path``: as fast as the lateral acceleration in curves and the
    acceleration / braking limit allow.

    Args:
        path: the spline through the gates.
        a: acceleration budget [m/s^2], shared by curve and speed changes.
        v_max: upper speed limit [m/s].
    """
    kappa = np.linalg.norm(path.curv, axis=1)
    return _VariableSpeedProfile(path.length, np.array([path.length]), np.array([v_max]), a,
                                 curv=lambda s: np.interp(s, path.s, kappa))


def plan_course(course: Course, acc_frac: float, v_max: float = 5.0) -> Course:
    """Re-plan a gate course (see module doc). The returned course is always flown: the
    acceleration budget, not the course generator's check, is the limit here.

    Args:
        course: generated gate course; its path through the gates is kept.
        acc_frac: acceleration budget as a fraction of g (the tuned speed setting).
        v_max: upper speed limit [m/s].
    """
    if not course.gates:
        raise ValueError("plan_course needs a course with gates")
    a = acc_frac * G
    out = replace(course, profile=curvature_profile(course.path, a, v_max), speed=v_max,
                  speed_profile="curvature", feasible=True,
                  params={**course.params, "acc_frac": acc_frac})
    out.difficulty = _difficulty(out, CourseLimits())
    return out
