"""Gate-race episodes and scores shared by A1, A2 and A4.

A flight succeeds if it passes all gates in order without a crash. Selection rule (A1 budget,
A2 checkpoint): the fastest median lap time with >= ``MIN_SUCCESS`` success, otherwise the
highest success. ``J_A`` is a single number for plots: the mean lap time with a failed flight
counted as the time limit (course duration at 1 m/s).
"""

from __future__ import annotations

import statistics
from dataclasses import replace

import numpy as np

from dronelab.core.eval.parallel import EpisodeSpec
from dronelab.core.tasks.courses import Course, CourseLimits, _Path, _SpeedProfile, make_course

VAL_SEEDS = range(100, 140)
SPEED = 1.0  # course geometry of the 1 m/s course
MIN_SUCCESS = 0.95


def success(r: dict) -> bool:
    """True if the flight row ``r`` passed every gate in order without a crash."""
    return float(r["crashed"]) == 0 and float(r["gates_in_order"]) == float(r["gates_total"])


def validation_specs(controller: str, gains: dict | None, **kw) -> list[EpisodeSpec]:
    """The 40 validation gate courses (seeds 100-139) for ``controller`` with ``gains``; extra
    keyword arguments go to every ``EpisodeSpec``.
    """
    return [EpisodeSpec(controller, "gates", SPEED, s, gains=gains, gate_frames=True, **kw)
            for s in VAL_SEEDS]


def race_score(rows: list[dict]) -> dict:
    """Success rate, median lap time, crash rate and J of the flight rows of one candidate.

    J is the mean lap time with a failed flight counted as the duration of the 1 m/s reference
    course of the same seed.
    """
    ok = [r for r in rows if success(r)]
    laps = [float(r["lap_time"]) if success(r)
            else make_course("gates", SPEED, int(r["seed"])).duration for r in rows]
    return {"success": len(ok) / len(rows),
            "lap_median": statistics.median(float(r["lap_time"]) for r in ok) if ok
            else float("nan"),
            "crash_rate": sum(float(r["crashed"]) for r in rows) / len(rows),
            "J": sum(laps) / len(laps)}


def better(a: dict, b: dict | None) -> bool:
    """Selection rule: is score ``a`` better than ``b`` (both from :func:`race_score`)?"""
    if b is None:
        return True
    qa, qb = a["success"] >= MIN_SUCCESS, b["success"] >= MIN_SUCCESS
    if qa != qb:
        return qa
    if qa:
        return a["lap_median"] < b["lap_median"]
    return (a["success"], -a["J"]) > (b["success"], -b["J"])


def seen_course(course: Course, std: float, seed: int) -> Course:
    """The course as a map with erroneous gate positions (per gate N(0, std^2) per axis, drawn
    from (seed, 4711), so every controller gets the same map): gates moved, the spline re-drawn
    through the moved centres with the 1 m/s profile. Fly it with ``true_gates`` = the real ones.
    """
    d = np.random.default_rng([seed, 4711]).normal(0.0, std, (len(course.gates), 3))
    gates = [replace(g, center=g.center + e) for g, e in zip(course.gates, d, strict=True)]
    path = _Path(np.vstack([course.path.pos[0], [g.center for g in gates], course.path.pos[-1]]))
    return replace(course, gates=gates, path=path,
                   profile=_SpeedProfile(path.length, course.speed, CourseLimits().ramp_acc))
