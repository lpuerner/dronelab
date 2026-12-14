"""One example of every course family (reference path, 3-D), for the READMEs.

    python projects/control/scripts/plot_courses.py                              # courses.png
    python projects/control/scripts/plot_courses.py --controllers lqi ppo --speed 1.5
                                                       # courses_flown.png: + flown paths
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from plot_course import gate_frame  # noqa: E402

from dronelab.control import make_controller  # noqa: E402
from dronelab.core.backends.pybullet_backend import PyBulletBackend  # noqa: E402
from dronelab.core.config import DisturbanceConfig, SimConfig  # noqa: E402
from dronelab.core.eval import compute_metrics, run_episode  # noqa: E402
from dronelab.core.eval.plots import save_captioned  # noqa: E402
from dronelab.core.tasks import make_course  # noqa: E402
from dronelab.core.world import DEFAULT_WORLD, resolve  # noqa: E402

FAMILIES = ["hover", "figure8", "helix", "waypoints", "gates"]
COLORS = {"lqi": "#eda100", "ppo": "#0e9aa7", "indi": "#8a4fd1", "pid": "#eb6834"}
LABELS = {"lqi": "LQI", "ppo": "PPO", "indi": "INDI", "pid": "PID"}
EXAGGERATE = 5
PARAMS = Path("projects/control/results/tuning_real")


def _fly(course, ctrls) -> dict:
    out = {}
    physics, dist = resolve(DEFAULT_WORLD)
    with PyBulletBackend(SimConfig(physics=physics), DisturbanceConfig(**dist)) as be:
        for c in ctrls:
            gains = yaml.safe_load((PARAMS / c / "best_params.yaml").read_text())
            tr = run_episode(be, make_controller(c, be.params, be.dt, gains), course,
                             seed=course.seed)
            # deviation from the reference drawn 5x larger, else the paths overlap
            # not for hover: its reference is only the target point, not a path
            k = 1 if course.setpoint is not None else EXAGGERATE
            shown = tr.ref_pos + k * (tr.pos - tr.ref_pos)
            out[c] = (shown, compute_metrics(tr)["rmse_pos"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--controllers", nargs="*", default=[])
    ap.add_argument("--speed", type=float, default=1.0)
    args = ap.parse_args()
    fig = plt.figure(figsize=(16, 3.9 if args.controllers else 3.6))
    for k, fam in enumerate(FAMILIES):
        c = make_course(fam, args.speed, 1000)
        p = np.array([c.reference(t).pos for t in np.arange(0, c.duration, 0.02)])
        if c.setpoint is not None:  # hover: the reference is a point, show the take-off
            p = np.array([c.start, c.setpoint])
        ax = fig.add_subplot(1, len(FAMILIES), k + 1, projection="3d")
        if args.controllers:
            ax.plot(*p.T, color="#8a8984", lw=1.2, ls="--", label="reference")
            for ctrl, (pos, rmse) in _fly(c, args.controllers).items():
                ax.plot(*pos.T, color=COLORS[ctrl], lw=1.3,
                        label=f"{LABELS[ctrl]}: {100 * rmse:.1f} cm")
            ax.legend(fontsize=7, loc="upper left", frameon=False)
        else:
            ax.plot(*p.T, color="#2a78d6", lw=1.6, ls="--" if c.setpoint is not None else "-")
            ax.scatter(*p[-1], color="#2a78d6", s=20)
        ax.scatter(*p[0], color="green", s=20)
        for g in c.gates:
            ax.plot(*gate_frame(g).T, color="#3a3a38", lw=1.5)
        span = max(np.ptp(p[:, 0]), np.ptp(p[:, 1]), 1.0) / 2 + 0.3
        mid = (p.max(0) + p.min(0)) / 2
        ax.set(xlim=(mid[0] - span, mid[0] + span), ylim=(mid[1] - span, mid[1] + span),
               zlim=(0, 2.2), xlabel="x [m]", ylabel="y [m]")
        ax.set_title(fam, fontsize=11)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    if args.controllers:
        names = " and ".join(LABELS[c] for c in args.controllers)
        save_captioned(fig, Path("projects/control/results/figures/courses_flown.png"),
                       f"The five course families flown by {names} ({args.speed:g} m/s)",
                       "One test course per family (seed 1000), nominal; dashed = reference, "
                       "green dot = start. The deviation from the reference is drawn "
                       f"{EXAGGERATE}x enlarged (hover: true scale, a take-off from 0.1 m to a "
                       "target point); legend: true position RMSE.")
    else:
        save_captioned(fig, Path("projects/control/results/figures/courses.png"),
                       "The five course families (one example each, seed 1000)",
                       "Reference path, green dot = start. Hover: take-off from 0.1 m to a "
                       "random height (dashed: the reference is only the target point). Gates "
                       "(only in the test) are drawn as their 0.5 x 0.5 m openings.")
    plt.close(fig)


if __name__ == "__main__":
    main()
