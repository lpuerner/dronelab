"""P: 3-D view of one test map with the planned waypoints and the smooth trajectories.

    python projects/planning/scripts/p_plot3d.py [--density dense] [--seed 41000]

Needs ``results/plans.json`` and the logged nominal flights (``p_flights.py --stage bench``).
Writes ``results/p/forest_3d_<density>_<seed>.png``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from dronelab.planning.forest import make_forest

RES = Path("projects/planning/results")
LOGS = Path("data/flights/p")
SHOW = {  # candidate -> colour; spline and min-snap back end of both front ends, LQI
    "astar_spline_lqi": "#1f77b4",
    "astar_minsnap_opt_lqi": "#17becf",
    "rrt_spline_lqi": "#d62728",
    "rrt_minsnap_opt_lqi": "#ff7f0e",
}
LABEL = {"astar": "A*", "rrt": "RRT*", "spline": "spline", "minsnap_opt": "min-snap (opt. times)"}


def cylinder(ax, a, b, r, n=12):
    d = b - a
    u = np.cross(d, [1.0, 0, 0] if abs(d[0]) < 0.9 * np.linalg.norm(d) else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(d, u) / np.linalg.norm(d)
    phi = np.linspace(0, 2 * np.pi, n)
    s = np.array([0.0, 1.0])
    ring = r * (np.cos(phi)[:, None] * u + np.sin(phi)[:, None] * v)  # (n, 3)
    pts = a + s[None, :, None] * d + ring[:, None, :]  # (n, 2, 3)
    ax.plot_surface(*pts.transpose(2, 0, 1), color="0.6", alpha=0.18, linewidth=0, shade=False,
                    zorder=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--density", default="dense")
    ap.add_argument("--seed", type=int, default=41001)
    args = ap.parse_args()
    f = make_forest(args.seed, args.density)
    plan = json.loads((RES / "plans.json").read_text())[f"test/{args.density}/{args.seed}"]

    fig = plt.figure(figsize=(16, 7.5))
    ax = fig.add_subplot(1, 2, 1, projection="3d", computed_zorder=False)
    top = fig.add_subplot(1, 2, 2)
    for a, b, r in zip(f.bars.a, f.bars.b, f.bars.r, strict=True):
        cylinder(ax, a, b, r)
        if a[2] == b[2]:  # horizontal bar: grey band, darker the higher it is
            top.plot([a[0], b[0]], [a[1], b[1]], color=str(0.85 - 0.2 * a[2]), lw=2 * r * 40,
                     solid_capstyle="butt", zorder=1)
        else:
            top.add_patch(plt.Circle(a[:2], r, color="0.35", zorder=2))
    for fe, mk in (("astar", "s"), ("rrt", "^")):
        run = next(x for x in plan["runs"] if x["frontend"] == fe and x["rrt_seed"] in (None, 0))
        wp = np.array(run["waypoints"])
        ax.plot(*wp.T, ls=":", color="k", lw=0.8, marker=mk, ms=4, zorder=5,
                label=f"{LABEL[fe]} waypoints (after shortcut)")
        top.plot(*wp[:, :2].T, ls=":", color="k", lw=0.8, marker=mk, ms=4, zorder=5)
    for cand, col in SHOW.items():
        log = LOGS / f"{cand}_{args.density}_{args.seed}.npz"
        if not log.exists():
            continue
        d = np.load(log)
        fe, be = cand.split("_", 1)[0], cand.split("_", 1)[1].rsplit("_", 1)[0]
        ax.plot(*d["ref_pos"].T, color=col, lw=2.2, zorder=6,
                label=f"{LABEL[fe]} + {LABEL[be]}: planned trajectory ({d['t'][-1]:.2f} s)")
        ax.plot(*d["pos"].T, color=col, lw=0.8, ls="--", zorder=6)
        top.plot(*d["ref_pos"][:, :2].T, color=col, lw=2.2, zorder=6)
        top.plot(*d["pos"][:, :2].T, color=col, lw=0.8, ls="--", zorder=6)
    ax.scatter(*f.start, color="green", s=60, label="start", zorder=7)
    ax.scatter(*f.goal, color="purple", s=60, label="goal (0.5 m window)", zorder=7)
    top.scatter(*f.start[:2], color="green", s=60, zorder=7)
    top.scatter(*f.goal[:2], color="purple", s=60, zorder=7)
    top.set(xlim=(-4, 4.5), ylim=(-4, 4), aspect="equal", xlabel="x [m]", ylabel="y [m]",
            title="top view (vertical bars dark, horizontal bars darker the higher they are)")
    ax.set(xlim=(-4, 4.5), ylim=(-4, 4), zlim=(0, 3), xlabel="x [m]", ylabel="y [m]",
           zlabel="z [m]")
    ax.set_box_aspect((8.5, 8, 3))
    ax.view_init(elev=28, azim=-60)
    fig.suptitle(f"Test map {args.density} / seed {args.seed}: planned trajectories (solid), "
                 "flown with LQI (dashed)", fontsize=11)
    ax.legend(loc="upper left", fontsize=8)
    out = RES / "p" / f"forest_3d_{args.density}_{args.seed}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
