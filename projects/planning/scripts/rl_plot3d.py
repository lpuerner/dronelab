"""P RL: 3-D views of the selected forest policy on the test maps.

    python projects/planning/scripts/rl_plot3d.py [--params .../best_params.yaml] [--seed 41001]

Flies the policy once on the 60 test maps with flight logs (``data/flights/p_rl/``, cached) and
writes ``results/rl/rl_forest_3d.png``: one test map per density in 3-D and from above, the
policy against the RRT* + min-snap + LQI flight of ``p_flights.py``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from multiprocessing import get_context
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams.update({"font.size": 14})
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from p_plot3d import cylinder  # noqa: E402

from dronelab.core.eval.parallel import run_spec  # noqa: E402
from dronelab.planning.forest import DENSITIES, make_forest  # noqa: E402
from dronelab.planning.forest_env import validation_specs  # noqa: E402

RES = Path("projects/planning/results")
LOGS = Path("data/flights/p_rl")
PLANNER = Path("data/flights/p") / "rrt_minsnap_opt_lqi_{}_{}.npz"
TEST = range(41000, 41020)


def fly(params: Path) -> dict:
    """Outcome per (density, seed) of the policy on the test maps; flights logged once."""
    table = LOGS / "rows.json"
    if table.exists():
        return json.loads(table.read_text())
    g = yaml.safe_load(params.read_text())
    LOGS.mkdir(parents=True, exist_ok=True)
    specs = [dataclasses.replace(s, log_path=str(LOGS / f"{s.tags['density']}_{s.seed}.npz"))
             for s in validation_specs("ppo_forest", g, seeds=TEST)]
    with get_context("spawn").Pool(2) as pool:
        rows = pool.map(run_spec, specs, chunksize=2)
    out = {f"{r['density']}:{r['seed']}": {"ok": r.get("goal_reached") in (1.0, True),
                                           "crash": r.get("crash_reason"),
                                           "t": float(r.get("goal_time") or 0.0)} for r in rows}
    table.write_text(json.dumps(out, indent=1))
    return out


def forest(ax, f) -> None:
    for a, b, r in zip(f.bars.a, f.bars.b, f.bars.r, strict=True):
        cylinder(ax, a, b, r)
    ax.scatter(*f.start, color="green", s=40, zorder=7)
    ax.scatter(*f.goal, color="purple", s=40, zorder=7)
    ax.set(xlim=(-4, 4.5), ylim=(-4, 4), zlim=(0, 3), xlabel="x [m]", ylabel="y [m]",
           zlabel="z [m]")
    ax.set_box_aspect((8.5, 8, 3))
    ax.view_init(elev=28, azim=-60)


def top_view(ax, f) -> None:
    """Vertical bars dark discs, horizontal bars bands, darker the higher they are."""
    for a, b, r in zip(f.bars.a, f.bars.b, f.bars.r, strict=True):
        if a[2] == b[2]:
            ax.plot([a[0], b[0]], [a[1], b[1]], color=str(0.85 - 0.2 * a[2]), lw=2 * r * 25,
                    solid_capstyle="butt", zorder=1)
        else:
            ax.add_patch(plt.Circle(a[:2], r, color="0.35", zorder=2))
    ax.scatter(*f.start[:2], color="green", s=40, zorder=7)
    ax.scatter(*f.goal[:2], color="purple", s=40, zorder=7)
    ax.set(xlim=(-4, 4.5), ylim=(-4, 4), aspect="equal", xlabel="x [m]", ylabel="y [m]")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", type=Path,
                    default=RES / "params" / "ppo_forest_rl_il5" / "best_params.yaml")
    ap.add_argument("--seed", type=int, default=41001)
    args = ap.parse_args()
    rows = fly(args.params)
    name = yaml.safe_load(args.params.read_text())
    label = f"{name['run'][:-3]} @ {name['steps'] / 1e6:g} M"

    fig = plt.figure(figsize=(18, 12))
    for k, d in enumerate(DENSITIES):
        f = make_forest(args.seed, d)
        ax = fig.add_subplot(2, 3, k + 1, projection="3d", computed_zorder=False)
        top = fig.add_subplot(2, 3, k + 4)
        forest(ax, f)
        top_view(top, f)
        r = rows[f"{d}:{args.seed}"]
        z = np.load(LOGS / f"{d}_{args.seed}.npz")
        lab = f"PPO ({label}): " + (f"{z['t'][-1]:.2f} s" if r["ok"] else f"{r['crash']} hit")
        for a in (ax, top):
            p = z["pos"] if a is ax else z["pos"][:, :2]
            a.plot(*p.T, color="#d62728", lw=2.2, zorder=6, label=lab)
            if not r["ok"]:
                a.scatter(*p[-1], color="red", marker="x", s=80, zorder=9)
        pl = Path(str(PLANNER).format(d, args.seed))
        if pl.exists():
            q = np.load(pl)
            for a in (ax, top):
                p = q["pos"] if a is ax else q["pos"][:, :2]
                a.plot(*p.T, color="#1f77b4", lw=1.2, ls="--", zorder=6,
                       label=f"RRT* + min-snap + LQI (map known): {q['t'][-1]:.2f} s")
        ax.set_title(f"{d} (test seed {args.seed})", fontsize=16)
        ax.legend(loc="upper left", fontsize=12)
    fig.suptitle("Bar forest, test maps: the PPO policy (depth camera + rays, no map) and the "
                 "planner with the full map\nbottom: top view (vertical bars dark, horizontal "
                 "bars darker the higher they are)", fontsize=16)
    fig.tight_layout()
    out = RES / "rl" / "rl_forest_3d.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
