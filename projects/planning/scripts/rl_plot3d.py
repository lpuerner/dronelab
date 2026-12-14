"""P RL: 3-D views of the selected forest policy on the test maps.

    python projects/planning/scripts/rl_plot3d.py [--params .../best_params.yaml] [--seed 41001]
                                                  [--crash dense:41004]

Flies the policy once on the 60 test maps with flight logs (``data/flights/p_rl/``, cached) and
writes ``results/rl/rl_forest_3d.png`` (one test map per density, policy vs the RRT* + min-snap
+ LQI flight of ``p_flights.py``) and ``results/rl/rl_crash_3d.png`` (one failed flight, the hit
bar in red).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from multiprocessing import get_context
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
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


def forest(ax, f, hit: int | None = None) -> None:
    for i, (a, b, r) in enumerate(zip(f.bars.a, f.bars.b, f.bars.r, strict=True)):
        cylinder(ax, a, b, r)
        if i == hit:
            ax.plot(*np.stack([a, b]).T, color="red", lw=4, zorder=8)
    ax.scatter(*f.start, color="green", s=40, zorder=7)
    ax.scatter(*f.goal, color="purple", s=40, zorder=7)
    ax.set(xlim=(-4, 4.5), ylim=(-4, 4), zlim=(0, 3), xlabel="x [m]", ylabel="y [m]",
           zlabel="z [m]")
    ax.set_box_aspect((8.5, 8, 3))
    ax.view_init(elev=28, azim=-60)


def hit_bar(f, p: np.ndarray) -> int:
    ab = f.bars.b - f.bars.a
    t = np.clip(((p - f.bars.a) * ab).sum(1) / (ab * ab).sum(1), 0, 1)
    return int(np.argmin(np.linalg.norm(f.bars.a + t[:, None] * ab - p, axis=1) - f.bars.r))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", type=Path,
                    default=RES / "params" / "ppo_forest_rl_il5" / "best_params.yaml")
    ap.add_argument("--seed", type=int, default=41001)
    ap.add_argument("--crash", default=None, help="density:seed of the failure to show")
    args = ap.parse_args()
    rows = fly(args.params)
    name = yaml.safe_load(args.params.read_text())
    label = f"{name['run'][:-3]} @ {name['steps'] / 1e6:g} M"

    fig = plt.figure(figsize=(18, 6))
    for k, d in enumerate(DENSITIES):
        ax = fig.add_subplot(1, 3, k + 1, projection="3d", computed_zorder=False)
        forest(ax, make_forest(args.seed, d))
        r = rows[f"{d}:{args.seed}"]
        z = np.load(LOGS / f"{d}_{args.seed}.npz")
        ax.plot(*z["pos"].T, color="#d62728", lw=2.2, zorder=6,
                label=f"PPO ({label}): " + (f"{z['t'][-1]:.2f} s" if r["ok"] else r["crash"]))
        pl = Path(str(PLANNER).format(d, args.seed))
        if pl.exists():
            q = np.load(pl)
            ax.plot(*q["pos"].T, color="#1f77b4", lw=1.2, ls="--", zorder=6,
                    label=f"RRT* + min-snap + LQI (map known): {q['t'][-1]:.2f} s")
        ax.set_title(f"{d} (test seed {args.seed})", fontsize=10)
        ax.legend(loc="upper left", fontsize=7.5)
    fig.suptitle("Bar forest, test maps: the PPO policy (depth camera + rays, no map) and the "
                 "planner with the full map", fontsize=11)
    out = RES / "rl" / "rl_forest_3d.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)

    fails = [k for k, r in rows.items() if not r["ok"] and r["crash"] == "obstacle"]
    print("failures:", fails)
    key = args.crash or next((k for k in fails if k.startswith("dense")), fails[0])
    d, seed = key.split(":")
    f = make_forest(int(seed), d)
    z = np.load(LOGS / f"{d}_{seed}.npz")
    p = z["pos"]
    hit = hit_bar(f, p[-1])
    fig = plt.figure(figsize=(16, 7))
    ax = fig.add_subplot(1, 2, 1, projection="3d", computed_zorder=False)
    top = fig.add_subplot(1, 2, 2)
    forest(ax, f, hit)
    ax.plot(*p.T, color="#d62728", lw=2.2, zorder=6, label=f"PPO ({label})")
    ax.scatter(*p[-1], color="red", marker="x", s=80, zorder=9, label="collision")
    for i, (a, b, r) in enumerate(zip(f.bars.a, f.bars.b, f.bars.r, strict=True)):
        col = "red" if i == hit else "0.35" if a[2] != b[2] else str(0.85 - 0.2 * a[2])
        if a[2] == b[2]:
            top.plot([a[0], b[0]], [a[1], b[1]], color=col, lw=2 * r * 40, solid_capstyle="butt",
                     zorder=1)
        else:
            top.add_patch(plt.Circle(a[:2], r, color=col, zorder=2))
    top.plot(*p[:, :2].T, color="#d62728", lw=2.2, zorder=6)
    top.scatter(*p[-1, :2], color="red", marker="x", s=80, zorder=9)
    top.scatter(*f.start[:2], color="green", s=60, zorder=7)
    top.scatter(*f.goal[:2], color="purple", s=60, zorder=7)
    top.set(xlim=(-4, 4.5), ylim=(-4, 4), aspect="equal", xlabel="x [m]", ylabel="y [m]",
            title="top view (hit bar red; horizontal bars darker the higher they are)")
    ax.legend(loc="upper left", fontsize=8)
    fig.suptitle(f"Failed flight on test map {d} / seed {seed}: {label} hits a bar after "
                 f"{z['t'][-1]:.2f} s at {np.linalg.norm(z['vel'][-1]):.1f} m/s", fontsize=11)
    out = RES / "rl" / "rl_crash_3d.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
