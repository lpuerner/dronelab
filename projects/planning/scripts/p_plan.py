"""P: plan every map once (resumable) -> ``results/plans.json``.

    python projects/planning/scripts/p_plan.py --processes 2

Per map (split, density, seed): A* + line-of-sight shortcut, and RRT* (``rrt.seeds`` seeds) +
shortcut. Stored: the smoothed waypoints (A*, RRT* seed 0) and per front end the planning time
and the path length before / after smoothing. Back-end time depends on the budget and is
measured in the analysis.
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import get_context
from pathlib import Path

import yaml

CONFIG = "projects/planning/configs/p.yaml"
OUT = Path("projects/planning/results/plans.json")


def key(split: str, density: str, seed: int) -> str:
    return f"{split}/{density}/{seed}"


def plan_map(job: tuple) -> tuple[str, dict]:
    split, density, seed, rrt = job
    from dronelab.planning.forest import make_forest
    from dronelab.planning.search import astar, path_length, rrt_star, shortcut

    f = make_forest(seed, density)
    out: dict = {"start": f.start.tolist(), "goal": f.goal.tolist(), "runs": []}
    tic = time.perf_counter()
    raw = astar(f)
    t_search = time.perf_counter() - tic
    tic = time.perf_counter()
    wp = shortcut(f, raw)
    out["runs"].append({"frontend": "astar", "rrt_seed": None, "t_search": t_search,
                        "t_smooth": time.perf_counter() - tic, "len_raw": path_length(raw),
                        "len": path_length(wp), "waypoints": wp.tolist()})
    for s in range(rrt["seeds"]):
        tic = time.perf_counter()
        raw = rrt_star(f, s, iters=rrt["iters"])
        t_search = time.perf_counter() - tic
        if raw is None:
            out["runs"].append({"frontend": "rrt", "rrt_seed": s, "t_search": t_search,
                                "failed": True})
            continue
        tic = time.perf_counter()
        wp = shortcut(f, raw)
        out["runs"].append({"frontend": "rrt", "rrt_seed": s, "t_search": t_search,
                            "t_smooth": time.perf_counter() - tic, "len_raw": path_length(raw),
                            "len": path_length(wp), "waypoints": wp.tolist()})
    return key(split, density, seed), out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--processes", type=int, default=2)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    plans = json.loads(OUT.read_text()) if OUT.exists() else {}
    jobs = [(split, d, s, cfg["rrt"]) for split in ("val", "test") for d in cfg["densities"]
            for s in range(cfg[f"{split}_seeds"][0], cfg[f"{split}_seeds"][1] + 1)
            if key(split, d, s) not in plans]
    print(f"{len(jobs)} maps to plan ({len(plans)} done)", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with get_context("spawn").Pool(args.processes) as pool:
        for i, (k, v) in enumerate(pool.imap_unordered(plan_map, jobs, chunksize=1), 1):
            plans[k] = v
            OUT.write_text(json.dumps(plans))  # small file: rewrite = resumable
            print(f"{i}/{len(jobs)} {k}", flush=True)


if __name__ == "__main__":
    main()
