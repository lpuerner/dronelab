"""P: fly the planned maps (resumable). Needs ``results/plans.json`` (p_plan.py).

    python projects/planning/scripts/p_flights.py --stage sweep --processes 2   # validation
    python projects/planning/scripts/p_flights.py --stage bench --processes 2   # test

Candidate = front end (astar / rrt) x back end (spline / minsnap / minsnap_opt) x controller.
``sweep``: every budget of ``acc_frac`` on the validation maps -> ``results/p_sweep.csv`` and
``results/p_selected.yaml`` (per candidate the fastest budget with >= ``min_success`` success,
else the most successful). ``bench``: the selected budget on the test maps per scenario ->
``results/p.csv``; nominal flights of the first three seeds per density are logged.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import yaml

from dronelab.core.eval.parallel import EpisodePool, EpisodeSpec
from dronelab.core.eval.scenarios import SCENARIOS, disturbance_fields

CONFIG = "projects/planning/configs/p.yaml"
RES = Path("projects/planning/results")
GAINS = "projects/control/results/tuning_real/{}/best_params.yaml"
KEY = ("candidate", "acc_frac", "scenario", "density", "seed")
FIELDS = [*KEY, "frontend", "backend", "controller", "feasible", "plan_failed", "crashed",
          "crash_reason", "goal_reached", "goal_time", "obstacle_clearance_min", "rmse_pos",
          "max_err", "smoothness", "ctrl_ms_per_step", "flight_time", "course_max_acc",
          "course_max_tilt_deg"]


def candidates(cfg: dict) -> list[tuple[str, str, str]]:
    return [(fe, be, c) for fe in cfg["frontends"] for be in cfg["backends"]
            for c in cfg["controllers"]]


def waypoints(plans: dict, split: str, density: str, seed: int, frontend: str):
    runs = plans[f"{split}/{density}/{seed}"]["runs"]
    r = next(r for r in runs if r["frontend"] == frontend and r["rrt_seed"] in (None, 0))
    return None if r.get("failed") else r["waypoints"]


def success(r: dict) -> bool:
    return r.get("goal_reached") in ("1.0", 1.0)


def build_specs(cfg: dict, stage: str, plans: dict) -> list[EpisodeSpec]:
    split = "val" if stage == "sweep" else "test"
    seeds = range(cfg[f"{split}_seeds"][0], cfg[f"{split}_seeds"][1] + 1)
    sel = yaml.safe_load((RES / "p_selected.yaml").read_text()) if stage == "bench" else {}
    scens = ["nominal"] if stage == "sweep" else cfg["scenarios"]
    gains = {c: yaml.safe_load(open(GAINS.format(c))) for c in cfg["controllers"]}
    specs = []
    for fe, be, c in candidates(cfg):
        name = f"{fe}_{be}_{c}"
        budgets = cfg["acc_frac"] if stage == "sweep" else [sel[name]["acc_frac"]]
        for a in budgets:
            for sname in scens:
                scen = SCENARIOS[sname]
                for d in cfg["densities"]:
                    for s in seeds:
                        wp = waypoints(plans, split, d, s, fe)
                        log = (f"{cfg['log_nominal']}/{name}_{d}_{s}.npz"
                               if stage == "bench" and sname == "nominal" and s < seeds[0] + 3
                               else None)
                        tags = {"candidate": name, "frontend": fe, "backend": be,
                                "acc_frac": a, "scenario": sname, "density": d}
                        if wp is None:  # front end failed: counted, not flown
                            specs.append(EpisodeSpec(c, "forest", 0.0, s, tags={
                                **tags, "plan_failed": True}))
                            continue
                        specs.append(EpisodeSpec(
                            c, "forest", 0.0, s, gains=gains[c],
                            disturbances=disturbance_fields(scen, s), log_path=log,
                            forest={"density": d, "waypoints": wp, "backend": be,
                                    "acc_frac": a}, tags=tags))
    return specs


def fly(specs: list[EpisodeSpec], path: Path, processes: int) -> None:
    done = set()
    if path.exists():
        done = {tuple(r[k] for k in KEY) for r in csv.DictReader(path.open())}
    specs = [s for s in specs if (s.tags["candidate"], str(s.tags["acc_frac"]),
                                  s.tags["scenario"], s.tags["density"], str(s.seed)) not in done]
    todo = [s for s in specs if s.forest]
    new = not path.exists()
    print(f"{len(specs)} episodes to fly ({len(done)} done)", flush=True)
    with path.open("a", newline="") as fh, EpisodePool(processes) as pool:
        w = csv.DictWriter(fh, FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        for s in specs:  # front-end failures: one row without a flight
            if not s.forest:
                w.writerow({**s.tags, "seed": s.seed, "controller": s.controller,
                            "feasible": False, "goal_reached": 0.0})
        for i, row in enumerate(pool.imap(todo), 1):
            w.writerow({**row, "goal_reached": row.get("goal_reached", 0.0)})
            fh.flush()
            if i % 100 == 0:
                print(f"{i}/{len(todo)}", flush=True)


def select(cfg: dict) -> None:
    rows = list(csv.DictReader((RES / "p_sweep.csv").open()))
    lines = ["| candidate | acc_frac | success | median time to goal [s] |", "|---|---:|---:|---:|"]
    sel: dict = {}
    for fe, be, c in candidates(cfg):
        name = f"{fe}_{be}_{c}"
        scored = []
        for a in cfg["acc_frac"]:
            rs = [r for r in rows if r["candidate"] == name and float(r["acc_frac"]) == a]
            ok = [float(r["goal_time"]) for r in rs if success(r)]
            s = {"acc_frac": a, "success": len(ok) / len(rs),
                 "median_goal_time": round(statistics.median(ok), 3) if ok else None}
            lines.append(f"| {name} | {a} | {s['success']:.0%} | "
                         f"{s['median_goal_time'] or float('nan'):.2f} |")
            # rule of A1: fastest with enough success, else the most successful
            rank = ((1, -s["median_goal_time"]) if s["success"] >= cfg["min_success"]
                    else (0, s["success"]))
            scored.append((rank, s))
        best = max(scored, key=lambda x: x[0])[1]
        sel[name] = best
    (RES / "p_sweep.md").write_text(
        "P budget sweep (validation maps, nominal); selection: fastest budget with "
        f">= {cfg['min_success']:.0%} success\n\n" + "\n".join(lines) + "\n")
    (RES / "p_selected.yaml").write_text(yaml.safe_dump(sel, sort_keys=True))
    print(yaml.safe_dump(sel), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--stage", choices=["sweep", "bench"], required=True)
    ap.add_argument("--processes", type=int, default=2)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    plans = json.loads((RES / "plans.json").read_text())
    Path(cfg["log_nominal"]).mkdir(parents=True, exist_ok=True)
    out = RES / ("p_sweep.csv" if args.stage == "sweep" else "p.csv")
    fly(build_specs(cfg, args.stage, plans), out, args.processes)
    if args.stage == "sweep":
        select(cfg)


if __name__ == "__main__":
    main()
