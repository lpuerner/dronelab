"""A4: fly all gate-racing candidates on the test seeds (resumable).

    python projects/autonomy/scripts/a4_benchmark.py --processes 2

One row per (candidate, scenario, seed) in ``results/a4.csv``; scenario ``gate_noise_<std>``
is the map-error test (nominal world, erroneous gate positions for the controller). The
nominal flights are logged (``log_nominal``) for the path plots of ``a4_analyze.py``.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import yaml

from dronelab.core.eval.parallel import EpisodePool, EpisodeSpec
from dronelab.core.eval.scenarios import SCENARIOS, disturbance_fields

CONFIG = "projects/autonomy/configs/a4.yaml"
OUT = Path("projects/autonomy/results")
CTRL_GAINS = "projects/control/results/tuning_real/{}/best_params.yaml"
RL_GAINS = "projects/autonomy/results/params/{}/best_params.yaml"
KEY = ("candidate", "scenario", "seed")
FIELDS = [*KEY, "controller", "variant", "kind", "level", "gate_noise", "crashed",
          "crash_reason", "gates_in_order", "gates_total", "lap_time", "gate_clearance_min",
          "smoothness", "ctrl_ms_per_step", "flight_time"]


def build_specs(cfg: dict) -> list[EpisodeSpec]:
    a1 = yaml.safe_load((OUT / "a1_selected.yaml").read_text())
    seeds = range(cfg["seeds"][0], cfg["seeds"][1] + 1)
    specs = []
    for name, c in cfg["candidates"].items():
        ctrl, variant = c["controller"], c.get("variant", "a2")
        if ctrl.startswith("ppo_gates"):
            gains = yaml.safe_load(open(RL_GAINS.format(c.get("params", name))))
            planner = None
        else:
            gains = yaml.safe_load(open(CTRL_GAINS.format(ctrl)))
            planner = {"acc_frac": a1[ctrl][variant]["acc_frac"], "optimize": variant == "a1plus"}
        runs = [(SCENARIOS[s], 0.0) for s in cfg["scenarios"]]
        if name in cfg["gate_noise_candidates"]:
            runs += [(SCENARIOS["nominal"], g) for g in cfg["gate_noise"]]
        for scen, g in runs:
            sname = f"gate_noise_{g:g}" if g else scen.name
            for seed in seeds:
                log = (f"{cfg['log_nominal']}/{name}_{seed}.npz" if sname == "nominal" else None)
                specs.append(EpisodeSpec(
                    ctrl, "gates", 1.0, seed, gains=gains, gate_frames=True, planner=planner,
                    disturbances=disturbance_fields(scen, seed), gate_noise=g, log_path=log,
                    tags={"candidate": name, "variant": variant, "scenario": sname,
                          "kind": "gate_noise" if g else scen.kind,
                          "level": g if g else scen.level, "gate_noise": g}))
    return specs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--processes", type=int, default=2)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    Path(cfg["log_nominal"]).mkdir(parents=True, exist_ok=True)
    path = OUT / f"{cfg['name']}.csv"
    done = set()
    if path.exists():
        done = {tuple(r[k] for k in KEY) for r in csv.DictReader(path.open())}
    specs = [s for s in build_specs(cfg)
             if (s.tags["candidate"], s.tags["scenario"], str(s.seed)) not in done]
    print(f"{len(specs)} episodes to fly ({len(done)} done)", flush=True)
    new = not path.exists()
    with path.open("a", newline="") as fh, EpisodePool(args.processes) as pool:
        w = csv.DictWriter(fh, FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        for i, row in enumerate(pool.imap(specs), 1):
            w.writerow(row)
            fh.flush()
            if i % 50 == 0:
                print(f"{i}/{len(specs)}", flush=True)


if __name__ == "__main__":
    main()
