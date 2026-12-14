"""P RL: crash diagnosis of the best run of each step on the 60 validation maps.

    python projects/planning/scripts/rl_crash_diag.py

The selected (best validation) checkpoint of the best pure-PPO run, the first imitation-started
run and the final refined run fly the validation maps with flight logs
(``data/forest_diag/crash/``, cached). Every flight is sorted into reached / window missed /
time out / vertical or horizontal bar hit; for bar hits it checks whether any sensor ray saw the
hit bar 0.5 s and 0.25 s before. Writes ``results/rl/crash_diagnosis.png``.
"""

from __future__ import annotations

import dataclasses
import json
from multiprocessing import get_context
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from dronelab.core.eval.parallel import run_spec  # noqa: E402
from dronelab.core.eval.plots import save_captioned  # noqa: E402
from dronelab.planning.forest import Bars, make_forest_cached  # noqa: E402
from dronelab.planning.forest_env import RAYS, sensor_dirs, validation_specs  # noqa: E402

RES = Path("projects/planning/results")
CK = Path("data/rl_checkpoints/rl")
OUT = Path("data/forest_diag/crash")
RUNS = {"rl_cam": "pure PPO", "rl_il2": "imitation start", "rl_il5": "refinement"}
CLASSES = [("reached", "#2ca02c"), ("window missed", "#e8a23b"), ("time out (hovers)", "#9ea3a8"),
           ("vertical bar hit", "#c0392b"), ("horizontal bar hit", "#7d3c98")]


def jobs():
    for run in RUNS:
        g = yaml.safe_load((RES / "params" / f"ppo_forest_{run}" / "best_params.yaml").read_text())
        for tag, n in (("best", int(g["steps"])),):
            yield run, tag, n, g | {
                "model": str(CK / f"{run}_s0" / f"model_{n}_steps.zip"),
                "vecnormalize": str(CK / f"{run}_s0" / f"model_vecnormalize_{n}_steps.pkl")}


def fly() -> list[dict]:
    table = OUT / "rows.json"
    if table.exists():
        return json.loads(table.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    specs = []
    for run, tag, n, g in jobs():
        for s in validation_specs("ppo_forest", g):
            log = str(OUT / f"{run}_{tag}_{s.tags['density']}_{s.seed}.npz")
            specs.append(dataclasses.replace(s, log_path=log,
                                             tags={**s.tags, "run": run, "tag": tag, "n": n}))
    with get_context("spawn").Pool(2) as pool:
        rows = pool.map(run_spec, specs, chunksize=2)
    keep = ("run", "tag", "n", "density", "seed", "goal_reached", "crash_reason")
    rows = [{k: r.get(k) for k in keep} for r in rows]
    table.write_text(json.dumps(rows, default=str))
    return rows


def classify(r: dict, rays: dict) -> tuple[str, list[bool]]:
    """Outcome class and, for a bar hit, whether a ray saw the hit bar 0.5 / 0.25 s before."""
    if r["goal_reached"] in (1.0, True):
        return "reached", []
    if r["crash_reason"] in (None, "None"):
        return "time out (hovers)", []
    if r["crash_reason"] != "obstacle":
        return "window missed", []  # goal_missed (also out_of_bounds / ceiling, rare)
    z = np.load(OUT / f"{r['run']}_{r['tag']}_{r['density']}_{r['seed']}.npz")
    pos, rpy = z["pos"], z["rpy"]
    bars = make_forest_cached(int(r["seed"]), r["density"]).bars
    ab = bars.b - bars.a
    t = np.clip(((pos[-1] - bars.a) * ab).sum(1) / (ab * ab).sum(1), 0, 1)
    i = int(np.argmin(np.linalg.norm(bars.a + t[:, None] * ab - pos[-1], axis=1) - bars.r))
    one = Bars(bars.a[i:i + 1], bars.b[i:i + 1], bars.r[i:i + 1])
    dirs = sensor_dirs(rays)
    seen = []
    for back in (24, 12):  # 0.5 s and 0.25 s at 48 Hz
        k = max(0, len(pos) - 1 - back)
        c, s = np.cos(rpy[k, 2]), np.sin(rpy[k, 2])
        yaw = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        seen.append(bool((one.ray_distances(pos[k], dirs @ yaw.T, rays["range"])
                          < rays["range"]).any()))
    vertical = abs(ab[i, 2]) > 0
    return ("vertical bar hit" if vertical else "horizontal bar hit"), seen


def main() -> None:
    rows = fly()
    labels, counts, blind = [], [], []
    for run, tag, _, g in jobs():
        rays = {**RAYS, **(g.get("rays") or {})}
        rr = [r for r in rows if r["run"] == run and r["tag"] == tag]
        cl = [classify(r, rays) for r in rr]
        labels.append(f"{RUNS[run]}\n{run} @ {rr[0]['n'] / 1e6:g} M")
        counts.append([sum(c == name for c, _ in cl) for name, _ in CLASSES])
        hits = [s for c, s in cl if s]
        blind.append([100 * np.mean([not s[j] for s in hits]) if hits else np.nan
                      for j in range(2)])
        print(labels[-1].replace("\n", " "), dict(zip([c for c, _ in CLASSES], counts[-1],
                                                      strict=True)), np.round(blind[-1], 0))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 0.8 * len(labels) + 2.2),
                                 gridspec_kw={"width_ratios": [1.6, 1]})
    y = np.arange(len(labels))[::-1]
    left = np.zeros(len(labels))
    for j, (name, col) in enumerate(CLASSES):
        v = np.array([c[j] for c in counts], float)
        a1.barh(y, v, left=left, color=col, label=name)
        for yy, x0, w in zip(y, left, v, strict=True):
            if w >= 3:
                a1.text(x0 + w / 2, yy, f"{w:.0f}", ha="center", va="center", color="white",
                        fontsize=8)
        left += v
    a1.set(yticks=y, yticklabels=labels, xlabel="validation flights (of 60)", xlim=(0, 60),
           title="How the flights end")
    a1.legend(ncol=3, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    b = np.array(blind)
    a2.barh(y + 0.18, b[:, 0], height=0.36, color="#4a6fa5", label="0.5 s before")
    a2.barh(y - 0.18, b[:, 1], height=0.36, color="#a3b8d8", label="0.25 s before")
    a2.set(yticks=y, yticklabels=labels, xlabel="bar hits whose bar no ray saw [%]",
           title="Was the hit bar visible?", xlim=(0, 100))
    a2.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    save_captioned(fig, RES / "rl" / "crash_diagnosis.png", "RL on the bar forest: crash diagnosis",
                   "Selected (best validation) checkpoint of the best run of each step on the "
                   "60 validation maps. rl_cam: pure PPO, forward depth camera 32 x 16 + 8-ray "
                   "ring; rl_il2: + window rays, 3-frame CNN, imitation start; rl_il5: + camera "
                   "along the flight direction, learning rate decaying to 0 (final policy).")
    plt.close(fig)


if __name__ == "__main__":
    main()
