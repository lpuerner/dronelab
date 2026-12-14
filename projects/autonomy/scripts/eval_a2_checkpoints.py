"""A2: fly the saved checkpoints on the 40 validation gate courses, pick the best (resumable).

    python projects/autonomy/scripts/eval_a2_checkpoints.py --runs a2_s0 a2_s1 --every 100000
    python projects/autonomy/scripts/eval_a2_checkpoints.py --runs rl_base_s0
        --config projects/planning/configs/rl.yaml

A config with ``base.env: forest`` (RL on the bar forest) is scored the same way on the 60 P
validation maps (``dronelab.planning.forest_env``; lap time = time to goal) and gets the
controller name and parameter folder of its config (``controller``, ``params``).

Score per checkpoint: success (all gates in order, no crash), median lap time, J_A (see
``dronelab.autonomy.race``). Per run the best checkpoint by the selection rule of A1 is copied
next to the run (``best_model.zip``); per run name without seed the best run becomes the
benchmark parameter set ``results/params/ppo_gates[_<name>]/best_params.yaml``. Writes
``results/rl/a2/checkpoints.csv`` and the plot ``results/rl/a2/race_over_steps.png``.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np
import yaml

from dronelab.autonomy.race import better, race_score, validation_specs
from dronelab.core.eval.parallel import EpisodePool

CONFIG = "projects/autonomy/configs/a2.yaml"
CKPT = Path("data/rl_checkpoints")
PARAMS = Path("projects/autonomy/results/params")
A1 = Path("projects/autonomy/results/a1_selected.yaml")
P_SELECTED = Path("projects/planning/results/p_selected.yaml")
FIELDS = ["run", "steps", "success", "lap_median", "crash_rate", "J", "eval_s"]
TEXT = {  # per environment: plot titles, axis label, captions
    "gates": {
        "name": "A2", "time": "median lap time of successful flights [s]",
        "score": "Test: every saved checkpoint flown on the 40 validation gate courses (seeds "
                 "100-139), gate frames are obstacles. Shown: share of flights through all gates "
                 "in order without a crash, and their median lap time; dotted = the selected "
                 "Planner + INDI.",
        "reward": "Reward: 10 per metre of progress to the next gate, +5 per gate, -20 on a "
                  "crash, minus small rate and action-change penalties"},
    "forest": {
        "name": "RL on the bar forest", "time": "median time to goal of successful flights [s]",
        "score": "Test: every saved checkpoint flown on the 60 P validation maps (seeds "
                 "40000-40019 per density). Shown: share of flights through the goal window "
                 "without touching a bar, and their median time to goal; dotted = A* + spline "
                 "+ LQI at its selected budget (P).",
        "reward": "Reward: 10 per metre of progress to the goal, +5 at the goal, -20 on a "
                  "crash (runs 2, 3: -20 - 2 |v|^2 and a penalty on the speed towards the nearest "
                  "bar), minus small rate and action-change penalties"},
}


def _env(cfg: dict) -> str:
    return "forest" if cfg["base"].get("env") == "forest" else "gates"


def _reference(cfg: dict) -> tuple[str, float] | None:
    """Time of the classical baseline on the same validation set, for the plot."""
    if _env(cfg) == "forest":
        if not P_SELECTED.exists():
            return None
        return ("A* + spline + LQI",
                yaml.safe_load(P_SELECTED.read_text())["astar_spline_lqi"]["median_goal_time"])
    if not A1.exists():
        return None
    return "Planner + INDI", yaml.safe_load(A1.read_text())["indi"]["a1"]["median_lap_time"]


def _ckpt(root: Path, n: int) -> tuple[Path, Path]:
    return root / f"model_{n}_steps.zip", root / f"model_vecnormalize_{n}_steps.pkl"


def _hp(cfg: dict, run: str) -> dict:
    """Observation settings of a run (history length, rays) for its policy wrapper."""
    info = Path(cfg["out"]) / run / "info.json"
    hp = json.loads(info.read_text())["hp"] if info.exists() else cfg["base"]
    return {"history": hp.get("history", 0), "rays": hp.get("rays"),
            "yaw_follow": hp.get("yaw_follow", 0.0)}


def _start(cfg: dict, run: str) -> float:
    """Steps [M] a run had before its own training (``init_steps``: started from another run)."""
    v = next((a for a in cfg.get("ablation", []) if run.startswith(f"{a['name']}_s")), {})
    return v.get("init_steps", 0) / 1e6


def _task(cfg: dict):
    """(controller, validation specs, score) of the config's environment."""
    if cfg["base"].get("env") == "forest":
        from dronelab.planning.forest_env import forest_score
        from dronelab.planning.forest_env import validation_specs as forest_specs

        return cfg.get("controller", "ppo_forest"), forest_specs, forest_score
    return "ppo_gates", validation_specs, race_score


def evaluate(cfg: dict, runs: list[str], every: int, table: Path) -> None:
    done = set()
    if table.exists():
        done = {(r["run"], int(r["steps"])) for r in csv.DictReader(table.open())}
    new = not table.exists()
    with table.open("a", newline="") as f, EpisodePool(2) as pool:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        ctrl, specs, score = _task(cfg)
        for run in runs:
            root = CKPT / cfg["name"] / run
            for n in sorted(int(m.stem.split("_")[1]) for m in root.glob("model_*_steps.zip")):
                if n % every or (run, n) in done:
                    continue
                m, vn = _ckpt(root, n)
                tic = time.time()
                s = score(pool.map(specs(ctrl, {"model": str(m), "vecnormalize": str(vn),
                                                **_hp(cfg, run)})))
                w.writerow({"run": run, "steps": n, **{k: s[k] for k in FIELDS[2:6]},
                            "eval_s": time.time() - tic})
                f.flush()
                print(f"[{run}] {n}: success {s['success']:.0%} lap {s['lap_median']:.2f} s "
                      f"J_A {s['J']:.2f}", flush=True)


def select(cfg: dict, rows: list[dict]) -> None:
    out = Path(cfg["out"])
    best: dict[str, dict] = {}
    for r in rows:
        s = {k: float(r[k]) for k in FIELDS[2:6]}
        if better(s, best.get(r["run"])):
            best[r["run"]] = {**s, "steps": int(r["steps"])}
    groups: dict[str, list[str]] = {}
    for run, b in best.items():
        if run.startswith("smoke"):  # pre-checks are not benchmark candidates
            continue
        d = out / run
        m, vn = _ckpt(CKPT / cfg["name"] / run, b["steps"])
        if not (d.exists() and m.exists()):
            continue
        shutil.copy(m, d / "best_model.zip")
        shutil.copy(vn, d / "best_vecnormalize.pkl")
        (d / "best_checkpoint.json").write_text(json.dumps(b, indent=2))
        print(f"[{run}] best: {b['steps']} steps, success {b['success']:.0%}, "
              f"lap {b['lap_median']:.2f} s", flush=True)
        name = run.rsplit("_s", 1)[0]
        ctrl = _task(cfg)[0]
        groups.setdefault(ctrl if name == cfg["name"] else f"{ctrl}_{name}", []).append(run)
    for name, rr in groups.items():
        run = rr[0]
        for r in rr[1:]:
            run = r if better(best[r], best[run]) else run
        d = Path(cfg.get("params", PARAMS)) / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "best_params.yaml").write_text(yaml.safe_dump({
            "model": (out / run / "best_model.zip").as_posix(),
            "vecnormalize": (out / run / "best_vecnormalize.pkl").as_posix(),
            **_hp(cfg, run), "run": run, **best[run]}))
        print(f"{name} <- {run} @ {best[run]['steps']}", flush=True)


def plot(rows: list[dict], path: Path, cfg: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from dronelab.core.eval.plots import save_captioned

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.6))
    cmap = plt.get_cmap("tab10")
    for i, run in enumerate(sorted({r["run"] for r in rows})):
        rr = sorted((int(r["steps"]), float(r["success"]), float(r["lap_median"]))
                    for r in rows if r["run"] == run)
        x = [s / 1e6 + _start(cfg, run) for s, _, _ in rr]
        lab = cfg.get("labels", {}).get(run, run)  # display name and colour from the config
        col = cfg.get("colors", {}).get(run, cmap(i))
        a1.plot(x, [100 * v for _, v, _ in rr], marker="o", ms=3.5, lw=1.2, color=col,
                label=lab)
        a2.plot(x, [v for _, _, v in rr], marker="o", ms=3.5, lw=1.2, color=col, label=lab)
    text = TEXT[_env(cfg)]
    ref = _reference(cfg)
    if ref:
        a2.axhline(ref[1], color="#6b6a66", ls=":", lw=1.0, label=f"{ref[0]} {ref[1]:.2f} s")
    a1.axhline(95, color="#6b6a66", ls="--", lw=1.0, label="95 %")
    a1.set_ylabel("success [%]")
    a2.set_ylabel(text["time"])
    for ax in (a1, a2):
        ax.set_xlabel("training steps [M]")
        ax.grid(True, color="#e4e3df", lw=0.8)
        ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    save_captioned(fig, path, f"{text['name']}: validation score over training", text["score"])
    plt.close(fig)


def plot_reward(out: Path, runs: list[str], path: Path, cfg: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from dronelab.core.eval.plots import save_captioned

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    cmap = plt.get_cmap("tab10")
    for i, run in enumerate(runs):
        rr = list(csv.DictReader((out / run / "progress.csv").open()))
        ax.plot([int(r["time/total_timesteps"]) / 1e6 + _start(cfg, run) for r in rr],
                [float(r["rollout/ep_rew_mean"]) for r in rr], lw=1.2, color=cmap(i), label=run)
    ax.set_xlabel("training steps [M]")
    ax.set_ylabel("mean episode reward")
    ax.grid(True, color="#e4e3df", lw=0.8)
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    text = TEXT[_env(cfg)]
    save_captioned(fig, path, f"{text['name']}: training reward over steps",
                   "Mean undiscounted return of the last 100 training episodes (SB3 "
                   f"ep_rew_mean), logged once per update (4096 steps). {text['reward']}; "
                   "training tasks only, with exploration noise.")
    plt.close(fig)


def plot_terms(out: Path, runs: list[str], path: Path, cfg: dict) -> None:
    """Reward terms per training episode (runs whose environment logs them, ``terms/*``)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from dronelab.core.eval.plots import save_captioned

    data = {r: list(csv.DictReader((out / r / "progress.csv").open())) for r in runs}
    data = {r: [x for x in rr if x.get("terms/progress")] for r, rr in data.items()}
    data = {r: rr for r, rr in data.items() if rr}
    if not data:
        return
    keys = ["progress", "crash", "approach", "dact", "rate", "goal"]
    fig, axes = plt.subplots(1, len(data), figsize=(4.8 * len(data), 3.6), squeeze=False)
    cmap = plt.get_cmap("tab10")
    for ax, (run, rr) in zip(axes[0], data.items(), strict=True):
        x = [int(r["time/total_timesteps"]) / 1e6 + _start(cfg, run) for r in rr]
        for i, k in enumerate(keys):
            y = np.convolve([float(r[f"terms/{k}"]) for r in rr], np.ones(20) / 20, "valid")
            ax.plot(x[19:], y, lw=1.2, color=cmap(i), label=k)
        ax.axhline(0, color="#6b6a66", lw=0.8)
        ax.set_title(run, fontsize=9)
        ax.set_xlabel("training steps [M]")
        ax.grid(True, color="#e4e3df", lw=0.8)
    axes[0][0].set_ylabel("sum per episode")
    axes[0][0].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    save_captioned(fig, path, "RL on the bar forest: reward terms over training",
                   "Mean sum of each reward term per training episode, per update (4096 steps), "
                   "moving average over 20 updates; with exploration noise.")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--every", type=int, default=100_000, help="checkpoint stride [steps]")
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--no-eval", action="store_true", help="only select + plot")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    table = Path(cfg["out"]) / "checkpoints.csv"
    table.parent.mkdir(parents=True, exist_ok=True)
    if not args.no_eval:
        evaluate(cfg, args.runs, args.every, table)
    rows = list(csv.DictReader(table.open()))
    select(cfg, rows)
    rows = [r for r in rows if not r["run"].startswith("smoke")]  # pre-checks
    plot(rows, Path(cfg["out"]) / "race_over_steps.png", cfg)
    runs = sorted({r["run"] for r in rows})
    plot_reward(Path(cfg["out"]), runs, Path(cfg["out"]) / "reward_over_steps.png", cfg)
    if _env(cfg) == "forest":
        plot_terms(Path(cfg["out"]), runs, Path(cfg["out"]) / "terms_over_steps.png", cfg)


if __name__ == "__main__":
    main()
