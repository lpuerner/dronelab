"""A2: fly the saved checkpoints on the 40 validation gate courses, pick the best (resumable).

    python projects/autonomy/scripts/eval_a2_checkpoints.py --runs a2_s0 a2_s1 --every 100000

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

import yaml

from dronelab.autonomy.race import better, race_score, validation_specs
from dronelab.core.eval.parallel import EpisodePool

CONFIG = "projects/autonomy/configs/a2.yaml"
CKPT = Path("data/rl_checkpoints")
PARAMS = Path("projects/autonomy/results/params")
A1 = Path("projects/autonomy/results/a1_selected.yaml")
FIELDS = ["run", "steps", "success", "lap_median", "crash_rate", "J", "eval_s"]


def _ckpt(root: Path, n: int) -> tuple[Path, Path]:
    return root / f"model_{n}_steps.zip", root / f"model_vecnormalize_{n}_steps.pkl"


def _history(cfg: dict, run: str) -> int:
    info = Path(cfg["out"]) / run / "info.json"
    return json.loads(info.read_text())["hp"].get("history", 0) if info.exists() else 0


def evaluate(cfg: dict, runs: list[str], every: int, table: Path) -> None:
    done = set()
    if table.exists():
        done = {(r["run"], int(r["steps"])) for r in csv.DictReader(table.open())}
    new = not table.exists()
    with table.open("a", newline="") as f, EpisodePool(2) as pool:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        for run in runs:
            root = CKPT / cfg["name"] / run
            for n in sorted(int(m.stem.split("_")[1]) for m in root.glob("model_*_steps.zip")):
                if n % every or (run, n) in done:
                    continue
                m, vn = _ckpt(root, n)
                tic = time.time()
                s = race_score(pool.map(validation_specs("ppo_gates", {
                    "model": str(m), "vecnormalize": str(vn), "history": _history(cfg, run)})))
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
        groups.setdefault("ppo_gates" if name == "a2" else f"ppo_gates_{name}", []).append(run)
    for name, rr in groups.items():
        run = rr[0]
        for r in rr[1:]:
            run = r if better(best[r], best[run]) else run
        d = PARAMS / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "best_params.yaml").write_text(yaml.safe_dump({
            "model": (out / run / "best_model.zip").as_posix(),
            "vecnormalize": (out / run / "best_vecnormalize.pkl").as_posix(),
            "history": _history(cfg, run), "run": run, **best[run]}))
        print(f"{name} <- {run} @ {best[run]['steps']}", flush=True)


def plot(rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from dronelab.core.eval.plots import save_captioned

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.6))
    cmap = plt.get_cmap("tab10")
    for i, run in enumerate(sorted({r["run"] for r in rows})):
        rr = sorted((int(r["steps"]), float(r["success"]), float(r["lap_median"]))
                    for r in rows if r["run"] == run)
        x = [s / 1e6 for s, _, _ in rr]
        a1.plot(x, [100 * v for _, v, _ in rr], marker="o", ms=3.5, lw=1.2, color=cmap(i),
                label=run)
        a2.plot(x, [v for _, _, v in rr], marker="o", ms=3.5, lw=1.2, color=cmap(i), label=run)
    if A1.exists():
        ref = yaml.safe_load(A1.read_text())["indi"]["a1"]
        a2.axhline(ref["median_lap_time"], color="#6b6a66", ls=":", lw=1.0,
                   label=f"A1 + INDI {ref['median_lap_time']:.2f} s")
    a1.axhline(95, color="#6b6a66", ls="--", lw=1.0, label="95 %")
    a1.set_ylabel("success [%]")
    a2.set_ylabel("median lap time of successful flights [s]")
    for ax in (a1, a2):
        ax.set_xlabel("training steps [M]")
        ax.grid(True, color="#e4e3df", lw=0.8)
        ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    save_captioned(fig, path, "A2: validation race score over training",
                   "Test: every saved checkpoint flown on the 40 validation gate courses "
                   "(seeds 100-139), gate frames are obstacles. Shown: share of flights through "
                   "all gates in order without a crash, and their median lap time; dotted = "
                   "A1 (spline + curvature profile) with INDI.")
    plt.close(fig)


def plot_reward(out: Path, runs: list[str], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from dronelab.core.eval.plots import save_captioned

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    cmap = plt.get_cmap("tab10")
    for i, run in enumerate(runs):
        rr = list(csv.DictReader((out / run / "progress.csv").open()))
        ax.plot([int(r["time/total_timesteps"]) / 1e6 for r in rr],
                [float(r["rollout/ep_rew_mean"]) for r in rr], lw=1.2, color=cmap(i), label=run)
    ax.set_xlabel("training steps [M]")
    ax.set_ylabel("mean episode reward")
    ax.grid(True, color="#e4e3df", lw=0.8)
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    save_captioned(fig, path, "A2: training reward over steps",
                   "Mean undiscounted return of the last 100 training episodes (SB3 "
                   "ep_rew_mean), logged once per update (4096 steps). Reward: 10 per metre of "
                   "progress to the next gate, +5 per gate, -20 on a crash, minus small rate and "
                   "action-change penalties; training courses only, with exploration noise.")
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
    plot(rows, Path(cfg["out"]) / "race_over_steps.png")
    runs = sorted({r["run"] for r in rows})
    plot_reward(Path(cfg["out"]), runs, Path(cfg["out"]) / "reward_over_steps.png")


if __name__ == "__main__":
    main()
