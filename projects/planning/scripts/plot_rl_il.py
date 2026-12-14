"""Smoothed comparison plots of the imitation-started forest runs (rl_il2 ... rl_il5).
Writes results/rl/race_il.png and reward_il.png from checkpoints.csv and progress.csv.
Run from the repo root: python projects/planning/scripts/plot_rl_il.py"""
import csv
import sys
from pathlib import Path

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, "projects/autonomy/scripts")
import eval_a2_checkpoints as e  # noqa: E402

from dronelab.core.eval.plots import save_captioned  # noqa: E402

RUNS = ["rl_il2_s0", "rl_il3_s0", "rl_il4_s0", "rl_il5_s0"]
NOTE = ("rl_il3 starts from rl_il2 at 4 M (yaw along the flight direction); rl_il4 / rl_il5 "
        "start from rl_il3 at 10.5 M with a learning rate decaying to 0 (rl_il5: dense maps "
        "twice as often).")
cfg = yaml.safe_load(open("projects/planning/configs/rl.yaml"))
out = Path(cfg["out"])
col = {r: plt.get_cmap("tab10")(i) for i, r in enumerate(RUNS)}


def smooth(y, w):  # centred moving average, shrinking window at the ends
    y = np.asarray(y, float)
    k = w // 2
    return np.array([y[max(0, i - k):i + k + 1].mean() for i in range(len(y))])


rows = list(csv.DictReader((out / "checkpoints.csv").open()))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.6))
for r in RUNS:
    rr = sorted((int(x["steps"]), float(x["success"]), float(x["lap_median"]))
                for x in rows if x["run"] == r)
    x = np.array([s for s, _, _ in rr]) / 1e6 + e._start(cfg, r)
    for ax, y in ((a1, [100 * v for _, v, _ in rr]), (a2, [v for _, _, v in rr])):
        ax.plot(x, y, marker="o", ms=2.5, lw=0.8, color=col[r], alpha=0.3)
        ax.plot(x, smooth(y, 7), lw=2.0, color=col[r], label=r)
ref = e._reference(cfg)
a2.axhline(ref[1], color="#6b6a66", ls=":", lw=1.0, label=f"{ref[0]} {ref[1]:.2f} s")
a1.axhline(95, color="#6b6a66", ls="--", lw=1.0, label="95 %")
a1.set_ylabel("success [%]")
a2.set_ylabel(e.TEXT["forest"]["time"])
for ax in (a1, a2):
    ax.set_xlabel("training steps [M]")
    ax.grid(True, color="#e4e3df", lw=0.8)
    ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout()
save_captioned(fig, out / "race_il.png", "Imitation-started runs: validation score over training",
               e.TEXT["forest"]["score"] + " Faint: every checkpoint; bold: moving average over 7 "
               "checkpoints (0.7 M steps). " + NOTE)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7.2, 3.6))
for r in RUNS:
    rr = list(csv.DictReader((out / r / "progress.csv").open()))
    x = np.array([int(v["time/total_timesteps"]) for v in rr]) / 1e6 + e._start(cfg, r)
    y = [float(v["rollout/ep_rew_mean"]) for v in rr]
    ax.plot(x, y, lw=0.8, color=col[r], alpha=0.3)
    ax.plot(x, smooth(y, 51), lw=2.0, color=col[r], label=r)
ax.set_xlabel("training steps [M]")
ax.set_ylabel("mean episode reward")
ax.grid(True, color="#e4e3df", lw=0.8)
ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout()
save_captioned(fig, out / "reward_il.png", "Imitation-started runs: training reward over steps",
               "SB3 ep_rew_mean per update (4096 steps), training tasks with exploration noise "
               "(rl_il5 on more dense maps, so its reward is not directly comparable). Faint: "
               "every update; bold: moving average over 51 updates (~0.2 M steps). " + NOTE)
plt.close(fig)
