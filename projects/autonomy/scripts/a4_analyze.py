"""A4: plots and report of the gate-racing benchmark (``results/a4.csv``).

    python projects/autonomy/scripts/a4_analyze.py

Writes ``results/a4/`` and ``report.md``: success and lap time per condition (heatmap), the
flights on one test course as an animated GIF (3-D, top and side view, speed), paired lap-time
differences (Wilcoxon, Holm) and computing time.
"""

from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from dronelab.autonomy.planner import plan_course  # noqa: E402
from dronelab.autonomy.race import success  # noqa: E402
from dronelab.core.eval.plots import save_captioned  # noqa: E402
from dronelab.core.tasks.courses import make_course  # noqa: E402

RES = Path("projects/autonomy/results")
OUT = RES / "a4"
CONFIG = "projects/autonomy/configs/a4.yaml"
CANDS = ["indi_a1", "lqi_a1", "ppo_gates", "ppo_gates_a2noise", "ppo_gates_a2dr",
         "ppo_gates_a2drhist"]
COLORS = {"indi_a1": "#8a4fd1", "lqi_a1": "#eda100",
          "ppo_gates": "#0e9aa7", "ppo_gates_a2noise": "#d6336c", "ppo_gates_a2dr": "#9a9890",
          "ppo_gates_a2drhist": "#2f8f3a"}
LABELS = {"indi_a1": "Planner + INDI", "lqi_a1": "Planner + LQI", "ppo_gates": "PPO",
          "ppo_gates_a2noise": "PPO, noisy gates", "ppo_gates_a2dr": "PPO, rnd dist",
          "ppo_gates_a2drhist": "PPO, rnd dist + history"}
MARKERS = {"indi_a1": "v", "lqi_a1": "D", "ppo_gates": "*",
           "ppo_gates_a2noise": "P", "ppo_gates_a2dr": "X", "ppo_gates_a2drhist": "s"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a66", "#e4e3df"
# paired comparisons on the nominal test courses: (A2 variant, reference); A2dr is left out
# (one successful nominal flight)
PAIRS = [("ppo_gates", "indi_a1"), ("ppo_gates", "lqi_a1"),
         ("ppo_gates_a2noise", "indi_a1"), ("ppo_gates_a2noise", "ppo_gates"),
         ("ppo_gates_a2drhist", "indi_a1"), ("ppo_gates_a2drhist", "ppo_gates")]
PLOT_SEED = 1000


def style(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED)


def score(rs: list[dict]) -> dict:
    ok = [float(r["lap_time"]) for r in rs if success(r)]
    return {"n": len(rs), "success": len(ok) / len(rs) if rs else np.nan,
            "lap": statistics.median(ok) if ok else np.nan,
            "lap_q": np.percentile(ok, [25, 75]) if ok else (np.nan, np.nan)}


def holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[k]))
        adj[k] = run
    return list(adj)


def plot_heatmap(rows, scens, path):
    """Success per scenario and candidate as one table-like figure."""
    m = 100 * np.array([[score([r for r in rows if r["candidate"] == c and r["scenario"] == sc])[
        "success"] for c in CANDS] for sc in scens])  # empty cell -> nan
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.imshow(m, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    lap = np.array([[score([r for r in rows if r["candidate"] == c and r["scenario"] == sc])[
        "lap"] for c in CANDS] for sc in scens])
    for (i, j), v in np.ndenumerate(m):
        t = "–" if np.isnan(v) else f"{v:.0f} %"
        if not np.isnan(lap[i, j]) and v >= 50:  # lap times of a few survivors mislead
            t += f"\n{lap[i, j]:.2f} s"
        ax.text(j, i, t, ha="center", va="center", fontsize=8,
                color="white" if v < 20 or v > 85 else INK)
    ax.set_xticks(range(len(CANDS)), [LABELS[c] for c in CANDS], rotation=25, ha="right",
                  fontsize=8)
    ax.set_yticks(range(len(scens)), [SCEN_LABELS.get(x, x) for x in scens], fontsize=8)
    ax.tick_params(length=0, colors=MUTED)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    save_captioned(fig, path, "A4: success and lap time per condition (test courses)",
                   "Colour and first line: share of the 20 test courses flown through all gates "
                   "in order without touching a frame. Second line: median lap time of the "
                   "successful flights (only where >= 50 % succeed). Gate map error: the "
                   "controller gets every gate shifted by N(0, x^2) per axis.")
    plt.close(fig)


SCEN_LABELS = {"nominal": "nominal", "mass_1.2": "mass +20 %", "wind_0.06": "wind 0.06 N",
               "gust_0.02": "gusts 0.02 N", "motor_0.05": "motor lag 50 ms",
               "motor_0.1": "motor lag 100 ms", "noise_mid": "sensor noise",
               "combo_mid": "combination (mid)", "gate_noise_0.03": "gate map error 3 cm",
               "gate_noise_0.1": "gate map error 10 cm"}
# the course figure and GIF leave out PPO, rnd dist (fails almost every course)
PATH_CANDS = [c for c in CANDS if c != "ppo_gates_a2dr"]
VIEWS = [("top view", 0, 1), ("side view", 0, 2), ("speed along the course", 0, 3)]


def _frame(g) -> np.ndarray:
    """Closed outline of the gate opening (5 points)."""
    up = np.array([0.0, 0.0, 1.0])
    w, h = g.width / 2 * g.lateral, g.height / 2 * up
    return np.array([g.center + a * w + b * h for a, b in
                     ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))])


def _course_axes(gates):
    """2 x 2 figure: 3-D view, top and side view, speed over x; gates in black."""
    fig = plt.figure(figsize=(12, 9))
    ax3 = fig.add_subplot(2, 2, 1, projection="3d")
    axes = [fig.add_subplot(2, 2, k) for k in (2, 3, 4)]
    for g in gates:
        f = _frame(g)
        ax3.plot(*f.T, color=INK, lw=2)
        for ax, (_, i, j) in zip(axes[:2], VIEWS[:2], strict=True):
            ax.plot(f[:, i], f[:, j], color=INK, lw=2.5)
        axes[2].axvline(g.center[0], color=GRID, lw=3, zorder=0)
    ax3.set_title("3-D view", loc="left", fontsize=9, color=INK)
    ax3.set(xlabel="x [m]", ylabel="y [m]", xlim=(-3.2, 3.3), ylim=(-1.5, 1.5),
            zlim=(0, 2.2))
    ax3.view_init(elev=28, azim=-60)
    ax3.set_box_aspect((6.5, 3, 2.2), zoom=1.3)
    for ax, (title, i, j) in zip(axes, VIEWS, strict=True):
        style(ax, "xyz"[i] + " [m]", "speed [m/s]" if j == 3 else "xyz"[j] + " [m]")
        ax.set_title(title, loc="left", fontsize=9, color=INK)
    axes[0].set_aspect("equal", adjustable="datalim")
    axes[1].set_ylim(0.3, 2.1)
    return fig, ax3, axes


def _flights(cfg) -> dict:
    out = {}
    for c in PATH_CANDS:
        f = Path(cfg["log_nominal"]) / f"{c}_{PLOT_SEED}.npz"
        if f.exists():
            d = np.load(f)
            pv = np.column_stack([d["pos"], np.linalg.norm(d["vel"], axis=1)])  # x y z |v|
            out[c] = (pv, json.loads(str(d["meta"])))
    return out


def _label(c, p, meta) -> str:
    lap = meta.get("lap_time")
    return f"{LABELS[c]}: " + ("crash" if meta.get("crashed") or lap is None else f"{lap:.2f} s")


def gif_course(cfg, path, every: int = 3):
    """The same flights as an animation, all drones start together (real time)."""
    from matplotlib.animation import FuncAnimation, PillowWriter

    gates = make_course("gates", 1.0, PLOT_SEED).gates
    fl = _flights(cfg)
    fig, ax3, axes = _course_axes(gates)
    fig.suptitle(f"Test course {PLOT_SEED}, nominal: all candidates start together", fontsize=11)
    arts = {}
    for c, (p, meta) in fl.items():
        line3, = ax3.plot([], [], [], color=COLORS[c], lw=1.6)
        dot3, = ax3.plot([], [], [], "o", color=COLORS[c], ms=6)
        lines = [ax.plot([], [], color=COLORS[c], lw=1.4,
                         label=_label(c, p, meta) if ax is axes[2] else None)[0] for ax in axes]
        dots = [ax.plot([], [], "o", color=COLORS[c], ms=5)[0] for ax in axes]
        arts[c] = (line3, dot3, lines, dots)
    for ax, (_, i, j) in zip(axes, VIEWS, strict=True):  # fix the limits before animating
        allp = np.concatenate([p for p, _ in fl.values()])
        ax.set_xlim(allp[:, i].min() - 0.3, allp[:, i].max() + 0.3)
        ax.set_ylim(*((0.3, 2.1) if j == 2 else (allp[:, j].min() - 0.3, allp[:, j].max() + 0.3)
                      if j == 1 else (0, allp[:, j].max() + 0.3)))
    axes[2].legend(fontsize=8, frameon=False, loc="lower center", ncol=2)
    clock = fig.text(0.5, 0.02, "", ha="center", color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    n = max(len(p) for p, _ in fl.values())

    def update(k):
        for c, (p, _) in fl.items():
            q = p[:min(k, len(p) - 1) + 1]
            line3, dot3, lines, dots = arts[c]
            line3.set_data_3d(*q[:, :3].T)
            dot3.set_data_3d(*q[-1:, :3].T)
            for ln, dt, (_, i, j) in zip(lines, dots, VIEWS, strict=True):
                ln.set_data(q[:, i], q[:, j])
                dt.set_data(q[-1:, i], q[-1:, j])
        clock.set_text(f"t = {k / 48:.2f} s")
        return []

    frames = [*range(0, n, every), *[n - 1] * 24]  # hold the end for 1 s
    FuncAnimation(fig, update, frames=frames).save(path, writer=PillowWriter(fps=48 // every),
                                                   dpi=60)
    plt.close(fig)


def paired(rows, scen="nominal"):
    out = []
    for a, b in PAIRS:
        ra = {r["seed"]: r for r in rows if r["candidate"] == a and r["scenario"] == scen}
        rb = {r["seed"]: r for r in rows if r["candidate"] == b and r["scenario"] == scen}
        seeds = sorted(s for s in ra.keys() & rb.keys() if success(ra[s]) and success(rb[s]))
        d = [float(ra[s]["lap_time"]) - float(rb[s]["lap_time"]) for s in seeds]
        p = wilcoxon(d).pvalue if len(d) >= 5 and any(d) else np.nan
        out.append({"a": a, "b": b, "d": d, "n": len(d), "p": p,
                    "median": float(np.median(d)) if d else np.nan,
                    "wins": sum(x < 0 for x in d)})
    ps = [o["p"] for o in out]
    ok = [i for i, p in enumerate(ps) if not np.isnan(p)]
    for i, q in zip(ok, holm([ps[i] for i in ok]), strict=True):
        out[i]["p_holm"] = q
    return out


def compute_table(rows):
    """Offline cost (A2 training, A1 planning per course) and online controller time."""
    lines = ["| candidate | offline | online [ms / step] |", "|---|---|---:|"]
    sel = yaml.safe_load((RES / "a1_selected.yaml").read_text())
    for c in CANDS:
        ms = statistics.median(float(r["ctrl_ms_per_step"]) for r in rows
                               if r["candidate"] == c and r["scenario"] == "nominal")
        if c.startswith("ppo"):
            p = yaml.safe_load((RES / "params" / c / "best_params.yaml").read_text())
            info = json.loads((Path(p["model"]).parent / "info.json").read_text())
            off = f"training {info['cpu_h']:.1f} CPU-h ({info['steps'] / 1e6:.0f} M steps, 2 cores)"
        else:
            ctrl, var = c.split("_", 1)
            tt = []
            for s in range(1000, 1005):
                course = make_course("gates", 1.0, s)
                tic = time.perf_counter()  # process_time ticks in 15.6 ms on Windows
                plan_course(course, sel[ctrl][var]["acc_frac"])
                tt.append(time.perf_counter() - tic)
            off = f"planning {1000 * statistics.median(tt):.1f} ms per course (1 core)"
        lines.append(f"| {LABELS[c]} | {off} | {ms:.2f} |")
    return lines


def main() -> None:
    cfg = yaml.safe_load(open(CONFIG))
    rows = list(csv.DictReader((RES / "a4.csv").open()))
    OUT.mkdir(parents=True, exist_ok=True)
    scens = list(cfg["scenarios"]) + [f"gate_noise_{g:g}" for g in cfg["gate_noise"]]
    plot_heatmap(rows, scens, OUT / "success_heatmap.png")
    gif_course(cfg, OUT / "race.gif")
    res = paired(rows)

    md = ["# A4 results (test seeds 1000-1019)", "",
          "Success / median lap time of the successful flights [s] per scenario:", "",
          "| scenario | " + " | ".join(LABELS[c] for c in CANDS) + " |",
          "|---|" + "---:|" * len(CANDS)]
    for sc in scens:
        cells = []
        for c in CANDS:
            rs = [r for r in rows if r["candidate"] == c and r["scenario"] == sc]
            s = score(rs) if rs else None
            cells.append("–" if s is None else f"{s['success']:.0%} / {s['lap']:.2f}")
        md.append(f"| {sc} | " + " | ".join(cells) + " |")
    md += ["", "Paired lap time differences, nominal (both successful):", "",
           "| comparison | n | median diff [s] | first faster | p | p (Holm) |",
           "|---|---:|---:|---:|---:|---:|"]
    for o in res:
        md.append(f"| {LABELS[o['a']]} − {LABELS[o['b']]} | {o['n']} | {o['median']:+.3f} | "
                  f"{o['wins']}/{o['n']} | {o['p']:.4f} | {o.get('p_holm', np.nan):.4f} |")
    md += ["", "Computing time:", "", *compute_table(rows), ""]
    (OUT / "report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {OUT / 'report.md'}")


if __name__ == "__main__":
    main()
