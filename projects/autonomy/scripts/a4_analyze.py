"""A4: plots and report of the gate-racing benchmark (``results/a4.csv``).

    python projects/autonomy/scripts/a4_analyze.py

Writes ``results/a4/*.png`` and ``results/a4/report.md``: success and lap time per scenario,
paths of one test course (top and side view, coloured by speed), speed along the course,
clearance to the frame, paired lap-time differences (Wilcoxon, Holm) and computing time.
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


def plot_scenarios(rows, scens, path):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True)
    x = np.arange(len(scens))
    for i, c in enumerate(CANDS):
        dx = (i - (len(CANDS) - 1) / 2) * 0.1
        s = [score([r for r in rows if r["candidate"] == c and r["scenario"] == sc])
             for sc in scens]
        kw = {"color": COLORS[c], "marker": MARKERS[c], "ms": 6, "ls": "none",
              "markeredgecolor": "white", "markeredgewidth": 0.6, "label": LABELS[c]}
        a1.plot(x + dx, [100 * v["success"] for v in s], **kw)
        lap = np.array([v["lap"] for v in s])
        q = np.array([v["lap_q"] for v in s])
        a2.errorbar(x + dx, lap, yerr=[lap - q[:, 0], q[:, 1] - lap], ecolor=COLORS[c],
                    elinewidth=0.9, capsize=0, **kw)
    style(a1, "", "success [%]")
    style(a2, "", "lap time of successful flights [s]")
    a1.set_ylim(-5, 105)
    a2.set_xticks(x, scens, rotation=25, ha="right")
    a1.legend(frameon=False, fontsize=8, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0))
    fig.tight_layout()
    save_captioned(fig, path, "A4: success and lap time per scenario (test courses)",
                   "Test: 20 gates courses (seeds 1000-1019) per scenario, real world, gate "
                   "frames are obstacles. Success = all gates in order without a crash. Lap time: "
                   "median and interquartile range of the successful flights. gate_noise_x: the "
                   "controller gets gate positions with an error of std x m per axis, collisions "
                   "use the real gates. Planner = spline through the gates with a "
                   "curvature-limited speed profile (A1); PPO = learned policy that sees the next "
                   "two gates (A2); rnd dist = trained with random mass, wind and motor lag.")
    plt.close(fig)


def plot_heatmap(rows, scens, path):
    """Success per scenario and candidate as one table-like figure."""
    m = 100 * np.array([[score([r for r in rows if r["candidate"] == c and r["scenario"] == sc])[
        "success"] for c in CANDS] for sc in scens])  # empty cell -> nan
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.imshow(m, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    for (i, j), v in np.ndenumerate(m):
        ax.text(j, i, "–" if np.isnan(v) else f"{v:.0f}", ha="center", va="center", fontsize=8,
                color="white" if v < 20 or v > 85 else INK)
    ax.set_xticks(range(len(CANDS)), [LABELS[c] for c in CANDS], rotation=25, ha="right",
                  fontsize=8)
    ax.set_yticks(range(len(scens)), scens, fontsize=8)
    ax.tick_params(length=0, colors=MUTED)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    save_captioned(fig, path, "A4: success [%] per scenario (test courses)",
                   "Share of the 20 test courses flown through all gates in order without a "
                   "crash, real world, gate frames are obstacles. rnd dist = trained with random "
                   "mass, wind and motor lag; history = sees its last 4 steps.")
    plt.close(fig)


def _gate_segments(g):
    up = np.array([0.0, 0.0, 1.0])
    top = [g.center - g.width / 2 * g.lateral, g.center + g.width / 2 * g.lateral]
    side = [g.center - g.height / 2 * up, g.center + g.height / 2 * up]
    return np.array(top), np.array(side)


def plot_paths(cfg, path):
    gates = make_course("gates", 1.0, PLOT_SEED).gates
    fig, axes = plt.subplots(len(CANDS), 2, figsize=(10, 2.1 * len(CANDS)),
                             gridspec_kw={"width_ratios": [1.4, 1]})
    vmax, sc = 0.0, None
    flights = {}
    for c in CANDS:
        f = Path(cfg["log_nominal"]) / f"{c}_{PLOT_SEED}.npz"
        if f.exists():
            d = np.load(f)
            flights[c] = (d["pos"], np.linalg.norm(d["vel"], axis=1),
                          json.loads(str(d["meta"])))
            vmax = max(vmax, flights[c][1].max())
    for row, c in zip(axes, CANDS, strict=True):
        for ax, (i, j), lab in ((row[0], (0, 1), "y [m]"), (row[1], (0, 2), "z [m]")):
            for g in gates:
                top, side = _gate_segments(g)
                seg = top if j == 1 else side
                ax.plot(seg[:, i], seg[:, j], color=INK, lw=3, solid_capstyle="butt")
            if c in flights:
                p, v, meta = flights[c]
                sc = ax.scatter(p[:, i], p[:, j], c=v, s=2, cmap="viridis", vmin=0, vmax=vmax)
                if meta.get("crashed"):
                    ax.plot(*p[-1, [i, j]], "x", color="#d03b3b", ms=8, mew=2)
            style(ax, "x [m]" if c == CANDS[-1] else "", lab)
            ax.set_aspect("equal", adjustable="datalim")
        row[0].set_title(LABELS[c], loc="left", fontsize=9, color=INK)
    fig.tight_layout()
    if sc is not None:
        fig.colorbar(sc, ax=axes, fraction=0.025, pad=0.01, label="speed [m/s]")
    save_captioned(fig, path, f"A4: flown paths on test course {PLOT_SEED} (nominal)",
                   "Left: top view, right: side view; black bars = gate openings (0.5 m), "
                   "colour = speed, red cross = crash. The planners fly a planned spline, PPO "
                   "sees only the next two gates.")
    plt.close(fig)


def plot_speed(cfg, path):
    gates = make_course("gates", 1.0, PLOT_SEED).gates
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for g in gates:
        ax.axvline(g.center[0], color=GRID, lw=2.5, zorder=0)
    for c in CANDS:
        f = Path(cfg["log_nominal"]) / f"{c}_{PLOT_SEED}.npz"
        if f.exists():
            d = np.load(f)
            ax.plot(d["pos"][:, 0], np.linalg.norm(d["vel"], axis=1), color=COLORS[c], lw=1.4,
                    label=LABELS[c])
    style(ax, "x along the course [m]", "speed [m/s]")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save_captioned(fig, path, f"A4: speed along test course {PLOT_SEED} (nominal)",
                   "Speed over the x coordinate (the courses run along x); grey bars = gates.")
    plt.close(fig)


def plot_clearance(rows, path):
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for i, c in enumerate(CANDS):
        v = [100 * float(r["gate_clearance_min"]) for r in rows
             if r["candidate"] == c and r["scenario"] == "nominal" and success(r)]
        jit = np.random.default_rng(i).uniform(-0.15, 0.15, len(v))
        ax.scatter(i + jit, v, s=14, color=COLORS[c], alpha=0.8, edgecolor="none")
        if v:
            ax.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, color=INK, lw=1.5)
    ax.axhline(6, color=MUTED, ls=":", lw=1)  # DRONE_RADIUS
    ax.set_xticks(range(len(CANDS)), [LABELS[c] for c in CANDS], fontsize=8)
    style(ax, "", "smallest clearance [cm]")
    fig.tight_layout()
    save_captioned(fig, path, "A4: clearance to the gate frame (nominal, test courses)",
                   "Per successful flight the smallest distance of the centre of mass to the "
                   "edge of the opening when crossing a gate; bar = median; dotted = drone "
                   "radius (below it the frame is touched).")
    plt.close(fig)


def plot_tradeoff(path):
    """Validation: planner budget sweep as curves, PPO checkpoints as points (seeds 100-139)."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    sweep = list(csv.DictReader((RES / "a1_sweep.csv").open()))
    for c, (ctrl, var) in (("indi_a1", ("indi", "a1")), ("lqi_a1", ("lqi", "a1"))):
        pts = []
        for f in sorted({float(r["acc_frac"]) for r in sweep}):
            s = score([r for r in sweep if r["controller"] == ctrl and r["variant"] == var
                       and float(r["acc_frac"]) == f])
            pts.append((s["lap"], 100 * s["success"], f))
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COLORS[c], lw=1.2,
                marker=MARKERS[c], ms=5, label=f"{LABELS[c]} (budget 0.3-0.8 g)")
        for lap, sr, f in pts if c == "indi_a1" else []:  # one curve labelled, less clutter
            ax.annotate(f"{f:g}", (lap, sr), fontsize=6.5, color=MUTED,
                        xytext=(3, 3), textcoords="offset points")
    ck = list(csv.DictReader((RES / "rl" / "a2" / "checkpoints.csv").open()))
    for c, prefix in (("ppo_gates", "a2_s"), ("ppo_gates_a2noise", "a2noise_s"),
                      ("ppo_gates_a2dr", "a2dr_s"), ("ppo_gates_a2drhist", "a2drhist_s")):
        rr = [r for r in ck if r["run"].startswith(prefix) and int(r["steps"]) >= 1_000_000]
        ax.scatter([float(r["lap_median"]) for r in rr], [100 * float(r["success"]) for r in rr],
                   s=18, color=COLORS[c], alpha=0.7, edgecolor="none",
                   label=f"{LABELS[c]} checkpoints ≥ 1 M steps")
    ax.axhline(95, color=MUTED, ls="--", lw=1)
    style(ax, "median lap time of successful flights [s]", "success [%]")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    save_captioned(fig, path, "Lap time vs. success on the validation courses",
                   "40 validation gates courses (seeds 100-139), nominal. Planner: one point "
                   "per acceleration budget (labels on Planner + INDI: fraction of g, 0.3-0.8). "
                   "PPO: every checkpoint from 1 M steps on (two seeds; the variants one seed "
                   "each). Dashed: the 95 % success the selection rule demands.")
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


def plot_paired(res, path):
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for i, o in enumerate(res):
        jit = np.random.default_rng(i).uniform(-0.15, 0.15, o["n"])
        ax.scatter(i + jit, o["d"], s=14, color=COLORS[o["a"]], alpha=0.8, edgecolor="none")
        if o["d"]:
            ax.plot([i - 0.25, i + 0.25], [o["median"]] * 2, color=INK, lw=1.5)
            ax.text(i, max(o["d"]) + 0.05,
                    f"p_Holm {o.get('p_holm', np.nan):.3f}", ha="center", fontsize=7,
                    color=MUTED)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xticks(range(len(res)), [f"{LABELS[o['a']]}\n− {LABELS[o['b']]}" for o in res],
                  fontsize=7.5)
    style(ax, "", "lap-time difference [s]")
    fig.tight_layout()
    save_captioned(fig, path, "A4: paired lap-time differences (nominal, test courses)",
                   "Per test course flown successfully by both: lap time of the first minus the "
                   "second (< 0: first is faster); bar = median. Wilcoxon signed-rank test, "
                   f"Holm-corrected over the {len(res)} comparisons.")
    plt.close(fig)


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
    plot_tradeoff(OUT / "tradeoff_validation.png")
    plot_scenarios(rows, scens, OUT / "scenarios.png")
    plot_heatmap(rows, scens, OUT / "success_heatmap.png")
    plot_paths(cfg, OUT / "paths.png")
    plot_speed(cfg, OUT / "speed.png")
    plot_clearance(rows, OUT / "clearance.png")
    res = paired(rows)
    plot_paired(res, OUT / "paired.png")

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
