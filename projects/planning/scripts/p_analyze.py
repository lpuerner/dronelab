"""P: analysis of the planning benchmark -> ``results/p/`` (figures + report.md).

    python projects/planning/scripts/p_analyze.py

Needs ``results/plans.json``, ``results/p_sweep.csv``, ``results/p.csv``. The back-end compute
time is measured here once (first 5 test maps per density, budget 0.6 g) and cached in
``results/p/backend_times.json``.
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
from scipy.stats import spearmanr, wilcoxon  # noqa: E402

from dronelab.core.eval.plots import save_captioned  # noqa: E402
from dronelab.core.tasks.gates import DRONE_RADIUS  # noqa: E402
from dronelab.planning.forest import make_forest  # noqa: E402
from dronelab.planning.trajectory import BACKENDS, flight_course  # noqa: E402

RES = Path("projects/planning/results")
OUT = RES / "p"
CONFIG = "projects/planning/configs/p.yaml"
DENS = ["sparse", "mid", "dense"]
FE = {"astar": "A*", "rrt": "RRT*"}
BE = {"spline": "spline", "minsnap": "min-snap", "minsnap_opt": "min-snap opt."}
CTRL = {"indi": "INDI", "lqi": "LQI"}
COLORS = {"astar_spline": "#1f6fb4", "astar_minsnap_opt": "#5fb0e6", "astar_minsnap": "#b9d6ee",
          "rrt_spline": "#c8312b", "rrt_minsnap_opt": "#f08a3c", "rrt_minsnap": "#f3c9a2"}
MARK = {"indi": "o", "lqi": "D"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a66", "#e4e3df"
# paired comparisons of the time to goal (maps both reached): (first, second)
PAIRS = [("rrt_spline_lqi", "astar_spline_lqi"), ("rrt_spline_indi", "astar_spline_indi"),
         ("rrt_minsnap_opt_lqi", "astar_minsnap_opt_lqi"),
         ("astar_minsnap_opt_lqi", "astar_spline_lqi"), ("rrt_minsnap_opt_lqi", "rrt_spline_lqi"),
         ("astar_minsnap_opt_lqi", "astar_minsnap_lqi"),
         ("astar_spline_lqi", "astar_spline_indi"), ("rrt_spline_lqi", "rrt_spline_indi")]


def label(c: str) -> str:
    fe, rest = c.split("_", 1)
    be, ctrl = rest.rsplit("_", 1)
    return f"{FE[fe]} + {BE[be]} + {CTRL[ctrl]}"


def parts(c: str) -> tuple[str, str, str]:
    fe, rest = c.split("_", 1)
    be, ctrl = rest.rsplit("_", 1)
    return fe, be, ctrl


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


def ok(r: dict) -> bool:
    return r["goal_reached"] in ("1.0", "1", "True")


def score(rs: list[dict]) -> dict:
    t = [float(r["goal_time"]) for r in rs if ok(r)]
    return {"n": len(rs), "success": len(t) / len(rs) if rs else np.nan,
            "time": statistics.median(t) if t else np.nan}


def holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[k]))
        adj[k] = run
    return list(adj)


def turning(wp: np.ndarray) -> float:
    """Sum of the direction changes at the inner waypoints [rad]."""
    d = np.diff(wp, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return float(np.arccos(np.clip(np.einsum("ij,ij->i", d[:-1], d[1:]), -1, 1)).sum())


def plan_of(plans, split, density, seed, fe):
    runs = plans[f"{split}/{density}/{seed}"]["runs"]
    return next(r for r in runs if r["frontend"] == fe and r["rrt_seed"] in (None, 0))


# ----------------------------------------------------------------------------------- figures
def plot_tradeoff(rows, cands, path):
    fig, ax = plt.subplots(figsize=(8, 5))
    for c in cands:
        s = score([r for r in rows if r["candidate"] == c])
        fe, be, ctrl = parts(c)
        ax.scatter(s["time"], 100 * s["success"], s=70, marker=MARK[ctrl],
                   color=COLORS[f"{fe}_{be}"], edgecolor=INK, lw=0.6, zorder=3, label=label(c))
    ax.legend(fontsize=7, loc="lower right")
    style(ax, "median time to goal of the successful flights [s]", "goal reached [%]")
    fig.tight_layout()
    save_captioned(fig, path, "P: time to goal vs. success (60 test maps, nominal)",
                   "Every candidate = front end + back end + controller at the budget chosen on "
                   "the validation maps. Colour: front end and back end, marker: controller "
                   "(circle INDI, diamond LQI). Up and left is better.")
    plt.close(fig)


def plot_density(rows, cands, path):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    w = 0.8 / len(cands)
    for i, c in enumerate(cands):
        fe, be, ctrl = parts(c)
        sc = [score([r for r in rows if r["candidate"] == c and r["density"] == d]) for d in DENS]
        x = np.arange(3) + (i - len(cands) / 2 + 0.5) * w
        kw = {"color": COLORS[f"{fe}_{be}"], "edgecolor": INK, "lw": 0.4,
              "hatch": "//" if ctrl == "indi" else None}
        axs[0].bar(x, [100 * s["success"] for s in sc], w, label=label(c), **kw)
        axs[1].bar(x, [s["time"] for s in sc], w, **kw)
    for ax, yl in zip(axs, ["goal reached [%]", "median time to goal [s]"], strict=True):
        ax.set_xticks(range(3), DENS)
        style(ax, "bar density", yl)
    axs[0].set_ylim(50, 102)
    axs[0].legend(fontsize=6.5, ncol=2, loc="lower left")
    fig.tight_layout()
    save_captioned(fig, path, "P: success and time to goal per bar density (test maps, nominal)",
                   "20 maps per density (sparse / mid / dense = 20 / 40 / 60 vertical and as many "
                   "horizontal bars). Hatched: INDI, plain: LQI. Times are medians over the "
                   "successful flights.")
    plt.close(fig)


def plot_sweep(sweep, cands, sel, path):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    for c in cands:
        fe, be, ctrl = parts(c)
        a = sorted({float(r["acc_frac"]) for r in sweep if r["candidate"] == c})
        sc = [score([r for r in sweep if r["candidate"] == c and float(r["acc_frac"]) == x])
              for x in a]
        kw = {"color": COLORS[f"{fe}_{be}"], "marker": MARK[ctrl], "ms": 4,
              "ls": "--" if ctrl == "indi" else "-"}
        axs[0].plot(a, [100 * s["success"] for s in sc], label=label(c), **kw)
        axs[1].plot(a, [s["time"] for s in sc], **kw)
        k = a.index(sel[c]["acc_frac"])
        axs[1].scatter(a[k], sc[k]["time"], s=90, facecolor="none", edgecolor=INK, zorder=4)
    axs[0].axhline(95, color=MUTED, lw=0.8, ls=":")
    style(axs[0], "budget acc_frac [g]", "goal reached [%]")
    style(axs[1], "budget acc_frac [g]", "median time to goal [s]")
    axs[0].legend(fontsize=6.5, ncol=2, loc="lower left")
    fig.tight_layout()
    save_captioned(fig, path, "P: budget sweep on the validation maps (60 maps, nominal)",
                   "Per candidate the acceleration budget of the plan; dashed INDI, solid LQI. "
                   "Selected (circle): the fastest budget with >= 95 % success (dotted line).")
    plt.close(fig)


def length_vs_time(rows, plans, be="spline", ctrl="lqi"):
    """Per test map: RRT* minus A* in path length, turning and time to goal."""
    out = []
    a, b = f"astar_{be}_{ctrl}", f"rrt_{be}_{ctrl}"
    for d in DENS:
        for s in sorted({r["seed"] for r in rows}):
            ra = next((r for r in rows if r["candidate"] == a and r["density"] == d
                       and r["seed"] == s), None)
            rb = next((r for r in rows if r["candidate"] == b and r["density"] == d
                       and r["seed"] == s), None)
            if ra is None or rb is None or not (ok(ra) and ok(rb)):
                continue
            pa, pb = (plan_of(plans, "test", d, int(s), fe) for fe in ("astar", "rrt"))
            out.append({"density": d, "dlen": pb["len"] - pa["len"],
                        "dturn": np.degrees(turning(np.array(pb["waypoints"]))
                                            - turning(np.array(pa["waypoints"]))),
                        "dt": float(rb["goal_time"]) - float(ra["goal_time"])})
    return out


def plot_length_vs_time(lv, path):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    cols = {"sparse": "#9ac0e0", "mid": "#4a8cc4", "dense": "#1b4f80"}
    for ax, key, xl in ((axs[0], "dlen", "path length RRT* − A* [m]"),
                        (axs[1], "dturn", "total turning RRT* − A* [deg]")):
        for d in DENS:
            v = [o for o in lv if o["density"] == d]
            ax.scatter([o[key] for o in v], [o["dt"] for o in v], s=18, color=cols[d], label=d)
        rho = spearmanr([o[key] for o in lv], [o["dt"] for o in lv])
        ax.set_title(f"Spearman ρ = {rho.statistic:.2f} (p = {rho.pvalue:.2g})", fontsize=9,
                     color=MUTED)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.axvline(0, color=MUTED, lw=0.8)
        style(ax, xl, "time to goal RRT* − A* [s]" if key == "dlen" else "")
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    save_captioned(fig, path, "P: is the shorter path the faster flight? (spline + LQI)",
                   "Per test map flown successfully by both: difference RRT* − A* of the smoothed "
                   "path (left: length, right: sum of the direction changes at the waypoints) "
                   "against the difference in time to goal.")
    plt.close(fig)


def planning_stats(plans):
    st: dict = {}
    for k, v in plans.items():
        split, d, _ = k.split("/")
        straight = float(np.linalg.norm(np.subtract(v["goal"], v["start"])))
        for r in v["runs"]:
            e = st.setdefault((r["frontend"], d), {"fail": [], "t": [], "ratio": [], "raw": [],
                                                   "nwp": [], "turn": []})
            e["fail"].append(bool(r.get("failed")))
            if r.get("failed"):
                continue
            e["t"].append(r["t_search"] + r["t_smooth"])
            e["ratio"].append(r["len"] / straight)
            e["raw"].append(r["len_raw"] / straight)
            e["nwp"].append(len(r["waypoints"]))
            e["turn"].append(np.degrees(turning(np.array(r["waypoints"]))))
    spread = []
    for v in plans.values():
        rr = [r["len"] for r in v["runs"] if r["frontend"] == "rrt" and not r.get("failed")]
        if len(rr) > 1:
            spread.append((max(rr) - min(rr)) / min(rr))
    return st, float(np.median(spread))


def backend_times(plans, cfg):
    cache = OUT / "backend_times.json"
    if cache.exists():
        return json.loads(cache.read_text())
    seeds = range(cfg["test_seeds"][0], cfg["test_seeds"][0] + 5)
    out: dict = {}
    for fe in cfg["frontends"]:
        for be in BACKENDS:
            ts = []
            for d in DENS:
                for s in seeds:
                    f = make_forest(s, d)
                    wp = np.array(plan_of(plans, "test", d, s, fe)["waypoints"])
                    tic = time.perf_counter()
                    flight_course(f, wp, be, 0.6)
                    ts.append(time.perf_counter() - tic)
            out[f"{fe}_{be}"] = ts
    cache.write_text(json.dumps(out))
    return out


def plot_planning(st, bt, path):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    pos, labels = 0, []
    for fe in FE:
        for d in DENS:
            axs[0].boxplot([st[(fe, d)]["t"]], positions=[pos], widths=0.6,
                           patch_artist=True, boxprops={"facecolor": COLORS[f"{fe}_spline"],
                                                        "alpha": 0.6}, showfliers=False)
            labels.append(f"{FE[fe]}\n{d}")
            pos += 1
    axs[0].set_xticks(range(pos), labels, fontsize=8)
    axs[0].set_yscale("log")
    style(axs[0], "", "front end: search + shortcut [s]")
    keys = [f"{fe}_{be}" for fe in FE for be in BE]
    axs[1].boxplot([bt[k] for k in keys], positions=range(len(keys)), widths=0.6,
                   showfliers=False, patch_artist=True,
                   boxprops={"facecolor": "#dddddd"})
    axs[1].set_xticks(range(len(keys)), [f"{FE[k.split('_', 1)[0]]}\n{BE[k.split('_', 1)[1]]}"
                                         for k in keys], fontsize=8)
    axs[1].set_yscale("log")
    style(axs[1], "", "back end: waypoints -> trajectory [s]")
    fig.tight_layout()
    save_captioned(fig, path, "P: planning time (pure Python / numpy, one core of an i5-7300U)",
                   "Left: front end per map and density (40 maps per density, validation "
                   "and test; A*: one run, RRT*: 5000 iterations, 5 seeds per map). "
                   "Right: back end "
                   "incl. collision repair at 0.6 g on the first 5 test maps per density.")
    plt.close(fig)


def plot_clearance(rows, cands, path):
    fig, ax = plt.subplots(figsize=(11, 3.8))
    data = [[100 * float(r["obstacle_clearance_min"]) for r in rows
             if r["candidate"] == c and r["obstacle_clearance_min"]] for c in cands]
    bp = ax.boxplot(data, positions=range(len(cands)), widths=0.6, patch_artist=True,
                    showfliers=True, flierprops={"ms": 3})
    for patch, c in zip(bp["boxes"], cands, strict=True):
        fe, be, _ = parts(c)
        patch.set_facecolor(COLORS[f"{fe}_{be}"])
    ax.axhline(100 * DRONE_RADIUS, color="#c8312b", lw=1, ls="--")
    ax.text(len(cands) - 0.5, 100 * DRONE_RADIUS + 0.3, "drone radius (collision)",
            fontsize=7, color="#c8312b", ha="right")
    ax.set_xticks(range(len(cands)), [label(c).replace(" + ", "\n") for c in cands], fontsize=7)
    style(ax, "", "smallest distance to a bar surface [cm]")
    fig.tight_layout()
    save_captioned(fig, path, "P: closest approach to a bar per flight (test maps, nominal)",
                   "Distance of the centre of mass to the nearest bar surface; below the drone "
                   "radius (6 cm) is a collision. The plans keep >= drone radius + 5 cm.")
    plt.close(fig)


def paired(rows):
    out = []
    for a, b in PAIRS:
        ra = {(r["density"], r["seed"]): r for r in rows if r["candidate"] == a}
        rb = {(r["density"], r["seed"]): r for r in rows if r["candidate"] == b}
        keys = sorted(k for k in ra.keys() & rb.keys() if ok(ra[k]) and ok(rb[k]))
        d = [float(ra[k]["goal_time"]) - float(rb[k]["goal_time"]) for k in keys]
        p = wilcoxon(d).pvalue if len(d) >= 5 and any(d) else np.nan
        out.append({"a": a, "b": b, "d": d, "n": len(d), "p": p,
                    "median": float(np.median(d)), "wins": sum(x < 0 for x in d)})
    for o, q in zip(out, holm([o["p"] for o in out]), strict=True):
        o["p_holm"] = q
    return out


def plot_paired(res, path):
    fig, ax = plt.subplots(figsize=(12, 4))
    for i, o in enumerate(res):
        fe, be, _ = parts(o["a"])
        jit = np.random.default_rng(i).uniform(-0.15, 0.15, o["n"])
        ax.scatter(i + jit, o["d"], s=10, color=COLORS[f"{fe}_{be}"], alpha=0.8,
                   edgecolor="none")
        ax.plot([i - 0.25, i + 0.25], [o["median"]] * 2, color=INK, lw=1.5)
        ax.text(i, max(o["d"]) + 0.05, f"p_Holm {o['p_holm']:.3g}", ha="center", fontsize=7,
                color=MUTED)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xticks(range(len(res)), [f"{label(o['a'])}\n− {label(o['b'])}" for o in res],
                  fontsize=6.5)
    style(ax, "", "difference in time to goal [s]")
    fig.tight_layout()
    save_captioned(fig, path, "P: paired differences in time to goal (test maps, nominal)",
                   "Per test map reached by both: time of the first minus the second (< 0: first "
                   "is faster); bar = median. Each candidate at its own selected budget. Wilcoxon "
                   f"signed-rank test, Holm-corrected over the {len(res)} comparisons.")
    plt.close(fig)


# ------------------------------------------------------------------------------------- main
def main() -> None:
    cfg = yaml.safe_load(open(CONFIG))
    OUT.mkdir(parents=True, exist_ok=True)
    plans = json.loads((RES / "plans.json").read_text())
    rows = [r for r in csv.DictReader((RES / "p.csv").open()) if r["scenario"] == "nominal"]
    sweep = list(csv.DictReader((RES / "p_sweep.csv").open()))
    sel = yaml.safe_load((RES / "p_selected.yaml").read_text())
    cands = [f"{fe}_{be}_{c}" for fe in cfg["frontends"] for be in cfg["backends"]
             for c in cfg["controllers"]]
    by_time = sorted(cands, key=lambda c: score([r for r in rows if r["candidate"] == c])["time"])

    plot_tradeoff(rows, cands, OUT / "tradeoff.png")
    plot_density(rows, [c for c in by_time if parts(c)[1] != "minsnap"], OUT / "density.png")
    plot_sweep(sweep, cands, sel, OUT / "sweep.png")
    lv = length_vs_time(rows, plans)
    plot_length_vs_time(lv, OUT / "length_vs_time.png")
    st, spread = planning_stats(plans)
    bt = backend_times(plans, cfg)
    plot_planning(st, bt, OUT / "planning_time.png")
    plot_clearance(rows, by_time, OUT / "clearance.png")
    res = paired(rows)
    plot_paired(res, OUT / "paired.png")

    md = ["# P results (test maps 41000-41019 per density, nominal)", "",
          "| candidate | budget [g] | goal reached | sparse / mid / dense "
          "| median time to goal [s] | sparse / mid / dense [s] "
          "| min. clearance median [cm] | failures |",
          "|---|---:|---:|---|---:|---|---:|---|"]
    for c in by_time:
        rs = [r for r in rows if r["candidate"] == c]
        s = score(rs)
        sd = [score([r for r in rs if r["density"] == d]) for d in DENS]
        fails: dict = {}
        for r in rs:
            if not ok(r):
                k = r["crash_reason"] or ("plan failed" if r["plan_failed"] == "True" else "?")
                fails[k] = fails.get(k, 0) + 1
        clr = np.median([float(r["obstacle_clearance_min"]) for r in rs
                         if r["obstacle_clearance_min"]])
        md.append(f"| {label(c)} | {sel[c]['acc_frac']} | {s['success']:.0%} | "
                  + " / ".join(f"{x['success']:.0%}" for x in sd)
                  + f" | {s['time']:.2f} | " + " / ".join(f"{x['time']:.2f}" for x in sd)
                  + f" | {100 * clr:.1f} | "
                  + (", ".join(f"{k} {v}" for k, v in sorted(fails.items())) or "–") + " |")
    md += ["", "Front ends (all 120 maps; RRT*: 5 seeds per map):", "",
           "| front end | density | failed | search + shortcut [s] | raw / straight | "
           "smoothed / straight | waypoints | turning [deg] |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for fe in FE:
        for d in DENS:
            e = st[(fe, d)]
            md.append(f"| {FE[fe]} | {d} | {np.mean(e['fail']):.0%} | {np.median(e['t']):.2f} | "
                      f"{np.median(e['raw']):.3f} | {np.median(e['ratio']):.3f} | "
                      f"{np.median(e['nwp']):.0f} | {np.median(e['turn']):.0f} |")
    md += ["", f"RRT* path length spread over the 5 seeds per map (max − min) / min, median: "
           f"{spread:.1%}.", "", "Back end time incl. repair at 0.6 g, median [s] (15 test maps):",
           "", "| | " + " | ".join(BE.values()) + " |", "|---|---:|---:|---:|"]
    for fe in FE:
        md.append(f"| {FE[fe]} | " + " | ".join(f"{np.median(bt[f'{fe}_{be}']):.3f}" for be in BE)
                  + " |")
    rl = spearmanr([o["dlen"] for o in lv], [o["dt"] for o in lv])
    rt = spearmanr([o["dturn"] for o in lv], [o["dt"] for o in lv])
    md += ["", f"Spline + LQI, RRT* − A* per map (n = {len(lv)}): median Δlength "
           f"{np.median([o['dlen'] for o in lv]):+.3f} m, Δturning "
           f"{np.median([o['dturn'] for o in lv]):+.0f}°, Δtime "
           f"{np.median([o['dt'] for o in lv]):+.3f} s; Spearman(Δlength, Δtime) = "
           f"{rl.statistic:.2f} (p {rl.pvalue:.2g}), Spearman(Δturning, Δtime) = "
           f"{rt.statistic:.2f} (p {rt.pvalue:.2g}).",
           "", "Paired time-to-goal differences (maps both reached, Wilcoxon, Holm):", "",
           "| comparison | n | median diff [s] | first faster | p | p (Holm) |",
           "|---|---:|---:|---:|---:|---:|"]
    for o in res:
        md.append(f"| {label(o['a'])} − {label(o['b'])} | {o['n']} | {o['median']:+.3f} | "
                  f"{o['wins']}/{o['n']} | {o['p']:.2g} | {o['p_holm']:.2g} |")
    (OUT / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote", OUT / "report.md")


if __name__ == "__main__":
    main()
