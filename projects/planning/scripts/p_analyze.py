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

    plot_sweep(sweep, cands, sel, OUT / "sweep.png")
    lv = length_vs_time(rows, plans)
    st, spread = planning_stats(plans)
    bt = backend_times(plans, cfg)
    res = paired(rows)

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
