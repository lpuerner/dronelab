# Planning – path planning through a known 3-D bar forest

Part of [dronelab](../../README.md). Question: **is the shortest path also the fastest flight, and
what does a dynamics-aware trajectory (minimum snap) bring over the spline of the autonomy
subproject?** The drone knows the map exactly, plans once before take-off and flies the plan with
a tuned controller from the [control subproject](../control/README.md). Two front ends (map →
waypoints) × three back ends (waypoints → trajectory) × two controllers = 12 candidates fly the
same unseen maps.

## Task and protocol

- **Arena (P1, `src/dronelab/planning/forest.py`):** flight space x, y ∈ ±4 m, z 0–3 m.
  Obstacles are straight bars of radius 5–15 cm: vertical bars over the full height and as many
  horizontal bars (1–4 m long, along x or y, at 0.5–2.5 m height). Three densities: `sparse` /
  `mid` / `dense` = 20 / 40 / 60 bars of each kind, i.e. 13 / 23 / 33 % of the flight space
  (z 0.3–2.7 m) blocked once inflated by drone radius + 10 cm. Bars only in |x| ≤ 3 m; start
  at x = −3.5 m, goal at x = +3.5 m, both at random side offset (±2 m) and height (0.7–2.3 m).
  Every map is checked to be solvable (A* finds a path, else resampled).
- **Seeds:** validation 40000–40019 (budget sweep), test 41000–41019, per density; course,
  bars, start and goal depend only on (seed, density), so all candidates fly the same maps.
- **Flight:** start at rest, fly through the goal: the goal is a frameless 0.5 × 0.5 m window
  perpendicular to x, the trajectory continues 1 m behind it. Time to goal = time of crossing
  the window. Crossing the goal plane outside the window (`goal_missed`), coming closer than the
  drone radius (6 cm) to a bar surface (`obstacle`), hitting the ground or tilting over is a
  failure. World `real` (aerodynamics + 20 ms motor lag), nominal only for now.
- **Controllers:** INDI and LQI with the gains tuned in R1/R2 on the path-following courses,
  **not re-tuned on the maps**; only the acceleration budget of the plan is chosen per candidate.
- **Selection rule** (as in A1): per candidate the fastest median time to goal with ≥ 95 %
  success on the 60 validation maps, budget swept over 0.4–0.8 g.
- **Statistics:** paired Wilcoxon signed-rank test on the maps both candidates reached,
  Holm-corrected over the 8 comparisons.

```bash
python projects/planning/scripts/p_plan.py --processes 2                  # results/plans.json (~40 min)
python projects/planning/scripts/p_flights.py --stage sweep --processes 2 # validation (~45 min)
python projects/planning/scripts/p_flights.py --stage bench --processes 2 # test (~12 min)
python projects/planning/scripts/p_analyze.py                             # results/p/
python projects/planning/scripts/p_plot3d.py --density dense --seed 41001 # 3-D view of one map
```

## Planners (P2)

**Front ends** (`search.py`), both followed by the same line-of-sight shortcut [5]: from each
kept point jump to the farthest point of the raw path that a straight segment reaches with
drone radius + 10 cm clearance.

- **A\*** [1] on the inflated 0.1 m voxel grid (80 × 80 × 30), 26-neighbourhood, Euclidean
  heuristic: the shortest path on the grid.
- **RRT\*** [2] in continuous space against the exact bars: 5000 iterations, step 0.5 m, rewiring
  radius 1 m, goal bias 5 %. Planned with 5 seeds per map for the statistics; the flights use
  seed 0.

**Back ends** (`trajectory.py`), acceleration budget a = acc_frac · g, speed ≤ 5 m/s:

- **spline:** the A1 planner – cubic spline through the waypoints and a curvature-limited speed
  profile (v ≤ √(a / κ), forward / backward pass).
- **min-snap:** minimum snap [3]: one 7th-order polynomial per segment, at rest at both ends,
  C6-continuous at the waypoints (the unconstrained optimum, a linear solve [4]). Segment times
  proportional to segment length, then all scaled until the peak acceleration equals the budget.
- **min-snap opt.:** the same with the relative segment times optimised for the shortest total
  time after scaling (Powell on log T, the idea of [4]).

A trajectory that comes closer than drone radius + 5 cm to a bar, leaves the flight space or
first crosses the goal plane more than 10 cm from the window centre gets the midpoint of the
offending straight segment as an extra waypoint (at most 10 rounds; no plan failed on these
maps). PSO and kinodynamic planners are not in scope: the published comparisons [6] find PSO
slower than A* and RRT* at similar path quality.

![3-D view of a dense test map](results/p/forest_3d_dense_41001.png)

## Results (P3, P4)

Selected budget, success and median time to goal on the 60 test maps (`results/p/report.md`):

| candidate | budget | goal reached | sparse / mid / dense | time to goal [s] | failures |
|---|---:|---:|---|---:|---|
| RRT\* + spline + LQI | 0.6 g | 93 % | 100 / 85 / 95 % | **2.46** | 2 obstacle, 2 goal missed |
| RRT\* + min-snap opt. + INDI | 0.7 g | 88 % | 100 / 80 / 85 % | 2.65 | 7 obstacle |
| RRT\* + min-snap opt. + LQI | 0.7 g | 98 % | 100 / 100 / 95 % | 2.69 | 1 obstacle |
| RRT\* + spline + INDI | 0.5 g | 95 % | 100 / 95 / 90 % | 2.71 | 3 obstacle |
| A\* + min-snap opt. + LQI | 0.7 g | 98 % | 100 / 100 / 95 % | 2.77 | 1 obstacle |
| A\* + spline + LQI | 0.5 g | **100 %** | 100 / 100 / 100 % | 2.79 | – |
| A\* + min-snap opt. + INDI | 0.6 g | 98 % | 100 / 100 / 95 % | 3.08 | 1 obstacle |
| A\* + spline + INDI | 0.4 g | **100 %** | 100 / 100 / 100 % | 3.17 | – |
| min-snap (4 candidates) | 0.8 g | 97–100 % | | 5.39–5.40 | ≤ 2 |

![time to goal vs. success](results/p/tradeoff.png)

![success and time per density](results/p/density.png)

![budget sweep on validation](results/p/sweep.png)

**Planning cost** (pure Python / numpy, one core of the i5-7300U, median per map):

| | sparse | mid | dense |
|---|---:|---:|---:|
| A\* + shortcut [s] | 0.41 | 0.44 | 0.53 |
| RRT\* + shortcut [s] | 6.8 | 7.6 | 8.1 |
| smoothed path / straight line, A\* | 1.017 | 1.040 | 1.049 |
| smoothed path / straight line, RRT\* | 1.015 | 1.042 | 1.070 |
| total turning at the waypoints, A\* / RRT\* [deg] | 50 / 36 | 89 / 88 | 155 / 128 |

Back end (incl. repair, 0.6 g): spline 0.04–0.10 s, min-snap 0.12–0.26 s, min-snap opt.
0.8–1.4 s per map. Both front ends solved all 120 maps; the 5 RRT\* seeds of a map differ by
2.3 % in path length (median).

![planning time](results/p/planning_time.png)

What we found:

- **The shortest path is not the fastest flight; the number of turns decides.** With spline +
  LQI, RRT\* is 0.25 s faster than A\* in the median (44 / 56 maps, p_Holm < 0.001), with INDI
  0.33 s (47 / 57), although its paths are 6 cm *longer* (median). Per map, the difference in
  time to goal does not follow the difference in path length (Spearman ρ = 0.18, p = 0.19) but
  the difference in total turning at the waypoints (ρ = 0.86, p < 0.001). A\* on the grid finds
  the shortest path, which hugs the bars and switches over and under them; after the shortcut
  this leaves more and sharper direction changes (155° vs. 128° on dense maps), and every turn
  costs speed in the curvature-limited profile. With min-snap opt. the gain of RRT\* shrinks to
  0.08 s (not significant, p_Holm 0.10).
- **Faster costs reliability.** The fastest candidates fail most: RRT\* + spline + LQI 93 %,
  RRT\* + min-snap opt. + INDI 88 % (mostly bar contacts on mid and dense maps); A\* + spline
  reaches 100 % with both controllers. On validation the spline candidates lose success quickly
  above their budget (0.7 g: 68–78 %), so the selected plans again sit close to the edge, as in
  A1.
- **Min-snap is only as good as its time allocation.** With segment times proportional to
  length it needs 5.4 s, twice the spline (2.7 s fewer with optimised times, 57 / 57 maps): the
  peak acceleration sits in one short segment and the single scale factor slows down the whole
  trajectory. With optimised times it is not faster than the spline at the selected budgets
  (A\* +0.08 s, RRT\* +0.25 s, both p_Holm ≤ 0.001), but it keeps its success at higher budgets
  (validation at 0.7 g: A\* + min-snap opt. + LQI 97 %, A\* + spline + LQI 70 %): the same
  peak acceleration is easier to follow when the jerk and snap are small. Its time allocation
  costs ~1 s of compute per map.
- **LQI flies faster than INDI here** (0.33 s with A\* + spline on 60 / 60 maps, 0.23 s with
  RRT\*), because it tolerates a higher budget (spline: 0.5–0.6 g vs. 0.4–0.5 g at ≥ 95 % success). In
  the gate races of A1 both stood at 0.6 g with INDI slightly faster. Neither was tuned for
  these maps.
- **Clearance:** the median closest approach to a bar is 13–16 cm (drone radius 6 cm, plans keep
  ≥ 11 cm); the failures are tracking errors of the controller at high budget (up to 47 cm
  maximum error), not invalid plans.

![paired differences](results/p/paired.png)

![closest approach to a bar](results/p/clearance.png)

![path length and turning vs. time](results/p/length_vs_time.png)

## RL on the bar forest (first run, failed)

Can a policy fly from the start through the goal window without a map or path, seeing the bars
only through an ideal depth sensor? Environment `dronelab.planning.forest_env`:
- **Action:** as in A2 (thrust + body rates through the PID rate loop).
- **Observation:**
  - goal relative in the body frame;
  - 48 rays (16 azimuths × elevations −30°, 0°, +30° in the yaw frame), range 3 m, giving the
    distance to the first bar surface;
  - velocity, attitude, rates, height, last action, and a 4-step history.
- **Reward:** 10 per metre of progress to the goal, +5 at the goal, −20 on a crash, plus small
  rate and action-change penalties.
- **Training:** 1500 precomputed maps (seeds 42 000–42 499 × 3 densities), nominal world, PPO
  with the A2 hyperparameters, 1 seed × 3 M steps.
- **Cost:** 255 steps/s, 3.3 h on 2 cores. Checkpoints were scored on the 60 P validation maps
  (`projects/planning/configs/rl.yaml`).

**Result: the policy did not learn to avoid bars.**
- **Success:** 0–2 % at every checkpoint (1 of 60 maps at best), against 100 % for A\* + spline
  + LQI.
- **Failures** of the selected checkpoint (0.9 M) on the 60 maps:
  - 51 bar contacts, including 15 of 20 on the sparse maps;
  - 6 goal-plane crossings outside the window;
  - 2 ground contacts.
- **Training reward** rises from −28 to ~7. The episode length stays at ~60 steps (1.25 s).

Rolling the policy out in the environment shows why:
- **It accelerates straight towards the goal to 5 m/s.** Within 1–2 s it either touches a bar
  or reaches the goal plane too fast to hit the 0.5 m window. The rays are correct: the closest
  ray matches the clearance to within a few centimetres.
- **The reward makes this a local optimum:**
  - With γ = 0.99 at 48 Hz the effective horizon is ~2 s.
  - Progress right now is worth more than the discounted goal bonus 7 m away.
  - A crash costs only as much as 2 m of progress.
- At 5 m/s the 3 m ray range is 0.6 s of look-ahead, too little to steer around a bar with the
  available tilt.

**Runs 2 and 3: reward from the literature, but invalid (the policy flew over the forest).**
Both runs change the reward:
- **Crash penalty grows with speed:** −20 − 2‖v‖², as in Zhao et al. 2024 (RA-L).
- **Penalty on the speed towards the nearest bar** within 1 m (after Lee et al. 2026):
  −10 · v_c · dt · (1 − gap / 1 m)². At contact it cancels the progress made at the same speed;
  passing a bar costs nothing.
- **Longer horizon:** γ = 0.995, about 4 s instead of 2 s.
- **Run 3 only:** a curriculum, sparse maps up to 0.5 M steps, then also mid, from 1.5 M all
  densities (after Sun et al. 2026).

The environment now logs the sum of each reward term per episode (`terms/*` in
`progress.csv`, plot below).

Results (best validation success):

| Run | Success | Checkpoint |
|---|---|---|
| Run 2 | 23 % | 2.8 M |
| Run 3 | 12 % | 3.0 M |

Bar contacts fell from 51 to 3–5 of 60. Flight logs of the best checkpoints show why:
- **58–59 of 60 flights, and every success, climb to 3.5–4.5 m above the 3 m bars.** The arena
  allows 5 m, and the RL environment had no ceiling, while the planners were limited to 2.7 m.
- **37 and 50 of the failures** are a steep descent to the window at the end that crosses the
  goal plane 0.3–0.7 m beside it.

The runs therefore did not solve the task and are not compared with P. They are kept as a
record (`rl_v2`, `rl_v3`).

**Fix, for the next runs (`rl_c2`, `rl_c3`, not yet trained):**
- Above the bars (3 m) is a crash, in training and in validation (`WithCeiling` in `run_spec`).
- The rays also see floor and ceiling (`rays.room`).
- The approach penalty also covers floor and ceiling.

![RL validation over training](results/rl/race_over_steps.png)

![reward terms over training](results/rl/terms_over_steps.png)

## Limitations

- Nominal flights only; the disturbance scenarios of A4 (wind, mass, motor lag, combo) are the
  next step.
- One map family with straight bars, 20 test maps per density; the bars are drawn uniformly, so
  most maps have an almost straight solution (paths 2–7 % longer than the straight line). The
  densities were raised from the first draft (6–18 vertical bars only) because the shortest path
  was nearly always a straight line.
- Planning times are pure Python / numpy and only comparable with each other; compiled planners
  are 10–100× faster. RRT\* runs a fixed number of iterations instead of stopping at a time
  budget.
- Flights use RRT\* seed 0 only; the planning statistics cover 5 seeds. The 5 seeds differ by
  ~2 % in length, so a different seed may give a different flight time.
- INDI and LQI were not re-tuned on the maps; a tuned controller would likely allow higher
  budgets. The plain min-snap candidates still had ≥ 97 % success at 0.8 g, the top of the
  sweep, so their selected budget is a lower bound.
- The first benchmark run had no goal-plane check in the repair: plain min-snap polynomials
  overshot and crossed the goal plane up to 1.2 m beside the window (7 + 7 `goal_missed` with
  A\*). The check was added and all flights were repeated; the spline and min-snap opt. results
  did not change.

## References

1. P. E. Hart, N. J. Nilsson, B. Raphael, "A Formal Basis for the Heuristic Determination of Minimum Cost Paths," *IEEE Transactions on Systems Science and Cybernetics*, vol. 4, no. 2, pp. 100–107, 1968. (not yet checked against the PDF)
2. S. Karaman, E. Frazzoli, "Sampling-based algorithms for optimal motion planning," *The International Journal of Robotics Research*, vol. 30, no. 7, pp. 846–894, 2011. (not yet checked against the PDF)
3. D. Mellinger, V. Kumar, "Minimum snap trajectory generation and control for quadrotors," *IEEE International Conference on Robotics and Automation (ICRA)*, 2011, pp. 2520–2525. (not yet checked against the PDF)
4. C. Richter, A. Bry, N. Roy, "Polynomial Trajectory Planning for Aggressive Quadrotor Flight in Dense Indoor Environments," *Robotics Research (ISRR 2013)*, Springer Tracts in Advanced Robotics, vol. 114, pp. 649–666, 2016. (not yet checked against the PDF)
5. V. Chiciudean, F. Oniga, "Pathfinding in a 3D Grid for UAV Navigation," *IEEE International Conference on Intelligent Computer Communication and Processing (ICCP)*, 2022.
6. H. Cheriet, K. Kihel Badra, S. Chouraqui, "Comparative Analysis of UAV Path Planning Algorithms for Efficient Navigation in Urban 3D Environments," arXiv preprint, 2025. [arXiv:2508.16515](https://arxiv.org/abs/2508.16515)
