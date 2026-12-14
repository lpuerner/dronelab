# Planning – path planning through a known 3-D bar forest

Part of [dronelab](../../README.md). Question: **is the shortest path also the fastest flight, and
what does a dynamics-aware trajectory (minimum snap) bring over the spline of the autonomy
subproject?** The drone knows the map exactly, plans once before take-off and flies the plan with
a tuned controller from the [control subproject](../control/README.md). Two front ends (map →
waypoints) × three back ends (waypoints → trajectory) × two controllers = 12 candidates fly the
same unseen maps. A second part (P5) asks how close a learned policy gets **without the map**,
with only a depth camera: imitation from a local expert + PPO reaches ~80 % against 100 % for
the planners.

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

## RL without a map (P5)

Can a policy fly from the start through the goal window **without a map or a path**, seeing the
bars only through an onboard depth sensor? The planners above are the upper bound here: they
know every bar exactly. Environment `dronelab.planning.forest_env`, config
`projects/planning/configs/rl.yaml`.

**Final setup:**
- **Action:** collective thrust + body rates through the PID rate loop (as in A2). The yaw-rate
  action is replaced by a law that turns the camera along the horizontal flight direction
  (towards the goal below 0.5 m/s).
- **Observation:**
  - forward depth camera 32 × 16 rays over 90° × 60° (range 3 m), the last 3 frames;
  - a ring of 8 rays around the drone; the rays also see floor, ceiling and the goal wall;
  - goal relative in the body frame, velocity, attitude, rates, height, last action, 4-step
    history.
- **Network:** CNN (3 conv layers, 16-32-32 channels) on the camera frames → 64 features, with
  the other inputs into an MLP 2 × 128 (actor and critic).
- **Reward:**
  - 10 per metre of progress, +50 at the goal, −2 per second, −20 at the time limit;
  - crash −20 − 2‖v‖² (−70 at 5 m/s);
  - penalty on the speed towards the nearest bar, floor or ceiling within 1 m;
  - a pull to the window centre in the last metre;
  - small rate and action-change penalties.
- **Ceiling:** above the bars (3 m) is a crash, in training and in validation.
- **Training:** 1500 precomputed maps (seeds 42 000–42 499 × 3 densities), nominal world, PPO
  (learning rate 3 × 10⁻⁴, KL limit 0.02), 2 environments on 2 CPU cores, 170–320 steps/s.
- **Imitation start (DAgger):** a local expert flies the training maps. It plans only on the bars
  its rays have seen so far and re-plans when a new one appears, then flies the plan with a PID
  cascade. In 12 rounds of 300 flights, the share of expert actions falls from 1 to 0 in steps
  of 0.1, and every visited state is labelled with the expert's action (~5 h).
- **Selection:** every 100 k steps a checkpoint flies the 60 P validation maps; the best
  validation success is the selected policy. It flies the 60 test maps once.

### How the setup was found

| Step | Run | Change | Steps | Best validation |
|---|---|---|---|---|
| 1. pure PPO | `rl_base` | 48 rays around the drone, progress reward | 3 M | 2 % |
| | `rl_c2` | ceiling; speed-scaled crash and approach penalties; rays see floor and ceiling | 6 M | 8 % |
| | `rl_cam` | forward depth camera 32 × 16 + 8-ray ring | 10 M | 10 % (0 % test) |
| 2. imitation start | `rl_il` | DAgger from the map planner, then PPO | – | 5 % after DAgger |
| | `rl_il2` | DAgger from the local expert, CNN on 3 frames, goal bonus, time penalty | 7.5 M | 87 % |
| 3. refinement | `rl_il3` | camera along the flight direction, from `rl_il2` at 4 M | 7 M | 82 % |
| | `rl_il4` / `rl_il5` | learning rate decaying to 0, from `rl_il3` at 6.5 M (`rl_il5`: dense maps twice as often) | 3 M each | 87 % / 88 % |

1. **Pure PPO does not learn to avoid bars.**
   - `rl_base` accelerates straight to 5 m/s and hits a bar within 1–2 s.
   - With 48 rays (`rl_c2`), 62 % of the hit bars lay between the rays 0.5 s before the hit:
     the drone was blind.
   - With the camera (`rl_cam`), 88 % of the hit bars were visible, but after 10 M steps the
     policy still flew into them, missed the window or hovered in front of it.
2. **Imitation needs an expert with the same information.**
   - The map planner reacts to bars the camera never saw. Its student learns the average of
     these choices and reaches 5 %.
   - The local expert sees what the student sees (98 % success on the test maps).
   - After DAgger the student alone still crashes most flights (at best 17 % on training maps).
     PPO from this start reaches 75 % after 4 M steps, where pure PPO stayed below 10 %.
3. **Refinement changes the kind of failure, not the level.**
   - `rl_il2` copied the experts' fixed yaw and flew sideways: 14 of 35 failures were hits at
     the forest exit, on bars outside the ±45° camera. With the camera along the flight
     direction (`rl_il3`) the median angle between camera axis and flight direction fell from
     15–19° to ~5°, and the hits in the middle of the forest halved.
   - With a constant learning rate every PPO update ran into the KL limit. The validation success
     jumped by ±10 points between neighbouring checkpoints, and about half of the maps flipped
     between success and failure. A decaying learning rate (`rl_il4`, `rl_il5`) smoothed the
     curve, raised the late checkpoints from 71 % to 76–78 % and cut the time to the goal from
     3.9 s to 3.0–3.2 s.

![validation success and time to goal of the imitation-started runs](results/rl/race_il.png)

![training reward of the imitation-started runs](results/rl/reward_il.png)

### Results

| Policy | Validation | Test | Test sparse / mid / dense (of 20) |
|---|---|---|---|
| **`rl_il5` @ 0.5 M (selected)** | 53 / 60 (88 %) | 47 / 60 (78 %) | 18 / 16 / 13 |
| `rl_il2` @ 5.2 M | 52 / 60 | 48 / 60 | 17 / 19 / 12 |
| `rl_il3` @ 6.5 M | 49 / 60 | 52 / 60 | 19 / 19 / 14 |
| `rl_il4` final (3 M) | 49 / 60 | 45 / 60 | 19 / 13 / 13 |
| `rl_il5` final (3 M) | 49 / 60 | 47 / 60 | 18 / 17 / 12 |
| local expert (knows the bars it has seen) | – | 98 % | – |
| A\* + spline + LQI (knows the map) | 100 % | 100 % | – |

- **All imitation-started policies reach 78–84 % on the 120 maps.** The differences are within
  the noise: one map is 1.7 points, and the binomial standard error on 60 maps is ~5 points.
- **The best validation checkpoint is optimistic:** `rl_il5` @ 0.5 M drops from 88 % on the
  validation maps to 78 % on the test maps.
- **Time to the goal:** the selected policy needs 3.8 s (median of the successful test flights),
  against 2.8 s for A\* + spline + LQI and 2.5 s for RRT\* + spline + LQI. The planners fly a
  known trajectory; the policy has to slow down for bars it has just seen.

![the selected policy on one test map per density, with the planner flight](results/rl/rl_forest_3d.png)

### Why the policies crash

Crash analysis of the final `rl_il4` and `rl_il5` checkpoints on the 120 maps (50 failures, 47
bar hits):
- **The bar is usually visible.** In 36 of 47 hits the bar was inside the camera image 0.5 s
  before, ~0.9 m away. At 2 m/s that is enough to dodge 0.3 m with ~17° tilt, so most failures
  are late or wrong reactions, not missing perception.
- **Faster policies take more risk.** With the decaying learning rate the policies fly faster
  (2.3–2.5 m/s mean) and hit bars at 1.6–2.7 m/s. The reward allows this: one second saved is
  worth 2 points, a crash costs ~30 plus the lost goal bonus.
- **Bars leave the image below the drone.** 8 of 16 hits on horizontal bars across the flight
  direction come from above: the drone climbs over the bar, the bar leaves the image at the
  bottom (−23° to −39°, the camera reaches −30°), and the drone sinks onto it. The ring rays are
  horizontal only.
- **Many failures happen right after the start.** 11 hits occur within 0.5–0.9 s, at the first
  row of bars, while the drone accelerates.
- **The failures are not map-specific.** No test or validation map fails for all four policies
  `rl_il2`–`rl_il5`, so the remaining failures are mostly independent between policies.

![crash diagnosis of rl_c2, rl_cam and rl_il2](results/rl/crash_diagnosis.png)

![one failed flight of the selected policy](results/rl/rl_crash_3d.png)

### Comparison with the literature

- **Learned policies stay below an expert with privileged information.** The closest reference
  is Loquercio et al. [7]: a student with noisy depth imitates an expert that knows the point
  cloud, and reaches 100 % up to 5 m/s and 60 % at 10 m/s in a simulated forest. Kulkarni and
  Alexis [8] train PPO on a compressed depth image and fall from 99 % to 71 % success as the
  clutter grows. The pattern here, 78–84 % against 98 % for the local and 100 % for the map
  expert, and falling with density, matches.
- **Pure PPO from images needs a start.** Xing et al. [9] use the same pipeline (expert →
  DAgger → PPO fine-tuning). In their setup, PPO from images alone reaches 0 %, and plain
  fine-tuning first improves and then degrades. Both effects appeared here (`rl_cam`; the
  drops after each restart).
- **A planner with a known map is an upper bound, not a fair competitor.** Song et al. [10]
  show that RL beats trajectory planning + tracking in drone racing once the model is wrong,
  because it optimises the task directly. The comparison here gives the planner the map, and
  the policy only a depth sensor.
- **Training budget:** Swift [11] trains 10⁸ steps in 50 min on a GPU workstation; the RL runs
  here took ~4.5 × 10⁷ steps over ~55 h on two CPU cores. Zhang et al. [12] replace PPO by
  gradients through a differentiable point-mass simulator and report ~10× fewer samples than
  PPO.

### Why the RL work stops here

The four imitation-started runs end at the same level. The remaining levers each need much more
compute or a new architecture:
- a recurrent policy (memory for bars that left the image);
- an asymmetric critic with the bar positions as privileged input [9];
- a critic warm-up before PPO fine-tuning [9];
- a wider or downward-looking sensor, with a new imitation phase;
- differentiable simulation [12].

The runs in this section cost ~55 h of PPO on 2 cores (`rl_il2`–`rl_il5` alone 29 h) plus
~5 h of DAgger.

## Limitations

- Nominal flights only; the disturbance scenarios of A4 (wind, mass, motor lag, combo) were not
  flown.
- RL: one training seed per run, 60 validation + 60 test maps; differences below ~7 points are
  not significant. Depth is ideal (no noise, no missing values) and the policy gets the true
  state; a real system would be worse. Earlier reward variants without the ceiling flew over the
  bars and are not reported.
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
7. A. Loquercio, E. Kaufmann, R. Ranftl, M. Müller, V. Koltun, D. Scaramuzza, "Learning high-speed flight in the wild," *Science Robotics*, vol. 6, no. 59, 2021. [arXiv:2110.05113](https://arxiv.org/abs/2110.05113)
8. M. Kulkarni, K. Alexis, "Reinforcement Learning for Collision-free Flight Exploiting Deep Collision Encoding," *IEEE International Conference on Robotics and Automation (ICRA)*, 2024. [arXiv:2402.03947](https://arxiv.org/abs/2402.03947)
9. J. Xing, A. Romero, L. Bauersfeld, D. Scaramuzza, "Bootstrapping Reinforcement Learning with Imitation for Vision-Based Agile Flight," *Conference on Robot Learning (CoRL)*, 2024. [arXiv:2403.12203](https://arxiv.org/abs/2403.12203)
10. Y. Song, A. Romero, M. Müller, V. Koltun, D. Scaramuzza, "Reaching the limit in autonomous racing: Optimal control versus reinforcement learning," *Science Robotics*, vol. 8, no. 82, eadg1462, 2023. [arXiv:2310.10943](https://arxiv.org/abs/2310.10943)
11. E. Kaufmann, L. Bauersfeld, A. Loquercio, M. Müller, V. Koltun, D. Scaramuzza, "Champion-level drone racing using deep reinforcement learning," *Nature*, vol. 620, pp. 982–987, 2023. [doi:10.1038/s41586-023-06419-4](https://doi.org/10.1038/s41586-023-06419-4)
12. Y. Zhang, Y. Hu, Y. Song, D. Zou, W. Lin, "Learning vision-based agile flight via differentiable physics," *Nature Machine Intelligence*, vol. 7, no. 6, pp. 954–966, 2025. [arXiv:2407.10648](https://arxiv.org/abs/2407.10648)
