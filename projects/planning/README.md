# Planning – flying through a 3-D bar forest, with and without a map

Part of [dronelab](../../README.md). Question: **how close does a learned policy get to a planner
that knows the map, when it only has a depth camera?** First, classical planners with the full
map set the reference (P1–P4). Then a PPO policy flies the same forests without a map (P5):
pure PPO fails; imitation from a local expert + PPO reaches ~80 %, against 100 % for the planner.

## Task and protocol

- **Arena (P1, `src/dronelab/planning/forest.py`):** flight space x, y ∈ ±4 m, z 0–3 m.
  Obstacles are straight bars of radius 5–15 cm: vertical bars over the full height and as many
  horizontal bars (1–4 m long, along x or y, at 0.5–2.5 m height). Three densities: `sparse` /
  `mid` / `dense` = 20 / 40 / 60 bars of each kind, i.e. 13 / 23 / 33 % of the flight space
  (z 0.3–2.7 m) blocked once inflated by drone radius + 10 cm. Bars only in |x| ≤ 3 m; start
  at x = −3.5 m, goal at x = +3.5 m, both at random side offset (±2 m) and height (0.7–2.3 m).
  Every map is checked to be solvable (A* finds a path, else resampled).
- **Seeds:** validation 40000–40019, test 41000–41019, per density; bars, start and goal depend
  only on (seed, density), so all methods fly the same maps.
- **Flight:** start at rest, fly through the goal, a frameless 0.5 × 0.5 m window perpendicular
  to x. Time to goal = time of crossing the window. Crossing the goal plane outside the window,
  coming closer than the drone radius (6 cm) to a bar, hitting the ground or tilting over is a
  failure. World `real` (aerodynamics + 20 ms motor lag), nominal only.

## Planner baseline with the known map (P2–P4)

The drone plans once before take-off and flies the plan with LQI or INDI from the
[control subproject](../control/README.md) (not re-tuned on the maps).
- **Front ends:** A\* [1] on a 0.1 m voxel grid or RRT\* [2] against the exact bars, both
  followed by a line-of-sight shortcut [5].
- **Back ends:** a cubic spline with a curvature-limited speed profile (as in A1), or minimum
  snap [3] with length-proportional or optimised segment times [4].
- **Selection:** per candidate the fastest acceleration budget (0.4–0.8 g) with ≥ 95 % success
  on the validation maps; then the 60 test maps.

| Candidate (test maps) | goal reached | time to goal |
|---|---:|---:|
| A\* + spline + LQI | **100 %** | 2.79 s |
| RRT\* + spline + LQI | 93 % | **2.46 s** |
| A\* + min-snap (optimised times) + LQI | 98 % | 2.77 s |
| A\* + min-snap (length-proportional times) + LQI | 97 % | 5.39 s |

- **The shortest path is not the fastest flight.** RRT\* paths are slightly longer than A\*'s
  but have fewer turns and are flown 0.25–0.33 s faster; per map, the time difference follows
  the turning (Spearman ρ = 0.86), not the length (ρ = 0.18).
- **Faster plans fail more often**, through tracking errors at high acceleration budgets, not
  through invalid plans.
- **Minimum snap is only as good as its time allocation:** with length-proportional times it is
  twice as slow as the spline; with optimised times about equal.

All 12 candidates, statistics (paired Wilcoxon, Holm), planning times and figures:
[`results/p/report.md`](results/p/report.md).

![3-D view of a dense test map with the planned trajectories](results/p/forest_3d_dense_41001.png)

```bash
python projects/planning/scripts/p_plan.py --processes 2                  # results/plans.json (~40 min)
python projects/planning/scripts/p_flights.py --stage sweep --processes 2 # validation (~45 min)
python projects/planning/scripts/p_flights.py --stage bench --processes 2 # test (~12 min)
python projects/planning/scripts/p_analyze.py                             # results/p/
```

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

![the selected policy on one test map per density, with the planner flight, in 3-D and from above](results/rl/rl_forest_3d.png)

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

The best run of each step (figure below, selected checkpoint on the validation maps):
- **Pure PPO** (`rl_cam`) misses the window in 29 of 60 flights and hits a bar in 25; only 12 %
  of the hit bars were unseen 0.5 s before, so it saw the bars and still flew into them.
- **Imitation start** (`rl_il2`) turns this into 52 of 60; the 8 failures are all bar hits.
- **Refinement** (`rl_il5`) adds one flight (53 of 60). Of its 7 bar hits, 29 % were unseen
  0.25 s before but only 14 % 0.5 s before: the bar was seen and then left the image, mostly
  below the drone.

![crash diagnosis: pure PPO, imitation start, refinement](results/rl/crash_diagnosis.png)

### Comparison with the literature

- **Learned policies stay below an expert with privileged information.** The closest reference
  is Loquercio et al. [6]: a student with noisy depth imitates an expert that knows the point
  cloud, and reaches 100 % up to 5 m/s and 60 % at 10 m/s in a simulated forest. Kulkarni and
  Alexis [7] train PPO on a compressed depth image and fall from 99 % to 71 % success as the
  clutter grows. The pattern here, 78–84 % against 98 % for the local and 100 % for the map
  expert, and falling with density, matches.
- **Pure PPO from images needs a start.** Xing et al. [8] use the same pipeline (expert →
  DAgger → PPO fine-tuning). In their setup, PPO from images alone reaches 0 %, and plain
  fine-tuning first improves and then degrades. Both effects appeared here (`rl_cam`; the
  drops after each restart).
- **A planner with a known map is an upper bound, not a fair competitor.** Song et al. [9]
  show that RL beats trajectory planning + tracking in drone racing once the model is wrong,
  because it optimises the task directly. The comparison here gives the planner the map, and
  the policy only a depth sensor.
- **Training budget:** Swift [10] trains 10⁸ steps in 50 min on a GPU workstation; the RL runs
  here took ~4.5 × 10⁷ steps over ~55 h on two CPU cores. Zhang et al. [11] replace PPO by
  gradients through a differentiable point-mass simulator and report ~10× fewer samples than
  PPO.

### Why the RL work stops here

The four imitation-started runs end at the same level. The remaining levers each need much more
compute or a new architecture:
- a recurrent policy (memory for bars that left the image);
- an asymmetric critic with the bar positions as privileged input [8];
- a critic warm-up before PPO fine-tuning [8];
- a wider or downward-looking sensor, with a new imitation phase;
- differentiable simulation [11].

The runs in this section cost ~55 h of PPO on 2 cores (`rl_il2`–`rl_il5` alone 29 h) plus
~5 h of DAgger.

## Limitations

- Nominal flights only; the disturbance scenarios of A4 (wind, mass, motor lag, combo) were not
  flown.
- RL: one training seed per run, 60 validation + 60 test maps; differences below ~7 points are
  not significant. Depth is ideal (no noise, no missing values) and the policy gets the true
  state; a real system would be worse. Earlier reward variants without the ceiling flew over the
  bars and are not reported.
- One map family with straight bars, 20 test maps per density; most maps have an almost straight
  solution (paths 2–7 % longer than the straight line).
- Planners: pure Python / numpy (planning times only comparable with each other), RRT\* flights
  with one seed, INDI and LQI not re-tuned on the maps; details in
  [`results/p/report.md`](results/p/report.md).

## References

1. P. E. Hart, N. J. Nilsson, B. Raphael, "A Formal Basis for the Heuristic Determination of Minimum Cost Paths," *IEEE Transactions on Systems Science and Cybernetics*, vol. 4, no. 2, pp. 100–107, 1968. (not yet checked against the PDF)
2. S. Karaman, E. Frazzoli, "Sampling-based algorithms for optimal motion planning," *The International Journal of Robotics Research*, vol. 30, no. 7, pp. 846–894, 2011. (not yet checked against the PDF)
3. D. Mellinger, V. Kumar, "Minimum snap trajectory generation and control for quadrotors," *IEEE International Conference on Robotics and Automation (ICRA)*, 2011, pp. 2520–2525. (not yet checked against the PDF)
4. C. Richter, A. Bry, N. Roy, "Polynomial Trajectory Planning for Aggressive Quadrotor Flight in Dense Indoor Environments," *Robotics Research (ISRR 2013)*, Springer Tracts in Advanced Robotics, vol. 114, pp. 649–666, 2016. (not yet checked against the PDF)
5. V. Chiciudean, F. Oniga, "Pathfinding in a 3D Grid for UAV Navigation," *IEEE International Conference on Intelligent Computer Communication and Processing (ICCP)*, 2022.
6. A. Loquercio, E. Kaufmann, R. Ranftl, M. Müller, V. Koltun, D. Scaramuzza, "Learning high-speed flight in the wild," *Science Robotics*, vol. 6, no. 59, 2021. [arXiv:2110.05113](https://arxiv.org/abs/2110.05113)
7. M. Kulkarni, K. Alexis, "Reinforcement Learning for Collision-free Flight Exploiting Deep Collision Encoding," *IEEE International Conference on Robotics and Automation (ICRA)*, 2024. [arXiv:2402.03947](https://arxiv.org/abs/2402.03947)
8. J. Xing, A. Romero, L. Bauersfeld, D. Scaramuzza, "Bootstrapping Reinforcement Learning with Imitation for Vision-Based Agile Flight," *Conference on Robot Learning (CoRL)*, 2024. [arXiv:2403.12203](https://arxiv.org/abs/2403.12203)
9. Y. Song, A. Romero, M. Müller, V. Koltun, D. Scaramuzza, "Reaching the limit in autonomous racing: Optimal control versus reinforcement learning," *Science Robotics*, vol. 8, no. 82, eadg1462, 2023. [arXiv:2310.10943](https://arxiv.org/abs/2310.10943)
10. E. Kaufmann, L. Bauersfeld, A. Loquercio, M. Müller, V. Koltun, D. Scaramuzza, "Champion-level drone racing using deep reinforcement learning," *Nature*, vol. 620, pp. 982–987, 2023. [doi:10.1038/s41586-023-06419-4](https://doi.org/10.1038/s41586-023-06419-4)
11. Y. Zhang, Y. Hu, Y. Song, D. Zou, W. Lin, "Learning vision-based agile flight via differentiable physics," *Nature Machine Intelligence*, vol. 7, no. 6, pp. 954–966, 2025. [arXiv:2407.10648](https://arxiv.org/abs/2407.10648)
