# Autonomy – gate racing without a given path

Part of [dronelab](../../README.md). Question: **how does the drone get through a gate course
fastest and most reliably when no reference path is given?** A classical planner + controller
and a learned PPO policy fly the same unseen gate courses, nominal and under disturbances.

## Task

| | |
|---|---|
| Course | 4–5 gates with a 0.5 × 0.5 m opening in a slalom (spacing 1.2–1.8 m, random side offset and height) |
| Flight | start at rest, pass all gates in order; lap time = passing the last gate |
| Crash | centre of mass closer than the drone radius (6 cm) to a gate frame, ground contact or tipping over |
| World | `real`: aerodynamics + 20 ms motor lag (see the [control README](../control/README.md)) |
| Gates | positions known exactly (except in the map-error test) |
| Seeds | validation 100–139 (selection), PPO training 11 000+, test 1000–1019 |
| Selection | per candidate the fastest median lap time with ≥ 95 % success on validation |

## The candidates

Two approaches, the second in four variants:

| Name in plots | What it is | Sees | Trained / tuned on |
|---|---|---|---|
| **Planner + INDI** / **Planner + LQI** (A1) | spline through the gate centres with a curvature-limited speed profile v ≤ √(a/κ); a tuned controller from the control subproject follows it | the whole course | acceleration budget a swept 0.3–0.8 g |
| **PPO** (A2) | neural policy (MLP 128 × 128) that outputs thrust + body rates directly | the next two gates, own state | nominal courses, 2 M steps |
| **PPO, noisy gates** | as PPO | the gates shifted by 3 cm noise per episode | nominal courses, 2 M steps |
| **PPO, rnd dist** | as PPO | as PPO | random mass (×0.8–1.3), wind (0–0.09 N), motor lag (20–60 ms), 2 M steps |
| **PPO, rnd dist + history** | as PPO | + its last 4 velocities and actions, so it can infer a disturbance | as rnd dist, 6 M steps |

An MPPI with a gate-progress cost [1] (A3) was dropped: in the control subproject MPPI needed
~250 times the compute of LQI for no clear gain.

**PPO setup** (`src/dronelab/autonomy/gate_env.py`, config `configs/a2.yaml`):

| | |
|---|---|
| Observation | 4 corners of the next two gates relative to the drone, velocity, attitude, body rates, height, last action (41 values; 69 with history) |
| Action | collective thrust + body rates, through the tuned PID rate loop |
| Reward per step | 10 × progress towards the next gate centre [1], +5 per gate, −20 on a crash, small penalties on body rates and action changes |
| Training | SB3 PPO, `target_kl` 0.02; a checkpoint every 100 k steps is flown on the 40 validation courses |

Behind the last gate the policy sees a virtual gate 1.5 m further on; with the last gate
repeated instead, it learned to stop 0.35 m in front of it.

## Selection on the validation courses

| Candidate | Selected | Success | Median lap time |
|---|---|---:|---:|
| Planner + INDI | 0.6 g | 100 % | 3.73 s |
| Planner + LQI | 0.6 g | 100 % | 3.75 s |
| PPO | seed 1 at 1.8 M steps | 98 % | 3.57 s |
| PPO, noisy gates | 2.0 M | 100 % | 4.02 s |
| PPO, rnd dist | 2.0 M | 12 % | 4.95 s |
| PPO, rnd dist + history | 5.7 M | 100 % | 3.29 s |

- **The planner budget sits close to the edge:** at 0.7 g the success drops to 50–68 %
  ([sweep](results/a1_sweep.md)).
- **PPO keeps getting faster after it has learned to pass:** success reaches 90–98 % after
  ~0.9 M steps, the lap time falls until 2 M steps. The training reward does not show this,
  because progress + gate bonus sum to the same value for a slow and a fast lap.
- **Random disturbances need the history.** Without it the policy cannot tell a windy episode
  from a calm one and stays near 0 % up to 1.5 M steps. With it, it reaches 100 % and, trained
  to 6 M steps, becomes the fastest candidate.

![validation success and lap time over training](results/rl/a2/race_over_steps.png)

## Results on the test courses (A4)

20 test courses × 10 conditions. Gate map error: the controller gets every gate shifted by
N(0, x²) per axis, collisions use the real gates.

![success and lap time per condition](results/a4/success_heatmap.png)

Paired lap-time differences on the nominal courses both flew (Wilcoxon, Holm-corrected):

| Comparison | Courses | Median difference | p (Holm) |
|---|---:|---:|---:|
| PPO − Planner + INDI | 18 | −0.17 s | 0.26 |
| PPO, noisy gates − PPO | 18 | +0.39 s | < 0.001 |
| PPO, rnd dist + history − Planner + INDI | 18 | −0.55 s | 0.04 |
| PPO, rnd dist + history − PPO | 17 | −0.32 s | < 0.001 |

All candidates on test course 1000, started together (3-D, top and side view, speed along the
course; legend: lap time):

![all candidates on one test course, started together](results/a4/race.gif)

What we found:

- **Nominal, plain PPO is not significantly faster than the planner** (−0.17 s, p = 0.26) and
  fails 2 of 20 courses (gate-frame hits), the planners none. It keeps more speed through the
  slalom turns but is slower on the open stretch at the end (speed panel of the animation).
- **The planner + controller is more robust to force disturbances.** Under wind, mass and the
  combination plain PPO drops to 30–80 %, Planner + INDI stays at 60–100 %. The policy has no
  integral state; INDI measures the missing force, LQI integrates it. A steady offset of a few
  centimetres is enough to hit a frame.
- **PPO is more robust to motor lag.** At 100 ms every planner flight tips over (the plan at
  0.6 g is too aggressive for slow motors; a lower budget would likely save it, not tested),
  the noisy-gate policy finishes 75 %.
- **Noisy-gate training trades speed for robustness** to map errors and motor lag: 0.39 s
  slower on every course, but 60 % with a 10 cm map error (plain PPO 40 %).
- **Random disturbances + history, trained longer, give the fastest and the most robust
  policy:** 0.55 s faster than Planner + INDI (the only significant PPO-vs-planner difference)
  and 95 % with extra mass, gusts and 50 ms motor lag. It stays below the planners only under
  wind and 100 ms motor lag.
- **Cost:** the planner needs ~10 ms per course and 0.3–0.5 ms per control step. PPO needs
  4 CPU-h of training per 2 M steps (13.8 CPU-h for the 6 M-step run) and 2 ms per step (SB3
  `predict`, not optimised).

## Limitations

- 20 test courses per condition, one course family; the two PPO seeds differ by 0.26 s in their
  best lap time, so differences of 0.1–0.2 s are within the seed spread.
- The PPO variants have one seed each and unequal budgets (2 M vs. 6 M steps); the 6 M result
  suggests the others would gain from longer training too (not tested).
- Planner budget and PPO checkpoint were chosen on nominal validation flights only, which
  favours fast over robust choices.
- The map-error test shifts the gate centres only, not their orientation. The policies observe
  the exact drone state.

```bash
python projects/autonomy/scripts/a1_sweep.py --processes 2              # A1 budget sweep
python projects/control/scripts/train_rl.py --config projects/autonomy/configs/a2.yaml --stage ablation
python projects/autonomy/scripts/eval_a2_checkpoints.py --runs a2_s0 a2_s1 a2noise_s0 a2dr_s0 a2drhist_s0
python projects/autonomy/scripts/a4_benchmark.py --processes 2          # results/a4.csv (~1 h)
python projects/autonomy/scripts/a4_analyze.py                          # results/a4/ (figures, GIF, report.md)
```

## References

1. F. Zhao, X. Guan, S. Li, "Rethinking Reference Trajectories in Agile Drone Racing: A Unified Reference-Free Model-Based Controller via MPPI," arXiv preprint, 2025. [arXiv:2509.14726](https://arxiv.org/abs/2509.14726)
