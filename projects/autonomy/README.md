# Autonomy – gate racing without a given path

Part of [dronelab](../../README.md). Question: **how does the drone get through a gate course
fastest and most reliably when no reference path is given, and what does each approach cost in
computing time?** Two approaches fly the same courses: a classical planner that draws a path
through the gates and lets a tuned controller from the [control subproject](../control/README.md)
follow it (A1), and a PPO policy that sees only the next gates and flies by itself (A2). A4
compares them on unseen test courses under disturbances. A3, an MPPI with a gate-progress cost
[1], was dropped: in R4 MPPI needed ~250 times the compute of LQI for no clear gain.

## Task and protocol

- **Courses:** family `gates` of the course generator, 4–5 gates with a 0.5 × 0.5 m opening, a
  slalom of random spacing (1.2–1.8 m), side and height; the geometry of the 1 m/s course.
  Seeds: tuning / A1 budget 100–139 (validation), A2 training 11 000+, test 1000–1019.
- **Flight:** start at rest at the course start, pass all gates in order. Touching a gate frame
  (centre of mass closer than the drone radius of 6 cm to a frame bar), the ground or tilting
  over is a crash. Lap time = time of passing the last gate. Time limit = course duration at
  1 m/s (9.6–15 s). Gate positions are known exactly (the vision subproject will replace them by
  detected ones).
- **World:** `real` (aerodynamics + 20 ms motor lag), see the control README.
- **Selection rule** (A1 budget and A2 checkpoint, both on the 40 validation courses): the
  fastest median lap time with ≥ 95 % success, otherwise the highest success.
- **A4:** 20 test courses × 10 conditions: nominal, mass +20 %, wind 0.06 N, gusts 0.02 N,
  motor lag 50 / 100 ms, sensor noise `mid`, `combo_mid`, and a map error (`gate_noise_x`: the
  controller gets every gate moved by N(0, x²) per axis, collisions use the real gates). Paired
  comparisons: Wilcoxon signed-rank test on the courses both flew successfully, Holm-corrected.

```bash
python projects/autonomy/scripts/a1_sweep.py --processes 2              # A1 budget sweep
python projects/control/scripts/train_rl.py --config projects/autonomy/configs/a2.yaml --stage ablation
python projects/autonomy/scripts/eval_a2_checkpoints.py --runs a2_s0 a2_s1 a2noise_s0 a2dr_s0 a2drhist_s0
python projects/autonomy/scripts/a4_benchmark.py --processes 2          # results/a4.csv (~1 h)
python projects/autonomy/scripts/a4_analyze.py                          # results/a4/
```

## A1 – spline + curvature-limited speed + tuned controller

`src/dronelab/autonomy/planner.py`. The course spline through the gate centres is kept; its
speed profile is replaced by v(s) ≤ √(a / κ) with a forward / backward pass that spends the rest
of the budget on tangential acceleration (friction circle). The only parameter is the budget
a = acc_frac · g, swept from 0.3 to 0.8 g. INDI and LQI fly with their tuned gains.

Selected on validation: 0.6 g for INDI (3.73 s, 100 %) and LQI (3.75 s, 100 %). Above the
budget the success drops quickly (0.7 g: 50–68 %), so the selected plans sit close to the edge.

## A2 – PPO through the gates

`src/dronelab/autonomy/gate_env.py`, `gate_policy.py`, config `configs/a2.yaml`. Same setup as
the PPO tracking controller R3 (SB3 PPO, MLP 128 × 128, action = collective thrust + body rates
through the tuned PID rate loop, `target_kl` 0.02 against the late collapse seen in R3).

- **Observation (41 values, body frame):** the 4 opening corners of the next two gates relative
  to the drone, velocity, attitude, body rates, height, last action. Behind the last gate a
  virtual gate 1.5 m further on: with the last gate repeated instead, the policy learned to stop
  0.35 m in front of it ("the gate after next is right here").
- **Reward per step:** 10 × progress towards the centre of the next gate [1, Eq. 6–7], +5 per
  gate, −20 and episode end on a crash, −0.002 |ω|² − 0.05 |Δa|. The episode ends after the
  last gate or at the time limit.
- **Runs:** two seeds with exact gates and one ablation with gate noise (`a2noise`: the observed
  gate centres move per episode by N(0, 3 cm²) per axis, collisions use the real gates),
  2 M steps each, 2.1 h (4.1 CPU-h) per run. Every 100 k steps a checkpoint was flown on the 40
  validation courses.
- **Disturbance ablations (one seed each, 2 M steps):** `a2dr` trains with domain randomisation
  (per episode: mass × 0.8–1.3, wind 0–0.09 N in a random direction, motor lag 20–60 ms);
  `a2drhist` adds the body velocity and action of the last 4 control steps to the observation
  (69 values), so the policy can infer the disturbance from how the drone answered its commands.
  Checkpoints are still selected on the nominal validation courses, as for the other runs.

![validation race score over training](results/rl/a2/race_over_steps.png)

![training reward over steps](results/rl/a2/reward_over_steps.png)

- Success reaches 90–98 % after 0.8–0.9 M steps; the lap time keeps falling up to 2 M steps
  (seed 1: 4.9 s at 1 M, 3.57 s at 1.8 M, 3.45 s at 2 M but with 92 %). Between checkpoints
  the success scatters by ±5–10 points, so the checkpoint is chosen on validation as in R3.
- **The training reward stops rising at ~0.9 M steps although the policy keeps getting
  faster.** The undiscounted sum of progress and gate bonuses is the same for a slow and a fast
  lap (course length × 10 + 5 per gate); speed only pays through the discount factor. The
  reward curve therefore only shows *whether* the policy gets through, not how fast.
- The two seeds differ by 0.26 s in their best lap time, more than the gap to A1; two seeds give
  only a rough idea of the seed spread.
- **Domain randomisation without history does not learn the task in 2 M steps.** `a2dr` stays
  at 0 % validation success up to 1.5 M steps and reaches 12 % at 2 M (still rising). With the
  history, `a2drhist` reaches 100 % at 1.7 M steps, but slower (4.8–5.0 s). Without history the
  policy cannot tell a wind-free episode from a windy one and has to find one action for all;
  with it, the disturbance becomes observable. We did not train `a2dr` longer.
- **`a2drhist` keeps getting faster after 2 M steps.** Its reward had not levelled off, so we
  continued the run to 6 M steps (same seed, from the 2 M checkpoint): validation lap time
  4.79 s at 2 M, 3.3 s from 5.5 M on, at 98–100 % success.
- Selected: `ppo_gates` = seed 1 at 1.8 M steps (98 %, 3.57 s); `ppo_gates_a2noise` = 2.0 M
  steps (100 %, 4.02 s); `ppo_gates_a2dr` = 2.0 M (12 %, 4.95 s, not converged);
  `ppo_gates_a2drhist` = 5.7 M (100 %, 3.29 s).

On the validation courses the best A2 checkpoints lie slightly left of the planner trade-off curve
(faster at the same success), most others and the gate-noise policy to the right (slower):

![lap time vs. success, validation](results/a4/tradeoff_validation.png)

## A4 – comparison on the test courses

In the plots and tables, **Planner** = A1 (spline + curvature-limited speed) and **PPO** = A2;
*rnd dist* = trained with random disturbances (`a2dr`), *+ history* = also sees its last 4
steps (`a2drhist`), *noisy gates* = trained with gate noise (`a2noise`). Success / median lap
time of the successful flights [s], 20 test courses per cell (`results/a4/report.md`):

| scenario | Planner + INDI | Planner + LQI | PPO | PPO, noisy gates | PPO, rnd dist | PPO, rnd dist + history |
|---|---:|---:|---:|---:|---:|---:|
| nominal | 100 % / 3.75 | 100 % / 3.84 | 90 % / 3.26 | 100 % / 3.88 | 5 % / 3.50 | 90 % / **3.01** |
| mass +20 % | **100 %** / 3.74 | 65 % / 3.86 | 80 % / 3.77 | 80 % / 3.98 | 15 % / 6.58 | 95 % / 3.17 |
| wind 0.06 N | 80 % / 3.72 | 95 % / 3.84 | 35 % / 3.40 | 10 % / 3.90 | 0 % | 75 % / 3.13 |
| gusts 0.02 N | 90 % / 3.75 | 95 % / 3.85 | 75 % / 3.54 | 75 % / 3.91 | 15 % / 6.06 | 95 % / 3.09 |
| motor lag 50 ms | 80 % / 3.72 | 45 % / 3.75 | 80 % / 3.31 | 95 % / 3.82 | 10 % / 4.58 | 95 % / 3.07 |
| motor lag 100 ms | 0 % | 0 % | 15 % / 4.07 | **75 %** / 4.36 | 15 % / 6.06 | 20 % / 3.18 |
| sensor noise mid | 100 % / 3.75 | 100 % / 3.84 | 90 % / 3.27 | 100 % / 3.89 | 5 % / 3.54 | 90 % / 3.01 |
| combo_mid | 60 % / 3.37 | 70 % / 3.68 | 30 % / 3.54 | 10 % / 4.37 | 10 % / 4.29 | 55 % / 3.26 |
| map error 3 cm | 95 % / 3.78 | 100 % / 3.85 | 90 % / 3.26 | 100 % / 3.87 | 10 % / 4.90 | 90 % / 3.01 |
| map error 10 cm | 30 % / 3.18 | 75 % / 3.78 | 40 % / 3.27 | 60 % / 3.96 | 5 % / 3.81 | 50 % / 3.02 |

Lap times of cells with low success are medians over the few courses that were flown and are
not comparable between columns (easier courses survive).

![success per scenario](results/a4/success_heatmap.png)

![success and lap time per scenario](results/a4/scenarios.png)

![flown paths on one test course](results/a4/paths.png)

![speed along the course](results/a4/speed.png)

![paired lap-time differences](results/a4/paired.png)

![clearance to the gate frame](results/a4/clearance.png)

| candidate | offline | online [ms / step] |
|---|---|---:|
| Planner + INDI | planning ~10 ms per course | 0.48 |
| Planner + LQI | planning ~10 ms per course | 0.29 |
| PPO | training 4.1 CPU-h per run (3 runs: 12.4 CPU-h) | 2.02 |
| PPO, noisy gates | training 4.2 CPU-h | 2.31 |
| PPO, rnd dist | training 3.8 CPU-h | 1.85 |
| PPO, rnd dist + history | training 13.8 CPU-h (6 M steps) | 2.17 |

Offline for the planner without the budget sweep (240 validation flights per controller);
online = controller only, on one core of the i5-7300U.

What we found:

- **Without disturbances PPO is not significantly faster than the planner.** On the 18 test
  courses both flew, `ppo_gates` is 0.17 s faster than Planner + INDI in the median (13 / 18
  courses, p = 0.18, p_Holm 0.26) and 0.19 s faster than Planner + LQI (p_Holm 0.26). It fails
  2 of 20 courses (both gate-frame hits), the planners none; on validation it had 98 %. The
  policy keeps more speed through the slalom turns than the planned profile, but is slower on
  the open stretch between the last gates (speed and path plots of course 1000).
- **The planner + controller is more robust to force disturbances.** Under wind, gusts, extra
  mass and `combo_mid` PPO drops to 30–80 % (exact gates) and 10–80 % (noisy-gate training),
  Planner + INDI to 60–100 %. The policy has no integral state or disturbance estimate; INDI
  measures the missing force online, LQI integrates it. Most PPO failures are gate-frame hits,
  i.e. a steady offset of a few centimetres is enough.
- **PPO is more robust to motor lag.** At 100 ms all planner flights tip over (they track a plan
  at 0.6 g that the slow motors cannot follow), while the noisy-gate policy finishes 75 % and
  the exact-gate policy 15 %. Like PPO in R3, the policy never assumed a motor model; the
  noisy-gate policy also flies more slowly. The planner budget was not re-chosen per scenario,
  so a lower budget would likely save it here as well (not tested).
- **Noisy-gate training trades speed for robustness to noisy gates and motor lag, but not to
  wind.** It is 0.39 s slower than the exact-gate policy on every course (18 / 18, p_Holm
  < 0.001) and 0.22 s slower than Planner + INDI (p_Holm 0.05); with a 10 cm map error it
  finishes 60 % (exact-gate policy 40 %, Planner + INDI 30 %, Planner + LQI 75 %). Under wind it
  is the worst candidate.
- **Random disturbances with history, trained for 6 M steps, give the fastest and the most
  robust policy.** Nominally `a2drhist` is 0.55 s faster than Planner + INDI (14 / 18 courses,
  p_Holm 0.04, the only significant PPO-vs-planner difference) and 0.32 s faster than PPO
  (16 / 17, p_Holm < 0.001), but like PPO it fails 2 of 20 courses. It finishes 95 % with extra
  mass, gusts and 50 ms motor lag and 75 % / 55 % under wind / `combo_mid` (exact-gate PPO:
  35 % / 30 %), staying below the planners only under wind (80 / 95 %) and 100 ms lag (20 %
  vs. 75 % for the noisy-gate policy). At 2 M steps the same run was ~1 s per lap slower
  (95 % / 4.25 s nominal), so the longer training made it faster without losing robustness.
  `a2dr` (random disturbances without history) fails almost everywhere, mostly on the gate
  frames, in line with its validation score.
- **Clearance:** the planners cross the gates 13.7 / 17.4 cm (INDI / LQI) from the edge, PPO
  15 / 16 cm in the median. A 10 cm map error is therefore enough to make Planner + INDI hit the
  frame on 70 % of the courses: the plan goes through the wrong centre and INDI follows it
  accurately. LQI (75 %) suffers less; we did not analyse why.
- **Cost:** the planner needs ~10 ms per course and 0.3–0.5 ms per step. PPO needs 4 CPU-h of
  training per 2 M-step run (12 CPU-h for the three runs, plus 0.5 h of checkpoint evaluation;
  `a2drhist` 13.8 CPU-h for 6 M steps) and 2 ms per step online (SB3 `predict`, not optimised).

## Limitations

- 20 test courses per cell and one course family; A2 differences of 0.1–0.2 s are within the
  spread of two training seeds. A1's budget and A2's checkpoint were chosen on nominal
  validation flights only.
- The ablations (gate noise, DR, DR + history) have one seed each; `a2dr` did not converge in
  2 M steps and was not trained longer, so its result says "harder to learn", not "useless".
  The DR runs were selected on nominal validation flights, which favours fast over robust
  checkpoints.
- The map-error test moves the gate centres only, not their orientation.
- A2 and the other ablations run 2 M steps, `a2drhist` 6 M: the comparison between the PPO
  variants is not at equal training budget. Its 6 M result suggests that the others would also
  gain from longer training (not tested).
- The policy observes the exact drone state. State estimation and gate detection follow in
  later subprojects.

## References

1. F. Zhao, X. Guan, S. Li, "Rethinking Reference Trajectories in Agile Drone Racing: A Unified Reference-Free Model-Based Controller via MPPI," arXiv preprint, 2025. [arXiv:2509.14726](https://arxiv.org/abs/2509.14726)
