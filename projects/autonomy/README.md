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
python projects/autonomy/scripts/a1_sweep.py --processes 2              # A1 / A1+ budget sweep
python projects/control/scripts/train_rl.py --config projects/autonomy/configs/a2.yaml --stage ablation
python projects/autonomy/scripts/eval_a2_checkpoints.py --runs a2_s0 a2_s1 a2noise_s0 a2dr_s0 a2drhist_s0
python projects/autonomy/scripts/a4_benchmark.py --processes 2          # results/a4.csv (~1 h)
python projects/autonomy/scripts/a4_analyze.py                          # results/a4/
```

## A1 – spline + curvature-limited speed + tuned controller

`src/dronelab/autonomy/planner.py`. The course spline through the gate centres is kept; its
speed profile is replaced by v(s) ≤ √(a / κ) with a forward / backward pass that spends the rest
of the budget on tangential acceleration (friction circle). The only parameter is the budget
a = acc_frac · g, swept from 0.3 to 0.8 g. **A1+** also moves the crossing point inside every
opening (lateral and vertical, keeping 5 cm + drone radius to the frame; Powell search on the
lap time of the profile). INDI and LQI fly with their tuned gains.

Selected on validation: A1 0.6 g for INDI (3.73 s, 100 %) and LQI (3.75 s, 100 %); A1+ 0.5 g for
INDI (3.67 s, 98 %). Above the budget the success drops quickly (0.7 g: 50–68 %), so the
selected plans sit close to the edge. LQI cannot use A1+ (best 4.14 s at 0.4 g): the shorter
path through the opening corners leaves it too little room for its tracking error.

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
- Selected: `ppo_gates` = seed 1 at 1.8 M steps (98 %, 3.57 s); `ppo_gates_a2noise` = 2.0 M
  steps (100 %, 4.02 s); `ppo_gates_a2dr` = 2.0 M (12 %, 4.95 s, not converged);
  `ppo_gates_a2drhist` = 2.0 M (98 %, 4.79 s).

On the validation courses the best A2 checkpoints lie slightly left of the A1 trade-off curve
(faster at the same success), most others and the gate-noise policy to the right (slower):

![lap time vs. success, validation](results/a4/tradeoff_validation.png)

## A4 – comparison on the test courses

Success / median lap time of the successful flights [s], 20 test courses per cell
(`results/a4/report.md`):

| scenario | A1 + INDI | A1 + LQI | A1+ + INDI | A2 (PPO) | A2, gate-noise training | A2, DR | A2, DR + history |
|---|---:|---:|---:|---:|---:|---:|---:|
| nominal | 100 % / 3.75 | 100 % / 3.84 | 100 % / 3.65 | 90 % / 3.26 | 100 % / 3.88 | 5 % / 3.50 | 95 % / 4.25 |
| mass +20 % | 100 % / 3.74 | 65 % / 3.86 | 100 % / 3.64 | 80 % / 3.77 | 80 % / 3.98 | 15 % / 6.58 | **100 %** / 4.69 |
| wind 0.06 N | 80 % / 3.72 | 95 % / 3.84 | 100 % / 3.65 | 35 % / 3.40 | 10 % / 3.90 | 0 % | 55 % / 4.30 |
| gusts 0.02 N | 90 % / 3.75 | 95 % / 3.85 | 100 % / 3.65 | 75 % / 3.54 | 75 % / 3.91 | 15 % / 6.06 | 85 % / 4.45 |
| motor lag 50 ms | 80 % / 3.72 | 45 % / 3.75 | 20 % / 3.05 | 80 % / 3.31 | 95 % / 3.82 | 10 % / 4.58 | **100 %** / 4.32 |
| motor lag 100 ms | 0 % | 0 % | 0 % | 15 % / 4.07 | **75 %** / 4.36 | 15 % / 6.06 | 45 % / 3.89 |
| sensor noise mid | 100 % / 3.75 | 100 % / 3.84 | 100 % / 3.65 | 90 % / 3.27 | 100 % / 3.89 | 5 % / 3.54 | 90 % / 4.32 |
| combo_mid | 60 % / 3.37 | 70 % / 3.68 | 100 % / 3.65 | 30 % / 3.54 | 10 % / 4.37 | 10 % / 4.29 | 50 % / 4.35 |
| map error 3 cm | 95 % / 3.78 | 100 % / 3.85 | – | 90 % / 3.26 | 100 % / 3.87 | 10 % / 4.90 | 95 % / 4.24 |
| map error 10 cm | 30 % / 3.18 | 75 % / 3.78 | – | 40 % / 3.27 | 60 % / 3.96 | 5 % / 3.81 | 50 % / 4.47 |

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
| A1 + INDI | planning 9.5 ms per course | 0.48 |
| A1 + LQI | planning 10.5 ms per course | 0.29 |
| A1+ + INDI | planning 3.6 s per course | 0.46 |
| A2 (PPO) | training 4.1 CPU-h per run (3 runs: 12.4 CPU-h) | 2.02 |
| A2, gate-noise training | training 4.2 CPU-h | 2.31 |
| A2, DR training | training 3.8 CPU-h | 1.85 |
| A2, DR + history | training 4.2 CPU-h | 2.16 |

Offline for A1 without the budget sweep (240 validation flights per controller and variant);
online = controller only, on one core of the i5-7300U.

What we found:

- **Without disturbances A2 is not significantly faster than the planner.** On the 18 test
  courses both flew, `ppo_gates` is 0.17 s faster than A1 + INDI in the median (13 / 18 courses,
  p = 0.18, Holm 0.39) and 0.07 s faster than A1+ (p_Holm 0.44). It fails 2 of 20 courses
  (both gate-frame hits), the planners none; on validation it had 98 %. The policy keeps more
  speed through the slalom turns than the planned profile, but is slower on the open stretch
  between the last gates (speed and path plots of course 1000).
- **The planner + controller is more robust to force disturbances.** Under wind, gusts, extra
  mass and `combo_mid` A2 drops to 30–80 % (exact gates) and 10–80 % (gate-noise training),
  A1 + INDI to 60–100 %, A1+ + INDI stays at 100 %. The policy has no integral state or
  disturbance estimate; INDI measures the missing force online, LQI integrates it. Most A2
  failures are gate-frame hits, i.e. a steady offset of a few centimetres is enough.
- **A2 is more robust to motor lag.** At 100 ms all planner flights tip over (they track a plan
  at 0.5–0.6 g that the slow motors cannot follow), while the gate-noise policy finishes 75 % and
  the exact-gate policy 15 %. Like PPO in R3, the policy never assumed a motor model; the
  gate-noise policy also flies more slowly. The A1 budget was not re-chosen per
  scenario, so a lower budget would likely save A1 here as well (not tested).
- **Gate-noise training trades speed for robustness to noisy gates and motor lag, but not to
  wind.** It is 0.39 s slower than the exact-gate policy on every course (18 / 18, p_Holm
  < 0.001) and 0.22 s slower than A1 + INDI (p_Holm 0.07); with a 10 cm map error it finishes 60 %
  (exact-gate policy 40 %, A1 + INDI 30 %, A1 + LQI 75 %). Under wind it is the worst candidate.
- **Domain randomisation with history makes A2 the most robust policy, at the cost of ~1 s per
  lap.** `a2drhist` finishes 100 % with extra mass and 50 ms motor lag, 85 % under gusts and
  55 % / 50 % under wind / `combo_mid` (exact-gate A2: 35 % / 30 %), and is 1.0 s slower than
  A1 + INDI and 1.07 s slower than A2 on every nominal course flown by both (19 / 19 and
  17 / 17, p_Holm < 0.001). It does not reach the planner under wind or `combo_mid` (A1+ + INDI
  100 %). `a2dr` (DR without history) fails almost everywhere, mostly on the gate frames, in
  line with its validation score.
- **Clearance:** A1+ crosses the gates 7–11 cm from the edge, as its optimiser is allowed to; A1
  13.7 / 17.4 cm (INDI / LQI), A2 15 / 16 cm in the median. A 10 cm map error is therefore
  enough to make A1 + INDI hit the frame on 70 % of the courses: the plan goes through the wrong
  centre and INDI follows it accurately. LQI (75 %) suffers less; we did not analyse why.
- **Cost:** A1 plans in ~10 ms and flies with 0.3–0.5 ms per step; A1+ needs 3.6 s of
  optimisation per course. A2 needs 4 CPU-h of training per run (12 CPU-h for the three runs,
  plus 0.5 h of checkpoint evaluation) and 2 ms per step online (SB3 `predict`, not optimised).

## Limitations

- 20 test courses per cell and one course family; A2 differences of 0.1–0.2 s are within the
  spread of two training seeds. A1's budget and A2's checkpoint were chosen on nominal
  validation flights only.
- The ablations (gate noise, DR, DR + history) have one seed each; `a2dr` did not converge in
  2 M steps and was not trained longer, so its result says "harder to learn", not "useless".
  The DR runs were selected on nominal validation flights, which favours fast over robust
  checkpoints.
- The map-error test moves the gate centres only, not their orientation; A1+ was not flown with
  it because its crossing points are optimised and cached on the true geometry.
- A2 runs 2 M steps; the lap time was still falling on one seed, so longer training could make
  the policy faster (and less reliable, as in R3).
- The policy observes the exact drone state. State estimation and gate detection follow in
  later subprojects.

## References

1. F. Zhao, X. Guan, S. Li, "Rethinking Reference Trajectories in Agile Drone Racing: A Unified Reference-Free Model-Based Controller via MPPI," arXiv preprint, 2025. [arXiv:2509.14726](https://arxiv.org/abs/2509.14726)
