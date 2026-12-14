# Subproject 1 – Control

**Which controller follows a given path most accurately and most robustly when the world does
not match the model?**

Part of [dronelab](../../README.md). Seven controllers, from a plain PID to a learned policy and a
sampling MPC on a learned model, fly the same randomised courses under the same disturbances.
Every tunable controller gets the same tuning budget and objective.

## Setup

**Simulated world.** PyBullet (gym-pybullet-drones [1], Crazyflie CF2X) in the `real` world: rotor
drag, ground effect, downwash, a 20 ms first-order motor lag and three extra effects whose sizes
are assumptions for the Crazyflie (`src/dronelab/core/world.py`):

| Effect | Model | Size |
|---|---|---|
| Quadratic body drag | F = −½ ρ C_d A \|v\| v | 5.5 mN at 3 m/s (PyBullet's rotor drag: 16.7 mN) |
| Axial inflow | thrust drops with the inflow speed through the rotor (momentum theory) | −7.7 % thrust when climbing at 1 m/s |
| Blade flapping | nose-up moment ∝ rotor speed × horizontal speed | 5.5 % of the maximum roll torque at 3 m/s |

The controllers do not know these effects; with them the tracking error is 2–4 times larger than
in the ideal textbook world.

**Courses.** Five families, generated from (family, speed, seed); the path is a spline flown at
constant speed, and a course is rejected if it needs more than 80 % thrust or 45° tilt. Gate
courses appear only in the test.

![the five course families](results/figures/courses.png)

**Tuning protocol**, the same for every tunable controller:

| | |
|---|---|
| Objective | J = mean RMSE / reference + 0.3 · mean command change / reference + 1.0 · crash rate; reference = default LQR per course family, so take-off and path tracking count equally |
| Search | Optuna TPE, 200 trials × 8 nominal episodes (hover, figure-eight, helix, waypoints at 0.25–1.5 m/s, seeds 0–99); every gain within ×/÷ 5 of its default |
| Selection | the best 5 trials re-flown on 40 validation episodes (seeds 100–139) |
| Anchor | the original `DSLPIDControl` of gym-pybullet-drones, **not** tuned |

**Test** on seeds 1000–1004, never used before. All controllers fly the same courses, wind
directions and noise:

* **Part A, speed:** figure-eight, helix, waypoints and gates at 0.25–1.5 m/s and beyond the
  tuning range at 2 and 3 m/s, nominal.
* **Part B, disturbances:** hover, figure-eight and gates at 1 m/s under 20 scenarios: mass
  0.8–1.3×, wind 0.03–0.09 N, gusts, motor lag 50 / 100 ms, sensor noise, the ideal world and
  two combinations.

## Methods

| Controller | Principle | Model knowledge | Tuned |
|---|---|---|---|
| **DSL-PID** | cascaded PID of gym-pybullet-drones | mass, motor constants | no (anchor) |
| **PID** | own cascade: position PID → thrust vector → attitude P → body-rate PI → motors | mass, inertia, motor constants | 11 gains |
| **LQI** | LQR on the linearised hover model plus integral states on the position error | linear model around hover | 14 weights |
| **INDI** | incremental nonlinear dynamic inversion: changes the last command by what the *measured* acceleration still lacks, so unmodelled forces cancel out | mass, inertia, motor time constant | 8 gains + filter |
| **INDI-SG** | INDI with a Savitzky-Golay slope instead of a low-pass on the noisy velocity | as INDI | as INDI |
| **PPO** | neural policy trained by reinforcement learning; outputs thrust + body rates for the PID rate loop | none | checkpoint chosen on validation |
| **MPPI** | sampling MPC: 512 random command sequences over 0.42 s rolled out with the learned `phys+mlp` model from the [surrogate subproject](../surrogate/README.md), averaged by their cost | learned dynamics model | 11 cost and sampling parameters |

### PPO

`src/dronelab/control/rl_env.py`, config `configs/rl/r3.yaml`; Stable-Baselines3 PPO, MLP 128 × 128.

| | |
|---|---|
| Observation (32 values) | position and velocity error, reference acceleration, reference 0.2 / 0.4 / 0.6 s ahead, attitude, body rates, height, last action |
| Reward per step | 1 − min(error / 0.3 m, 1) − 0.1 \|Δaction\| − 0.005 \|ω\|²; −50 and end on a crash or more than 1 m error |
| Training | 10 s pieces of random tuning courses at 0.25–1.5 m/s, nominal; 6 hyperparameter variants × 1 M steps, then 3 seeds × 3 M steps (1.6 CPU-h per 1 M steps) |

![PPO training reward](results/rl/r3/training.png)

**Is it trained out?** Yes, in the sense that more steps do not help. The training reward levels
off after ~0.7 M steps at about 400 of ~480, and the validation J is best between 0.2 and
1.4 M steps and then gets worse for two of three seeds. The cause is in the training logs: the
action noise shrinks from 0.34 to 0.03 while the learning rate stays constant, so each update
moves the policy further and further (KL divergence up to 0.3–1.3). A KL limit per update
removes the collapse but does not give a better best checkpoint. The benchmark uses seed 0 at
2.4 M steps (J 1.62; LQI 0.80, INDI 0.70).

Variants that did not beat it (one seed each, 1.5–2 M steps): lower learning rate, larger
action-change penalty, domain randomisation, a reward shaped like J with an action filter, and
residual RL on top of INDI (no gain over INDI itself: J 0.705 vs. 0.703).

### MPPI

`src/dronelab/control/mppi.py`. Every control step 512 perturbed sequences of thrust + body rates
over 20 steps (0.42 s, the horizon the surrogate was trained on) are rolled out with `phys+mlp`
and averaged with weights exp(−cost / λ); the first command is applied and the rest is reused in
the next step.

| Part | Design |
|---|---|
| Inner loop | a P rate loop runs inside every rollout step, as on the drone |
| Disturbance | the smoothed one-step prediction error is added to every predicted step (offset-free MPC) |
| Cost | position, velocity, tilt, yaw, body rates, command change, terminal weight; crash 10⁴ |
| Two additions | a geometric PD law seeds one sample and 1/16 of the samples around it (plain MPPI built up thrust too slowly at take-off); a Savitzky-Golay filter smooths the commands (plain MPPI jittered) |
| Compute | ~80 ms per control step on one core, while a control step at 48 Hz has 21 ms: not real-time on this laptop |

## Tuning convergence

![tuning convergence](results/benchmark/r1/tuning_convergence.png)

| Controller | J default | J selected (validation) | mean RMSE [cm] | CPU-h |
|---|---:|---:|---|---:|
| PID | 2.71 | 0.92 | 14.3 → 6.1 | 1.4 |
| LQI | 1.13 | 0.80 | 6.8 → 5.6 | 1.5 |
| INDI | 1.15 | 0.70 | 7.9 → 5.3 | 1.5 |
| INDI-SG | 1.16 | 0.71 | 8.0 → 5.4 | 1.8 |
| MPPI (80 trials) | 0.78 | **0.65** | 7.2 → 6.1 | 17.4 |
| PPO (best checkpoint) | – | 1.62 | 6.2 | 4.8 per seed |

All curves are nearly flat in their second half (1.5–3.7 % gained), so the budget was enough.
MPPI wins on J through smooth commands (half of LQI's command change); INDI and LQI track more
accurately.

## Results

Median position RMSE [cm] / success, nominal, 4 course families × 5 test seeds:

| Controller | 0.25 m/s | 0.5 m/s | 1 m/s | 1.5 m/s | 2 m/s | 3 m/s | ms / step |
|---|---|---|---|---|---|---|---:|
| DSL-PID (untuned) | 0.8 / 100 % | 2.3 / 100 % | 6.6 / 100 % | 11.4 / 100 % | 15.0 / 85 % | 39.8 / 20 % | 1.2 |
| PID | 0.6 / 100 % | 1.2 / 100 % | 2.2 / 100 % | 3.1 / 100 % | 3.9 / 100 % | 5.1 / 100 % | 0.7 |
| LQI | 0.2 / 100 % | 0.5 / 100 % | 1.3 / 100 % | 1.9 / 100 % | 2.3 / 100 % | 3.5 / 100 % | 0.3 |
| INDI | 0.2 / 100 % | **0.4** / 100 % | **1.1** / 100 % | 1.9 / 100 % | 2.1 / 100 % | 3.1 / 100 % | 0.7 |
| INDI-SG | 0.2 / 100 % | **0.4** / 100 % | **1.1** / 100 % | 1.8 / 100 % | 2.1 / 100 % | 3.2 / 100 % | 0.6 |
| MPPI | 1.2 / 100 % | 0.9 / 100 % | 1.2 / 100 % | **1.5** / 100 % | **2.0** / 100 % | **2.8** / 100 % | 78 |
| PPO | 0.5 / 100 % | 0.9 / 100 % | 2.1 / 95 % | 4.1 / 95 % | 5.6 / 90 % | 4.8 / 50 % | 1.2 |

Speeds above 1.5 m/s are outside the tuning range.

![tracking error vs. path speed](results/benchmark/r1/speed_sweep.png)

Under disturbances (RMSE relative to the same controller's nominal flights; a percentage = success
rate if flights crashed, "–" = no successful flight):

![degradation under disturbances](results/benchmark/r1/disturbance_heatmap.png)

What we found:

* **INDI is the most accurate controller and the most robust to wind and payload.** 1.1 cm at
  1 m/s and 3.1 cm at 3 m/s; under 0.09 N wind on figure-eights it stays at 3.1 cm (LQI 4.2, PID
  15.8), with 30 % extra mass at 4.1 cm (LQI 6.3, PID 12.1). It measures the missing force
  instead of modelling it. INDI-SG is as accurate and less sensitive to high sensor noise.
* **Tuning matters as much as the controller type.** The untuned DSL-PID anchor reaches 6.6 cm
  at 1 m/s and survives 20 % of the flights at 3 m/s; the same structure tuned (PID) reaches
  2.2 cm and 100 %.
* **Constant disturbances need integral action or a measured disturbance.** PID, MPPI and PPO
  have neither in their command and degrade most under wind and payload; LQI integrates, INDI
  measures.
* **Motor lag is the hard limit for the classical controllers.** 50 ms costs almost nothing; at
  100 ms none of them finishes a figure-eight or gate course. MPPI, whose model contains the
  motor state, flies all of them; PPO, which never assumed a motor model, all gate courses and
  60 % of the figure-eights.
* **MPPI and PPO do not beat INDI.** MPPI is as accurate nominally and the best at 1.5–3 m/s,
  but needs 100–250 times the compute of INDI and LQI and loses accuracy under wind and payload.
  PPO is less accurate (LQI is better on 91 % of the paired path flights, INDI on 96 %) and less
  reliable.

Per-family tables, paired Wilcoxon tests and further figures (accuracy vs. command smoothness,
error vs. required acceleration, degradation curves):
[`results/benchmark/r1/report.md`](results/benchmark/r1/report.md).

## Limitations

* Simulation only; the extra aerodynamics are assumed, not identified.
* 5 test seeds per course and condition; PPO is benchmarked with one of its three seeds.
* MPPI was tuned with 80 instead of 200 trials (compute) and is not real-time on this laptop.
* LQR was tuned only in a first, ideal-world run (as accurate as LQI there, but less robust
  without integral action) and is not part of this benchmark.

```bash
python projects/control/scripts/tune.py --controller pid lqi indi --trials 200
python projects/control/scripts/train_rl.py --config projects/control/configs/rl/r3.yaml --stage final
python projects/control/scripts/eval_rl_checkpoints.py      # validation J of the PPO checkpoints
python projects/control/scripts/benchmark.py --config projects/control/configs/benchmark/r1.yaml --processes 2
python projects/control/scripts/analyze.py                  # results/benchmark/r1/ (report + figures)
python projects/control/scripts/plot_courses.py             # the course figure above
```

## References

1. J. Panerati, H. Zheng, S. Zhou, J. Xu, A. Prorok, A. P. Schoellig, "Learning to Fly—a Gym Environment with PyBullet Physics for Reinforcement Learning of Multi-agent Quadcopter Control," *IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, 2021. [arXiv:2103.02142](https://arxiv.org/abs/2103.02142) · Code: [utiasDSL/gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones)
