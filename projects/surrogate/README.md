# Subproject 2 – Surrogate modelling

**How well does a learned model predict the dynamics of the drone – above all outside its training data (faster, other controllers, disturbed)?**

Part of [dronelab](../../README.md). Models: physics, physics + MLP residual, pure MLP.

The model is meant for model-predictive control (MPPI in the [control subproject](../control/README.md)). It therefore runs at the control rate (48 Hz) and has to be accurate over an MPC horizon of 20 steps (0.42 s). It also has to be fast for batches of hundreds of command sequences.

## Setup

**World.** The data come from the `real` world of stage 0b, which adds three effects to PyBullet:

* PyBullet's own rotor drag, ground effect and downwash, plus a 20 ms first-order motor lag;
* quadratic body drag;
* thrust loss in axial inflow;
* a blade-flapping moment in forward flight.

The physics prior below only knows the standard model, so it has a real model gap that the network has to learn.

**Task.** The model gets the state and the *commanded* rotor speeds and predicts the next state, 20.8 ms later.

* The state is height, velocity in the body frame, attitude and body rates.
* The actual rotor speeds are not given; a real Crazyflie does not measure them either.
* Position and attitude are integrated kinematically for every model.
* All models use the same batched torch interface, `Surrogate.rollout(pos, vel, rot, omega, u, warmup, horizon)`.

| Model | Physics | Network |
|---|---|---|
| `phys` | Rigid body. Mass and inertia from the URDF (weighed). Thrust k_F·Ω² and torque k_M·Ω², linear rotor drag ∝ ΣΩ·v (separate xy/z coefficients), first-order motor lag. **Learnable:** k_F, k_M, k_D,xy, k_D,z, τ. 5 physics substeps per control step. | – |
| `phys (URDF)` | as `phys`, but **not fitted**: k_F, k_M and rotor drag from `cf2x.urdf`, assumed τ = 20 ms – the data-sheet model a controller designer would use without flight data | – |
| `phys+mlp` | as `phys`, starts from the fitted `phys` | MLP 2 × 128 predicts a residual force and torque in the body frame from a window of the last k states and commands |
| `mlp` | – | MLP 2 × 128 predicts Δv (body) and Δω from the same window |

The ground effect is deliberately *not* in the prior.

**Data and test sets.** See [DATASETS.md](DATASETS.md).

* **Training:** 583 flights, about 750 k steps or 4.4 h of flight time. Half are excitation flights, half are course flights with a variable speed profile, flown alternately by the re-tuned PID and LQI.
* **Validation:** 98 flights. No disturbances in training or validation.

| Test set | Content | Question |
|---|---|---|
| T1 | new excitation and course flights (99 flights) | does the model learn? |
| T2 | T1 flights faster than 1.5 m/s (65 flights), tested against models trained only on flights ≤ 1.5 m/s | speed extrapolation |
| T3 | R1 benchmark part A: 5 families × 6 speeds up to 2 m/s, flown by DSL-PID, PID and LQI (345 flights) | MPC-like course flights, including a controller never seen in training |
| T4 | R1 benchmark part B: mass, wind, gusts, 50/100 ms motor lag, sensor noise, combinations (803 flights) | unknown conditions |

**Training.**

* Loss over open-loop rollouts with the recorded commands: 8 warm-up steps, then 20 predicted steps. The horizon ramps up from 5 steps over the first 3 epochs.
* The loss sums the position, velocity, attitude and body-rate errors, each scaled.
* Optimiser: Adam with a cosine learning-rate schedule. Early stopping on validation rollouts.
* `phys` is fitted first (10 epochs). The networks are trained for 20 epochs × 150 batches of 512, with 3 seeds each.
* History window, chosen on the validation loss: k = 4 for both networks. k = 1 fails for the pure MLP (validation loss 11.2 against 0.39), because without history it cannot tell how far the motors have spun up.

**Evaluation.**

* Open-loop rollouts start every 0.25 s along each test flight, with the recorded commands.
* Errors are taken after 1 step, 0.21 s, 0.42 s, 1 s and 2 s, and averaged per flight.
* Reported: median and IQR over flights. Networks are averaged over their 3 seeds. Paired Wilcoxon tests on the same flights.

## Results

Median position error [cm] / attitude error [°] at the MPC horizon (0.42 s), full training data:

| Test set | `phys (URDF)` | `phys` | `phys+mlp` | `mlp` |
|---|---|---|---|---|
| T1 in distribution | 8.3 / 8.0 | 10.1 / 28.6 | **0.11 / 0.2** | 0.26 / 0.4 |
| T2 faster than 1.5 m/s | 9.7 / 9.2 | 11.0 / 32.8 | **0.12 / 0.2** | 0.29 / 0.5 |
| T3 benchmark courses | 13.5 / 13.1 | 12.6 / 46.8 | **0.12 / 0.3** | 0.45 / 0.6 |
| T4 disturbances | 15.4 / 12.2 | 13.4 / 43.0 | 7.9 / 3.0 | 7.8 / 3.0 |

The seed spread of the network medians is ≤ 0.01 cm at 0.42 s. All horizons, velocity errors,
IQRs, per-scenario tables and the fitted physics parameters are in the
[full report](results/report.md).

![error over horizon](results/figures/error_over_horizon.png)

### 1. Physics + residual is the most accurate model; the physics alone is not usable open-loop

* **The hybrid beats the pure MLP on every T1–T3 flight**, by a factor of 2–3 at 0.42 s
  (median ratio 0.46 on T1, 0.32 on T3, p < 10⁻¹¹, Wilcoxon), and over the whole horizon.
* **The physics model alone tilts away within a fraction of a second.** It does not know the
  flapping moment, which pitches the nose up in forward flight. The controller compensates
  for it all the time, so the replayed commands roll the model off: about 30° attitude error
  after 0.42 s, metres after 1 s. The examples below show this on a figure-eight and a gate
  course at 2 m/s.
* **Inside the hybrid, the physics part recovers the true thrust coefficient (−1 %) and motor
  time constant (19 ms against 20 ms).** Fitted alone, `phys` lowers its thrust by 9 % as a
  compromise against the unmodelled pitch-up. The unfitted data-sheet model `phys (URDF)`
  avoids this bias.

![example rollouts](results/figures/example_rollouts.png)

### 2. Faster than in training: the physics prior does not help here

The T2 test asks whether a model trained only on slow flights (≤ 1.5 m/s) still predicts fast
flights. This matters because an MPC pushes the drone to the edge of what it has seen. At
0.42 s the slow-trained models lose little on T2 (hybrid 0.12 → 0.15 cm, MLP 0.29 → 0.35 cm).
Grouped by the momentary speed, both degrade above 1.5 m/s in the same way: at 3 m/s the
hybrid reaches 1.2 cm instead of 0.5 cm.

![error vs condition](results/figures/error_vs_condition.png)

In NeuroBEM [2] the physics prior carries the extrapolation. Here it cannot: the effects that
grow with speed (flapping moment, axial inflow, quadratic drag) are exactly the ones the prior
lacks, so the network has to extrapolate them in both models. Near the ground (< 0.5 m) the
errors of both networks are about twice as large as at 1–2 m: the ground effect is learned,
but less precisely.

### 3. Unknown disturbances: an online estimate removes most of the error

On T4 both networks fall to about 8 cm at 0.42 s and are equal. Wind, gusts and wrong mass are
forces the model cannot see in its inputs (wind 0.03 / 0.06 / 0.09 N: 8 / 16 / 24 cm).

Before every prediction, a constant extra acceleration and angular acceleration is therefore
estimated from the one-step errors of the last 4 known steps (83 ms) and kept over the horizon.
This is the idea of the LQI integrator (*offset-free* MPC); it needs no training and works with
every model (`estimate_disturbance` in `src/dronelab/surrogate/evaluate.py`).

Median position error [cm] at 0.42 s, without → with the estimate:

| condition | `phys (URDF)` | `phys+mlp` | `mlp` |
|---|---|---|---|
| T1, no disturbance | 8.3 → 2.5 | 0.11 → 0.16 | 0.26 → 0.56 |
| wind 0.09 N | 28.2 → 2.4 | 24.4 → **0.20** | 24.0 → 0.36 |
| mass ×1.3 | 28.4 → 3.5 | 21.9 → **1.6** | 21.7 → 1.7 |
| gusts 0.04 N | 21.1 → 11.8 | 14.8 → 10.6 | 14.6 → 10.7 |
| motor lag 50 ms | 13.4 → 5.6 | 1.8 → 4.3 | 1.8 → 4.4 |

* **Constant disturbances are nearly solved:** under the strongest wind the hybrid drops from
  24 cm to 0.2 cm. The physics model also loses most of its own systematic error.
* **It hurts where the error is not constant:** gusts change faster than the 83 ms window, and
  a longer motor lag is a dynamic error, not an outside force.
* **Caveat:** the estimate uses the true states of the logs; in closed loop it sees noisy
  states.

![disturbance estimation](results/figures/disturbance_estimation.png)

### 4. Compute

| model | parameters | rollout 512 × 20 steps (1 thread) | training per seed |
|---|---|---|---|
| `phys`, `phys (URDF)` | 5 | 78 ms | 9 min (URDF: none) |
| `phys+mlp` | 26.6 k | 103 ms | 27 min |
| `mlp` | 24.6 k | **32 ms** | 8 min |

A control step at 48 Hz has 21 ms, so in eager PyTorch no model is real-time for MPPI with
512 samples on this CPU. For the MPPI the physics step was moved into one numba loop
(`src/dronelab/surrogate/fast.py`): 9 ms for `phys (URDF)`, 35 ms for `phys+mlp`
([timing](../control/results/mppi/timing.md)).

## Limitations

* **Simulated data.** The model gap is designed by hand: the world adds three effects and the
  prior ignores them. It is a controlled test of the method, not evidence about a real
  Crazyflie.
* **Open-loop errors beyond 1 s say little.** The open-loop dynamics are unstable; the relevant
  horizon for MPC is 0.42 s.
* **Short training budget** (20 epochs, only the history window searched). The validation loss
  still falls at the last epoch, so longer training would likely lower the network errors; the
  ranking would stay (tiny seed spread).
* **Not done:** GRU variants and a test set with the flights of INDI and the RL controller.

## Reproduce

```bash
python projects/surrogate/scripts/generate_data.py --processes 2      # train, val, T1 (~30 min; needs re-tuned PID/LQI gains)
python projects/control/scripts/benchmark.py --config projects/control/configs/benchmark/r1.yaml --log-flights --processes 2   # T3, T4 (~25 min)
python projects/surrogate/scripts/train.py        # phys, window search, 2 nets x 2 variants x 3 seeds (~2.5 h, resumable)
python projects/surrogate/scripts/evaluate.py     # open-loop rollouts on T1, T3, T4 (~50 min, resumable)
python projects/surrogate/scripts/evaluate.py --dob   # with disturbance estimation, T1 and T4 (~55 min)
python projects/surrogate/scripts/analyze.py      # results/report.md + figures
```

* The configuration is in [configs/train.yaml](configs/train.yaml).
* Trained models (`.pt`, with their config and training history as `.json`) are in `results/models/`.
* The per-rollout evaluation files (`results/eval/`, `results/eval_dob/`, together ~100 MB) are not committed; `evaluate.py` regenerates them.

References: see the [main README](../../README.md#references) – [2] NeuroBEM.
