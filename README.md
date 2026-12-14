# dronelab

Autonomy stack for a simulated Crazyflie 2.x quadrotor, built one layer at a time. Each layer is
its own subproject with a fixed question, a benchmark that every method runs under the same
conditions, and a README with the results and their limits.

The drone flies in PyBullet (gym-pybullet-drones [1]). The default `real` world adds effects the
controllers' model does not contain: drag, ground effect, downwash, 20 ms motor lag, quadratic
body drag, thrust loss in axial inflow and a blade-flapping moment. Everything runs on a CPU
(developed on a 2-core laptop).

| # | Subproject | Question | Status |
|---|---|---|---|
| 1 | [Control](projects/control/README.md) | Which controller follows a given path most accurately and robustly? | PID, LQI, INDI, MPPI and PPO benchmarked |
| 2 | [Surrogate model](projects/surrogate/README.md) | How well does a learned model predict the dynamics outside its training data? | first round done |
| 3 | [Autonomy](projects/autonomy/README.md) | How does the drone get through a gate course fastest without a given path? | planner and PPO benchmarked |
| 4 | [Path planning](projects/planning/README.md) | Is the shortest path around known obstacles also the fastest flight? | A\*, RRT\* × spline, min-snap benchmarked (nominal); PPO without a map |
| 5 | State estimation | How much does flying on an estimated state cost? | not started |
| 6 | Vision | Can the drone find the gates in camera images and fly through them? | not started |

The project is closed after path planning: the last RL runs ended at the same level, and further
progress would need much more compute or a new architecture (see the planning README). Stage
codes and project history: [docs/STATUS.md](docs/STATUS.md).

> **Research project, closed.** This is a personal research project, not a finished library.
> Some parts are incomplete or not well optimised: the PPO controller has training problems (it
> gets worse with longer training, and its reward does not match the evaluation objective well),
> MPPI is far from real-time on a CPU, and several results come from a first round with a small
> compute budget. The subproject READMEs list the known limitations.

## Results

**Control.** Eight controller variants fly the same seeded courses (figure-eight, helix,
waypoints, gates) at 0.25 to 3 m/s, then 20 disturbance scenarios (mass, wind, gusts, motor lag,
sensor noise). Tuned controllers got the same Optuna budget and objective. The main ones:

| Controller | RMSE at 1 m/s | RMSE at 3 m/s | success at 3 m/s | compute per step |
|---|---|---|---|---|
| PID (untuned, gym-pybullet-drones) | 6.6 cm | 39.8 cm | 20 % | 1.2 ms |
| PID | 2.2 cm | 5.1 cm | 100 % | 0.7 ms |
| LQI | 1.3 cm | 3.5 cm | 100 % | 0.3 ms |
| INDI | 1.1 cm | 3.1 cm | 100 % | 0.7 ms |
| MPPI with learned model | 1.2 cm | 2.8 cm | 100 % | 78 ms |
| PPO (thrust + body rates) | 2.1 cm | 4.8 cm | 50 % | 1.2 ms |

Median over the four path families, 5 test seeds each, nominal conditions.

![tracking error vs. speed](projects/control/results/benchmark/r1/speed_sweep.png)

- INDI is the most accurate and the most robust under wind and payload; LQI is close behind,
  thanks to its integrator.
- MPPI with the learned model is the only controller that survives 100 ms motor lag on every
  course (PPO survives it on the gate course). It needs about 250 times the compute of LQI and
  loses accuracy under heavy payload.
- PPO tracks well at low speed but is less smooth and less reliable than the classical
  controllers. Longer training made it worse, not better (details in the control README).

**Surrogate model.** A physics model with a learned MLP residual predicts the drone 0.42 s
ahead (one MPC horizon) to about 0.1 cm in position. That is 2 to 4 times better than a pure MLP
and about 100 times better than the fitted physics alone, which misses the blade-flapping moment [2].
Neither model can predict unknown wind or payload (about 8 cm error); adding an estimated
disturbance force lowers that error by a factor of 10 to 100 (offline test).

**Autonomy.** A planner (spline through the gates, speed limited by curvature, flown by INDI or
LQI) and a PPO policy that sees only the next two gates race through 20 unseen gate courses;
touching a gate frame is a crash.

| Approach | success nominal | median lap time | success 100 ms motor lag | success wind 0.06 N | offline / online compute |
|---|---|---|---|---|---|
| Planner + INDI | 100 % | 3.75 s | 0 % | 80 % | 10 ms planning / 0.5 ms |
| Planner + LQI | 100 % | 3.84 s | 0 % | 95 % | 10 ms planning / 0.3 ms |
| PPO | 90 % | 3.26 s | 15 % | 35 % | 4 CPU-h training / 2 ms |
| PPO, noisy gates | 100 % | 3.88 s | 75 % | 10 % | 4 CPU-h training / 2 ms |
| PPO, random disturbances + history | 90 % | 3.01 s | 20 % | 75 % | 14 CPU-h training / 2 ms |

- Without disturbances the plain PPO is not significantly faster than the planner (paired test, 18
  courses) and less reliable.
- *noisy gates*: trained with noisy gate positions; *random disturbances + history*: trained
  with random mass, wind and motor lag and sees its last 4 steps.
- The planner with INDI handles wind and payload better; PPO, like in path following, copes
  better with slow motors.
- Training PPO with random disturbances only works if it also sees its last few steps (without
  them: 12 % validation success after 2 M steps). With them and 6 M steps it becomes the
  fastest (0.55 s faster than Planner + INDI, significant) and most robust PPO, but still
  behind the planner under wind.
- The PPO training reward stops rising long before the policy stops getting faster: it barely
  rewards speed, so checkpoints are chosen on validation flights.

**Path planning.** The drone knows a 3-D forest of vertical and horizontal bars exactly, plans
once (A\* on a voxel grid or RRT\*, then a spline or minimum-snap trajectory) and flies the plan
with INDI or LQI; 60 unseen maps in three densities, touching a bar is a crash.

| Planner + controller | goal reached | median time to goal | planning per map |
|---|---|---|---|
| A\* + spline + LQI | 100 % | 2.79 s | 0.5 s |
| RRT\* + spline + LQI | 93 % | 2.46 s | 7.6 s |
| A\* + min-snap (optimised times) + LQI | 98 % | 2.77 s | 1.8 s |
| A\* + min-snap (length-proportional times) + LQI | 97 % | 5.39 s | 0.7 s |

- The shortest path is not the fastest flight: RRT\* paths are slightly longer than A\*'s but
  have fewer turns and are flown 0.25–0.33 s faster; the time difference per map follows the
  turning (Spearman 0.86), not the length (0.18). The faster plans fail more often.
- Minimum snap is only as good as its time allocation: with times proportional to segment
  length it is twice as slow as the spline, with optimised times about equal, and it keeps its
  success at higher acceleration budgets.
- LQI flies these maps 0.2–0.3 s faster than INDI (neither re-tuned for them).
- **Without the map**, a PPO policy with a forward depth camera reaches 78 % of the test maps
  (3.8 s). Pure PPO stays below 10 %; it works only after imitation from a local expert that
  sees what the camera sees (98 %). Four refined runs all end at 78–84 %.

## Repository layout

```
src/dronelab/
  core/         PyBullet backend, disturbances, courses and gates, evaluation
  control/      controllers, PPO environment, tuning protocol
  surrogate/    learned dynamics models (physics, physics + MLP residual, MLP)
  autonomy/     gate flight without a reference path
  planning/     bar-forest maps, A*, RRT*, minimum snap, forest RL environment
  estimation/   empty (not started)
  vision/       empty (not started)
projects/<subproject>/
  README.md  configs/  scripts/  results/
tests/
```

Seeds, courses, disturbance scenarios and the tuning budget are defined once in `core` and shared
by all subprojects. Course, wind and noise depend only on (seed, scenario), so every comparison
between two methods is paired.

## Quickstart

Python 3.12 or newer. On Windows PyBullet has no pip wheel, so install it from conda-forge:

```bash
conda create -n dronelab -c conda-forge python=3.12 pybullet   # Linux/macOS: venv + pip also works
conda activate dronelab
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install git+https://github.com/utiasDSL/gym-pybullet-drones.git
pip install -e ".[dev]"

pytest
python projects/control/scripts/run_course.py --course gates --speed 1.5 --controller lqi --seed 1000
```

Run scripts from the repository root. Each subproject README lists its commands.

## License

MIT

## References

1. J. Panerati, H. Zheng, S. Zhou, J. Xu, A. Prorok, A. P. Schoellig, "Learning to Fly—a Gym Environment with PyBullet Physics for Reinforcement Learning of Multi-agent Quadcopter Control," *IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, 2021. [arXiv:2103.02142](https://arxiv.org/abs/2103.02142) · Code: [utiasDSL/gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones)

2. L. Bauersfeld, E. Kaufmann, P. Foehn, S. Sun, D. Scaramuzza, "NeuroBEM: Hybrid Aerodynamic Quadrotor Model," *Robotics: Science and Systems (RSS)*, 2021. [arXiv:2106.08015](https://arxiv.org/abs/2106.08015)
