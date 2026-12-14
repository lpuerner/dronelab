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
| 4 | [Path planning](projects/planning/README.md) | How close does a policy without a map get to a planner with the map? | A\*, RRT\* × spline, min-snap benchmarked (nominal); PPO without a map |
| 5 | State estimation | How much does flying on an estimated state cost? | paused (planned, not started) |
| 6 | Vision | Can the drone find the gates in camera images and fly through them? | paused (planned, not started) |

The project is paused after path planning; state estimation and vision are planned
([docs/STATUS.md](docs/STATUS.md), which also holds the stage codes and history) but not started.

> **Research project.** This is a personal research project, not a finished library. Some parts
> are incomplete or not well optimised: PPO gets worse with longer training, MPPI is far from
> real-time on a CPU, and several results come from a first round with a small compute budget.
> The subproject READMEs list the known limitations.

## 1 – Control

Seven controllers (an untuned PID as anchor, a tuned PID, LQI, two INDI variants, a PPO policy and
MPPI on the learned model) fly the same seeded courses at 0.25–3 m/s and under 20 disturbance scenarios
(mass, wind, gusts, motor lag, sensor noise). Every tunable controller got the same Optuna budget
and objective.

![courses flown by LQI and PPO, deviation drawn 5x enlarged](projects/control/results/figures/courses_flown.png)

| Controller | RMSE at 1 m/s | RMSE at 3 m/s | success at 3 m/s | compute per step |
|---|---|---|---|---|
| PID (untuned, gym-pybullet-drones) | 6.6 cm | 39.8 cm | 20 % | 1.2 ms |
| PID | 2.2 cm | 5.1 cm | 100 % | 0.7 ms |
| LQI | 1.3 cm | 3.5 cm | 100 % | 0.3 ms |
| INDI | 1.1 cm | 3.1 cm | 100 % | 0.7 ms |
| MPPI with learned model | 1.2 cm | 2.8 cm | 100 % | 78 ms |
| PPO (thrust + body rates) | 2.1 cm | 4.8 cm | 50 % | 1.2 ms |

- INDI is the most accurate and the most robust under wind and payload; LQI is close behind,
  thanks to its integrator.
- MPPI is the only controller that survives 100 ms motor lag on every course, at about 250 times
  the compute of LQI. PPO is less accurate and less reliable; its training reward levels off
  after 0.7 M steps and longer training makes it worse.

## 2 – Surrogate model

Learned dynamics models predict the drone over one MPC horizon from the motor commands alone:
fitted physics, physics with an MLP residual, and a pure MLP, trained on excitation and path
flights and tested on unseen flights, higher speeds and disturbances.

![figure-eight predictions](projects/surrogate/results/figures/example_figure8.png)

- Physics + MLP predicts 0.42 s ahead to about 0.1 cm in position: 2 to 4 times better than a
  pure MLP and about 100 times better than the fitted physics alone, which misses the
  blade-flapping moment [2].
- Neither model can predict unknown wind or payload (about 8 cm error); adding an estimated
  disturbance force lowers that error by a factor of 10 to 100 (offline test).

## 3 – Autonomy

No reference path: a planner (spline through the gates, speed limited by curvature, flown by
INDI or LQI) races against PPO policies that see only the next two gates, on 20 unseen gate
courses; touching a gate frame is a crash.

<img src="projects/autonomy/results/a4/race.gif" alt="race on a test course" width="560">

| Approach | success nominal | median lap time | success 100 ms motor lag | success wind 0.06 N |
|---|---|---|---|---|
| Planner + INDI | 100 % | 3.75 s | 0 % | 80 % |
| Planner + LQI | 100 % | 3.84 s | 0 % | 95 % |
| PPO | 90 % | 3.26 s | 15 % | 35 % |
| PPO, random disturbances + history | 90 % | 3.01 s | 20 % | 75 % |

- The plain PPO is not significantly faster than the planner and less reliable.
- Trained with random mass, wind and motor lag, PPO only learns if it also sees its last 4
  steps; then it is the fastest (0.55 s faster than Planner + INDI) and most robust PPO, but
  still behind the planner under wind.

## 4 – Path planning

A 3-D forest of vertical and horizontal bars in three densities; touching a bar is a crash. With
the known map, A\* or RRT\* paths are smoothed and flown; without the map, a PPO policy flies
from a forward depth camera.

![policy without a map in the three forest densities](projects/planning/results/rl/rl_forest_3d.png)

- With the map, A\* + spline + LQI reaches every goal (2.79 s); RRT\* is faster (2.46 s, 93 %)
  because its paths have fewer turns, not because they are shorter.
- Without the map, the policy reaches 78 % of the test maps (3.8 s). Pure PPO stays below 10 %;
  it works only after imitation from a local expert that sees what the camera sees (98 %).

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
