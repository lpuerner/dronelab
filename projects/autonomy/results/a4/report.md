# A4 results (test seeds 1000-1019)

Success / median lap time of the successful flights [s] per scenario:

| scenario | Planner + INDI | Planner + LQI | PPO | PPO, noisy gates | PPO, rnd dist | PPO, rnd dist + history |
|---|---:|---:|---:|---:|---:|---:|
| nominal | 100% / 3.75 | 100% / 3.84 | 90% / 3.26 | 100% / 3.88 | 5% / 3.50 | 95% / 4.25 |
| mass_1.2 | 100% / 3.74 | 65% / 3.86 | 80% / 3.77 | 80% / 3.98 | 15% / 6.58 | 100% / 4.69 |
| wind_0.06 | 80% / 3.72 | 95% / 3.84 | 35% / 3.40 | 10% / 3.90 | 0% / nan | 55% / 4.30 |
| gust_0.02 | 90% / 3.75 | 95% / 3.85 | 75% / 3.54 | 75% / 3.91 | 15% / 6.06 | 85% / 4.45 |
| motor_0.05 | 80% / 3.72 | 45% / 3.75 | 80% / 3.31 | 95% / 3.82 | 10% / 4.58 | 100% / 4.32 |
| motor_0.1 | 0% / nan | 0% / nan | 15% / 4.07 | 75% / 4.36 | 15% / 6.06 | 45% / 3.89 |
| noise_mid | 100% / 3.75 | 100% / 3.84 | 90% / 3.27 | 100% / 3.89 | 5% / 3.54 | 90% / 4.32 |
| combo_mid | 60% / 3.37 | 70% / 3.68 | 30% / 3.54 | 10% / 4.37 | 10% / 4.29 | 50% / 4.35 |
| gate_noise_0.03 | 95% / 3.78 | 100% / 3.85 | 90% / 3.26 | 100% / 3.87 | 10% / 4.90 | 95% / 4.24 |
| gate_noise_0.1 | 30% / 3.18 | 75% / 3.78 | 40% / 3.27 | 60% / 3.96 | 5% / 3.81 | 50% / 4.47 |

Paired lap time differences, nominal (both successful):

| comparison | n | median diff [s] | first faster | p | p (Holm) |
|---|---:|---:|---:|---:|---:|
| PPO − Planner + INDI | 18 | -0.165 | 13/18 | 0.1815 | 0.2595 |
| PPO − Planner + LQI | 18 | -0.193 | 13/18 | 0.1297 | 0.2595 |
| PPO, noisy gates − Planner + INDI | 20 | +0.220 | 7/20 | 0.0172 | 0.0515 |
| PPO, noisy gates − PPO | 18 | +0.388 | 0/18 | 0.0000 | 0.0000 |
| PPO, rnd dist + history − Planner + INDI | 19 | +0.999 | 0/19 | 0.0000 | 0.0000 |
| PPO, rnd dist + history − PPO | 17 | +1.068 | 0/17 | 0.0000 | 0.0001 |

Computing time:

| candidate | offline | online [ms / step] |
|---|---|---:|
| Planner + INDI | planning 14.0 ms per course (1 core) | 0.48 |
| Planner + LQI | planning 13.7 ms per course (1 core) | 0.29 |
| PPO | training 4.1 CPU-h (2 M steps, 2 cores) | 2.02 |
| PPO, noisy gates | training 4.2 CPU-h (2 M steps, 2 cores) | 2.31 |
| PPO, rnd dist | training 3.8 CPU-h (2 M steps, 2 cores) | 1.85 |
| PPO, rnd dist + history | training 4.2 CPU-h (2 M steps, 2 cores) | 2.16 |
