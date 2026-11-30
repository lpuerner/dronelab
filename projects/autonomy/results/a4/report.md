# A4 results (test seeds 1000-1019)

Success / median lap time of the successful flights [s] per scenario:

| scenario | A1 + INDI | A1 + LQI | A1+ + INDI | A2 (PPO) | A2, gate-noise training |
|---|---:|---:|---:|---:|---:|
| nominal | 100% / 3.75 | 100% / 3.84 | 100% / 3.65 | 90% / 3.26 | 100% / 3.88 |
| mass_1.2 | 100% / 3.74 | 65% / 3.86 | 100% / 3.64 | 80% / 3.77 | 80% / 3.98 |
| wind_0.06 | 80% / 3.72 | 95% / 3.84 | 100% / 3.65 | 35% / 3.40 | 10% / 3.90 |
| gust_0.02 | 90% / 3.75 | 95% / 3.85 | 100% / 3.65 | 75% / 3.54 | 75% / 3.91 |
| motor_0.05 | 80% / 3.72 | 45% / 3.75 | 20% / 3.05 | 80% / 3.31 | 95% / 3.82 |
| motor_0.1 | 0% / nan | 0% / nan | 0% / nan | 15% / 4.07 | 75% / 4.36 |
| noise_mid | 100% / 3.75 | 100% / 3.84 | 100% / 3.65 | 90% / 3.27 | 100% / 3.89 |
| combo_mid | 60% / 3.37 | 70% / 3.68 | 100% / 3.65 | 30% / 3.54 | 10% / 4.37 |
| gate_noise_0.03 | 95% / 3.78 | 100% / 3.85 | – | 90% / 3.26 | 100% / 3.87 |
| gate_noise_0.1 | 30% / 3.18 | 75% / 3.78 | – | 40% / 3.27 | 60% / 3.96 |

Paired lap time differences, nominal (both successful):

| comparison | n | median diff [s] | first faster | p | p (Holm) |
|---|---:|---:|---:|---:|---:|
| A2 (PPO) − A1 + INDI | 18 | -0.165 | 13/18 | 0.1815 | 0.3892 |
| A2 (PPO) − A1 + LQI | 18 | -0.193 | 13/18 | 0.1297 | 0.3892 |
| A2 (PPO) − A1+ + INDI | 18 | -0.073 | 11/18 | 0.4423 | 0.4423 |
| A2, gate-noise training − A1 + INDI | 20 | +0.220 | 7/20 | 0.0172 | 0.0687 |
| A2, gate-noise training − A2 (PPO) | 18 | +0.388 | 0/18 | 0.0000 | 0.0000 |

Computing time:

| candidate | offline | online [ms / step] |
|---|---|---:|
| A1 + INDI | planning 9.5 ms per course (1 core) | 0.48 |
| A1 + LQI | planning 10.5 ms per course (1 core) | 0.29 |
| A1+ + INDI | planning 3568.1 ms per course (1 core) | 0.46 |
| A2 (PPO) | training 4.1 CPU-h (2 M steps, 2 cores) | 2.02 |
| A2, gate-noise training | training 4.2 CPU-h (2 M steps, 2 cores) | 2.31 |
