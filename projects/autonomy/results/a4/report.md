# A4 results (test seeds 1000-1019)

Success / median lap time of the successful flights [s] per scenario:

| scenario | A1 + INDI | A1 + LQI | A1+ + INDI | A2 (PPO) | A2, gate-noise training | A2, DR training | A2, DR + history |
|---|---:|---:|---:|---:|---:|---:|---:|
| nominal | 100% / 3.75 | 100% / 3.84 | 100% / 3.65 | 90% / 3.26 | 100% / 3.88 | 5% / 3.50 | 95% / 4.25 |
| mass_1.2 | 100% / 3.74 | 65% / 3.86 | 100% / 3.64 | 80% / 3.77 | 80% / 3.98 | 15% / 6.58 | 100% / 4.69 |
| wind_0.06 | 80% / 3.72 | 95% / 3.84 | 100% / 3.65 | 35% / 3.40 | 10% / 3.90 | 0% / nan | 55% / 4.30 |
| gust_0.02 | 90% / 3.75 | 95% / 3.85 | 100% / 3.65 | 75% / 3.54 | 75% / 3.91 | 15% / 6.06 | 85% / 4.45 |
| motor_0.05 | 80% / 3.72 | 45% / 3.75 | 20% / 3.05 | 80% / 3.31 | 95% / 3.82 | 10% / 4.58 | 100% / 4.32 |
| motor_0.1 | 0% / nan | 0% / nan | 0% / nan | 15% / 4.07 | 75% / 4.36 | 15% / 6.06 | 45% / 3.89 |
| noise_mid | 100% / 3.75 | 100% / 3.84 | 100% / 3.65 | 90% / 3.27 | 100% / 3.89 | 5% / 3.54 | 90% / 4.32 |
| combo_mid | 60% / 3.37 | 70% / 3.68 | 100% / 3.65 | 30% / 3.54 | 10% / 4.37 | 10% / 4.29 | 50% / 4.35 |
| gate_noise_0.03 | 95% / 3.78 | 100% / 3.85 | – | 90% / 3.26 | 100% / 3.87 | 10% / 4.90 | 95% / 4.24 |
| gate_noise_0.1 | 30% / 3.18 | 75% / 3.78 | – | 40% / 3.27 | 60% / 3.96 | 5% / 3.81 | 50% / 4.47 |

Paired lap time differences, nominal (both successful):

| comparison | n | median diff [s] | first faster | p | p (Holm) |
|---|---:|---:|---:|---:|---:|
| A2 (PPO) − A1 + INDI | 18 | -0.165 | 13/18 | 0.1815 | 0.3892 |
| A2 (PPO) − A1 + LQI | 18 | -0.193 | 13/18 | 0.1297 | 0.3892 |
| A2 (PPO) − A1+ + INDI | 18 | -0.073 | 11/18 | 0.4423 | 0.4423 |
| A2, gate-noise training − A1 + INDI | 20 | +0.220 | 7/20 | 0.0172 | 0.0687 |
| A2, gate-noise training − A2 (PPO) | 18 | +0.388 | 0/18 | 0.0000 | 0.0000 |
| A2, DR + history − A1 + INDI | 19 | +0.999 | 0/19 | 0.0000 | 0.0000 |
| A2, DR + history − A2 (PPO) | 17 | +1.068 | 0/17 | 0.0000 | 0.0001 |

Computing time:

| candidate | offline | online [ms / step] |
|---|---|---:|
| A1 + INDI | planning 8.8 ms per course (1 core) | 0.48 |
| A1 + LQI | planning 8.7 ms per course (1 core) | 0.29 |
| A1+ + INDI | planning 3449.6 ms per course (1 core) | 0.46 |
| A2 (PPO) | training 4.1 CPU-h (2 M steps, 2 cores) | 2.02 |
| A2, gate-noise training | training 4.2 CPU-h (2 M steps, 2 cores) | 2.31 |
| A2, DR training | training 3.8 CPU-h (2 M steps, 2 cores) | 1.85 |
| A2, DR + history | training 4.2 CPU-h (2 M steps, 2 cores) | 2.16 |
