# P results (test maps 41000-41019 per density, nominal)

| candidate | budget [g] | goal reached | sparse / mid / dense | median time to goal [s] | sparse / mid / dense [s] | min. clearance median [cm] | failures |
|---|---:|---:|---|---:|---|---:|---|
| RRT* + spline + LQI | 0.6 | 93% | 100% / 85% / 95% | 2.46 | 2.06 / 2.73 / 2.81 | 16.1 | goal_missed 2, obstacle 2 |
| RRT* + min-snap opt. + INDI | 0.7 | 88% | 100% / 80% / 85% | 2.65 | 2.30 / 2.78 / 2.94 | 13.7 | obstacle 7 |
| RRT* + min-snap opt. + LQI | 0.7 | 98% | 100% / 100% / 95% | 2.69 | 2.30 / 2.84 / 2.94 | 15.4 | obstacle 1 |
| RRT* + spline + INDI | 0.5 | 95% | 100% / 95% / 90% | 2.71 | 2.21 / 2.77 / 2.98 | 15.7 | obstacle 3 |
| A* + min-snap opt. + LQI | 0.7 | 98% | 100% / 100% / 95% | 2.77 | 2.43 / 2.72 / 3.04 | 14.5 | obstacle 1 |
| A* + spline + LQI | 0.5 | 100% | 100% / 100% / 100% | 2.79 | 2.31 / 2.52 / 3.24 | 14.9 | – |
| A* + min-snap opt. + INDI | 0.6 | 98% | 100% / 100% / 95% | 3.08 | 2.60 / 3.06 / 3.46 | 13.4 | obstacle 1 |
| A* + spline + INDI | 0.4 | 100% | 100% / 100% / 100% | 3.17 | 2.59 / 2.85 / 3.61 | 14.3 | – |
| A* + min-snap + LQI | 0.8 | 97% | 100% / 100% / 90% | 5.39 | 5.17 / 5.43 / 5.66 | 14.1 | obstacle 1, tilt 1 |
| RRT* + min-snap + LQI | 0.8 | 100% | 100% / 100% / 100% | 5.40 | 5.21 / 5.47 / 5.53 | 14.9 | – |
| A* + min-snap + INDI | 0.8 | 98% | 100% / 100% / 95% | 5.40 | 5.17 / 5.47 / 5.71 | 13.7 | obstacle 1 |
| RRT* + min-snap + INDI | 0.8 | 98% | 100% / 95% / 100% | 5.40 | 5.21 / 5.44 / 5.54 | 14.0 | obstacle 1 |

Front ends (all 120 maps; RRT*: 5 seeds per map):

| front end | density | failed | search + shortcut [s] | raw / straight | smoothed / straight | waypoints | turning [deg] |
|---|---|---:|---:|---:|---:|---:|---:|
| A* | sparse | 0% | 0.41 | 1.086 | 1.017 | 4 | 50 |
| A* | mid | 0% | 0.44 | 1.099 | 1.040 | 5 | 89 |
| A* | dense | 0% | 0.53 | 1.116 | 1.049 | 7 | 155 |
| RRT* | sparse | 0% | 6.84 | 1.029 | 1.015 | 4 | 36 |
| RRT* | mid | 0% | 7.64 | 1.057 | 1.042 | 6 | 88 |
| RRT* | dense | 0% | 8.09 | 1.086 | 1.070 | 7 | 128 |

RRT* path length spread over the 5 seeds per map (max − min) / min, median: 2.3%.

Back end time incl. repair at 0.6 g, median [s] (15 test maps):

| | spline | min-snap | min-snap opt. |
|---|---:|---:|---:|
| A* | 0.097 | 0.259 | 1.371 |
| RRT* | 0.043 | 0.119 | 0.791 |

Spline + LQI, RRT* − A* per map (n = 56): median Δlength +0.064 m, Δturning -3°, Δtime -0.250 s; Spearman(Δlength, Δtime) = 0.18 (p 0.19), Spearman(Δturning, Δtime) = 0.86 (p 2.6e-17).

Paired time-to-goal differences (maps both reached, Wilcoxon, Holm):

| comparison | n | median diff [s] | first faster | p | p (Holm) |
|---|---:|---:|---:|---:|---:|
| RRT* + spline + LQI − A* + spline + LQI | 56 | -0.250 | 44/56 | 6.8e-06 | 2e-05 |
| RRT* + spline + INDI − A* + spline + INDI | 57 | -0.333 | 47/57 | 2.8e-06 | 1.1e-05 |
| RRT* + min-snap opt. + LQI − A* + min-snap opt. + LQI | 58 | -0.083 | 31/58 | 0.099 | 0.099 |
| A* + min-snap opt. + LQI − A* + spline + LQI | 59 | +0.083 | 16/59 | 0.00059 | 0.0012 |
| RRT* + min-snap opt. + LQI − RRT* + spline + LQI | 55 | +0.250 | 1/55 | 1.7e-09 | 8.4e-09 |
| A* + min-snap opt. + LQI − A* + min-snap + LQI | 57 | -2.708 | 57/57 | 5.1e-11 | 3.6e-10 |
| A* + spline + LQI − A* + spline + INDI | 60 | -0.333 | 60/60 | 1.6e-11 | 1.3e-10 |
| RRT* + spline + LQI − RRT* + spline + INDI | 53 | -0.229 | 53/53 | 2.3e-10 | 1.4e-09 |
