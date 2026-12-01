"""RL on the bar forest: build the training maps once -> ``data/forest_maps/train.npz``.

    python projects/planning/scripts/rl_maps.py --processes 2      # ~10 min

``N_SEEDS`` maps per density from seeds ``SEED0``+ (``dronelab.planning.forest_env``), each
checked to be solvable as in P; stored per density as arrays of bars, start and goal.
"""

from __future__ import annotations

import argparse
from multiprocessing import get_context

import numpy as np

from dronelab.planning.forest import DENSITIES
from dronelab.planning.forest_env import MAPS, N_SEEDS, SEED0, map_arrays


def _job(job: tuple[int, str]) -> dict:
    return map_arrays(*job)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=2)
    args = ap.parse_args()
    out = {}
    with get_context("spawn").Pool(args.processes) as pool:
        for d in DENSITIES:
            maps = pool.map(_job, [(SEED0 + i, d) for i in range(N_SEEDS)], chunksize=10)
            for k in maps[0]:
                out[f"{d}_{k}"] = np.stack([m[k] for m in maps])
            print(d, "done", flush=True)
    MAPS.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(MAPS, **out)
    print("wrote", MAPS)


if __name__ == "__main__":
    main()
