"""RL on the bar forest: imitation start (DAgger) for a PPO run with ``init_from``.

    python projects/planning/scripts/rl_imitation.py --variant rl_il2             # ~2.5 h
    python projects/planning/scripts/rl_imitation.py --variant rl_il2 --smoke     # ~5 min

The expert (``dronelab.planning.imitation``: planner + PID cascade; with a camera the local
expert, which knows only the bars the rays have seen) flies the training maps. Round i executes
the expert's action with probability ``BETAS[i]`` (falling in steps of 0.1), else the student's,
and labels every visited state with the expert's action (DAgger). After each round the student
is fitted on all data so far (``STEPS`` minibatches): the actor mean to the expert action (MSE),
the critic to the discounted returns scaled as VecNormalize scales the reward in PPO. Then the
student flies ``N_EVAL`` fixed training maps alone; the best round is kept.
Output in ``<out>/<variant>_s0/il/``: ``model.zip`` + ``vecnormalize.pkl`` (best round, the start
of the PPO run), ``last_model.zip``, ``log.json`` (per round: executed flights, student alone,
loss, time). Ray distances are stored as uint8 (1/255 of the range, 1.2 cm) to save memory.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "control" / "scripts"))
from train_rl import _hp, _make_env, _policy_kwargs  # noqa: E402

BETAS = [round(1.0 - 0.1 * i, 1) for i in range(11)] + [0.0]  # 1.0, 0.9, ..., 0.0, 0.0
EPISODES = 300  # per round
N_EVAL = 30  # student-alone flights per round, the same maps every round
STEPS, BATCH, LR = 4000, 256, 1e-3  # minibatch updates per round
W_OWN = 3.0  # loss weight of states where the student's action was executed (its own mistakes)
STREAM0, EVAL_STREAM = 500, 499  # episode streams (PPO training uses stream = seed)
ALL = 10**9  # t0 past every curriculum stage: the expert flies all densities


def _ray_mask(hp: dict, dim: int) -> np.ndarray:
    """Observation entries that are ray distances in [0, 1] (stored as uint8)."""
    from dronelab.planning.forest_env import RAYS, n_cam, sensor_dirs

    rays = {**RAYS, **hp["rays"]}
    m = np.zeros(dim, bool)
    m[3:3 + len(sensor_dirs(rays))] = True
    k = n_cam(rays) * (int(rays.get("stack", 1)) - 1)
    if k:
        m[dim - k:] = True
    return m


def _pack(obs: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.round(obs[:, mask] * 255).astype(np.uint8), obs[:, ~mask].astype(np.float32)


def _unpack(u8: np.ndarray, f32: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.empty((len(u8), len(mask)), np.float32)
    out[:, mask], out[:, ~mask] = u8 / 255.0, f32
    return out


class _Buffer:
    """Growing array without a full copy per round (keeps the memory peak low)."""

    def __init__(self, cap: int, width: int, dtype):
        self.a, self.n = np.empty((cap, width), dtype), 0

    def add(self, x: np.ndarray) -> None:
        if self.n + len(x) > len(self.a):
            self.a = np.concatenate([self.a, np.empty_like(self.a)])
        self.a[self.n:self.n + len(x)] = x.reshape(len(x), -1)
        self.n += len(x)

    def __getitem__(self, i):
        return self.a[:self.n][i]

    def __len__(self) -> int:
        return self.n


def _norm(obs: np.ndarray, rms) -> np.ndarray:
    return np.clip((obs - rms.mean) / np.sqrt(rms.var + 1e-8), -10.0, 10.0).astype(np.float32)


def _returns(rew: np.ndarray, gamma: float) -> np.ndarray:
    g, out = 0.0, np.empty_like(rew)
    for t in range(len(rew) - 1, -1, -1):
        g = rew[t] + gamma * g
        out[t] = g
    return out


def _job(job: tuple) -> dict:
    hp, model_path, rms, beta, stream, rank, n, n_eval = job
    import torch

    from dronelab.planning.imitation import rollout

    torch.set_num_threads(1)
    local = bool((hp.get("rays") or {}).get("cam"))
    student = None
    if model_path:
        from stable_baselines3 import PPO

        policy = PPO.load(model_path, device="cpu").policy

        def student(obs):
            a, _ = policy.predict(_norm(obs, rms), deterministic=True)
            return np.clip(a, -1.0, 1.0)

    def fly(stream, count, b):
        env = _make_env(rank, False, stream, hp, 1, ALL)
        rng = np.random.default_rng([stream, rank])
        eps = [e for _ in range(count) if (e := rollout(env, student, b, rng, local)) is not None]
        env.close()
        return eps

    eps = fly(stream, n, beta)
    for e in eps:  # compact: rays as uint8, discounted return instead of the rewards
        e["u8"], e["f32"] = _pack(e["obs"], _ray_mask(hp, e["obs"].shape[1]))
        del e["obs"]
        e["ret"] = _returns(e["rew"], hp["gamma"])
    ev = fly(EVAL_STREAM, n_eval, 0.0) if student is not None else []
    return {"eps": eps, "eval": [(e["reached"], bool(e["crash"])) for e in ev]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="projects/planning/configs/rl.yaml")
    ap.add_argument("--variant", default="rl_il2")
    ap.add_argument("--processes", type=int, default=2)
    ap.add_argument("--smoke", action="store_true", help="2 rounds x 4 episodes")
    args = ap.parse_args()
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.running_mean_std import RunningMeanStd
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    cfg = yaml.safe_load(open(args.config))
    hp = _hp(cfg, next(v for v in cfg["ablation"] if v["name"] == args.variant))
    out = Path(cfg["out"]) / (f"smoke_il_{args.variant}" if args.smoke else
                              f"{args.variant}_s0") / "il"
    out.mkdir(parents=True, exist_ok=True)
    betas, n_ep, n_eval, steps = ((BETAS[:2], 4, 4, 50) if args.smoke else
                                  (BETAS, EPISODES, N_EVAL, STEPS))

    venv = VecNormalize(DummyVecEnv([lambda: _make_env(99, False, STREAM0 - 2, hp, 1, ALL)]),
                        gamma=hp["gamma"])
    model = PPO("MlpPolicy", venv, device="cpu", seed=0, policy_kwargs=_policy_kwargs(hp))
    pol = model.policy
    opt = torch.optim.Adam(pol.parameters(), lr=LR)
    mask = _ray_mask(hp, venv.observation_space.shape[0])
    rms, ret_rms = RunningMeanStd(shape=venv.observation_space.shape), RunningMeanStd(shape=())
    cap = len(betas) * n_ep * 200  # ~150 steps per episode
    U8, F32 = _Buffer(cap, int(mask.sum()), np.uint8), _Buffer(cap, int((~mask).sum()), np.float32)
    ACT, RET = _Buffer(cap, 4, np.float32), _Buffer(cap, 1, np.float32)
    W = _Buffer(cap, 1, np.float32)
    log, best, model_path = [], -1.0, None
    rng = np.random.default_rng(0)
    per, per_eval = -(-n_ep // args.processes), -(-n_eval // args.processes)
    with get_context("spawn").Pool(args.processes) as pool:
        for it, beta in enumerate(betas):
            tic = time.time()
            res = pool.map(_job, [(hp, model_path, rms, beta, STREAM0 + it, r, per, per_eval)
                                  for r in range(args.processes)])
            eps = [e for r in res for e in r["eps"]]
            for e in eps:
                U8.add(e["u8"])
                F32.add(e["f32"])
                ACT.add(e["act"])
                RET.add(e["ret"])
                W.add(np.where(e["own"], W_OWN, 1.0).astype(np.float32))
                rms.update(_unpack(e["u8"], e["f32"], mask))
                ret_rms.update(e["ret"])  # shortcut: discounted returns instead of
                # VecNormalize's running return; same scale
            u8, f32, act, ret = U8, F32, ACT, RET
            ret_std = float(np.sqrt(ret_rms.var + 1e-8))
            torch.set_num_threads(args.processes)  # workers idle while fitting
            losses = []
            for _ in range(steps):
                i = rng.integers(len(act), size=BATCH)
                o = torch.as_tensor(_norm(_unpack(u8[i], f32[i], mask), rms))
                w = torch.as_tensor(W[i][:, 0])
                bc = (w * ((pol.get_distribution(o).distribution.mean
                            - torch.as_tensor(act[i])) ** 2).mean(1)).sum() / w.sum()
                v = ((pol.predict_values(o).squeeze(-1)
                      - torch.as_tensor(np.clip(ret[i][:, 0] / ret_std, -10, 10))) ** 2).mean()
                opt.zero_grad()
                (bc + 0.5 * v).backward()
                opt.step()
                losses.append(bc.item())
            model_path = str(out / "last_model.zip")
            model.save(model_path)
            row = {"round": it, "beta": beta, "episodes": len(eps), "samples": len(act),
                   "reached": float(np.mean([e["reached"] for e in eps])),
                   "crashed": float(np.mean([bool(e["crash"]) for e in eps])),
                   "bc_mse": float(np.mean(losses[-100:])), "minutes": (time.time() - tic) / 60}
            # the student alone on the eval maps: next round's jobs fly them with this model
            log.append(row)
            if it > 0:
                ev = [x for r in res for x in r["eval"]]
                log[-2]["student_reached"] = float(np.mean([x[0] for x in ev]))
                log[-2]["student_crashed"] = float(np.mean([x[1] for x in ev]))
                print(json.dumps(log[-2]), flush=True)
                if log[-2]["student_reached"] >= best:
                    best = log[-2]["student_reached"]
                    (out / "model.zip").write_bytes((out / "prev_model.zip").read_bytes())
                    (out / "vecnormalize.pkl").write_bytes((out / "prev_vn.pkl").read_bytes())
            (out / "prev_model.zip").write_bytes((out / "last_model.zip").read_bytes())
            venv.obs_rms, venv.ret_rms = rms, ret_rms
            venv.save(str(out / "prev_vn.pkl"))
            (out / "log.json").write_text(json.dumps(log, indent=1))
        # the last round's student alone
        res = pool.map(_job, [(hp, model_path, rms, 0.0, STREAM0 + 999, r, 0, per_eval)
                              for r in range(args.processes)])
    ev = [x for r in res for x in r["eval"]]
    log[-1]["student_reached"] = float(np.mean([x[0] for x in ev]))
    log[-1]["student_crashed"] = float(np.mean([x[1] for x in ev]))
    print(json.dumps(log[-1]), flush=True)
    if log[-1]["student_reached"] >= best:
        (out / "model.zip").write_bytes((out / "prev_model.zip").read_bytes())
        (out / "vecnormalize.pkl").write_bytes((out / "prev_vn.pkl").read_bytes())
    (out / "log.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
