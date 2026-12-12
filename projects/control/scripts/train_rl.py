"""R3: train the PPO tracking policy (resumable).

    python projects/control/scripts/train_rl.py --stage smoke --steps 100000   # throughput
    python projects/control/scripts/train_rl.py --stage all                    # search, final, dr

Stages: ``search`` (every configuration of the config, seed 0, ``steps_search``), ``final``
(best search configuration by validation J, ``seeds_final`` x ``steps_final``), ``dr`` (best
configuration with domain randomisation, ``steps_dr``), ``ablation`` (best configuration with
the changes of ``ablation``, seed 0, ``steps_ablation``), ``all`` = search, final, dr. A run whose
``info.json`` exists is skipped; an interrupted run continues from its last checkpoint
(``data/rl_checkpoints/``). Every run is validated on the 40 validation episodes of the tuning
protocol; ``info.json`` holds J, wall time and CPU-h. The benchmark parameter sets
(``tuning_real/ppo*/``) come from the best checkpoint, see ``eval_rl_checkpoints.py``.
"""

from __future__ import annotations

import argparse
import csv
import functools
import json
import os
import time
from pathlib import Path

import yaml

OUT = Path("projects/control/results/rl")
CKPT = Path("data/rl_checkpoints")
CKPT_EVERY = 100_000  # [steps]


def _make_env(rank: int, randomize: bool, stream: int, hp: dict, n_envs: int = 1, t0: int = 0):
    """R3 tracking environment, (``env: gates``) the A2 gate-racing environment or
    (``env: forest``) the bar-forest environment of the planning subproject (``t0``: the step a
    resumed run starts at, for its curriculum)."""
    if hp.get("env") == "forest":
        from dronelab.planning.forest_env import ForestEnv

        return ForestEnv(rank=rank, stream=stream, randomize=randomize, rays=hp.get("rays"),
                         history=hp.get("history", 0), w_near=hp.get("w_near", 0.0),
                         crash_v=hp.get("crash_v", 0.0), w_approach=hp.get("w_approach", 0.0),
                         curriculum=hp.get("curriculum"), n_envs=n_envs, t0=t0,
                         **{k: hp[k] for k in ("goal_bonus", "w_time", "timeout_penalty",
                                               "w_align", "yaw_follow") if k in hp})
    if hp.get("env") == "gates":
        from dronelab.autonomy.gate_env import GateEnv

        return GateEnv(rank=rank, stream=stream, randomize=randomize,
                       gate_noise=hp.get("gate_noise", 0.0), history=hp.get("history", 0))
    from dronelab.control.rl_env import W_DACT, TrackingEnv

    return TrackingEnv(rank=rank, randomize=randomize, stream=stream,
                       w_dact=hp.get("w_dact", W_DACT), objective=hp.get("objective", "r3"),
                       action_tau=hp.get("action_tau", 0.0), residual=hp.get("residual", 0.0))


def _lr(hp: dict):
    """Constant learning rate, or (``lr_linear``) linear decay to 0 over the run.
    shortcut: after a resume the decay restarts from the full rate, fine for uninterrupted runs."""
    lr = hp["learning_rate"]
    return (lambda progress_remaining: lr * progress_remaining) if hp.get("lr_linear") else lr


def _policy_kwargs(hp: dict) -> dict:
    if hp.get("cnn"):  # forest policy with a CNN on the camera images
        from dronelab.planning.forest_net import policy_kwargs

        return policy_kwargs(hp)
    return {"net_arch": list(hp["net"]), "log_std_init": hp["log_std_init"]}


def _hp(cfg: dict, variant: dict) -> dict:
    return {**cfg["base"], **{k: v for k, v in variant.items()
                              if k not in ("name", "seed", "randomize", "steps")}}


def train(cfg: dict, run: str, hp: dict, steps: int, seed: int, randomize: bool) -> dict:
    """Train one run (or finish it from its last checkpoint) and validate it."""
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

    out, ckpt = _out(cfg) / run, CKPT / cfg["name"] / run
    if (out / "info.json").exists():
        info = json.loads((out / "info.json").read_text())
        if info["steps"] >= steps:
            return info  # done; a larger ``steps`` continues it from its last checkpoint
    out.mkdir(parents=True, exist_ok=True)
    ckpt.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    n = cfg["n_envs"]
    models = sorted(ckpt.glob("model_*_steps.zip"), key=lambda p: int(p.stem.split("_")[1]))
    t0 = int(models[-1].stem.split("_")[1]) if models else 0
    venv = VecMonitor(SubprocVecEnv([functools.partial(_make_env, i, randomize, seed, hp, n, t0)
                                     for i in range(n)], start_method="spawn"))
    t_prev = json.loads((ckpt / "time.json").read_text())["wall_s"] if models else 0.0
    if models:  # resume
        last = models[-1]
        venv = VecNormalize.load(str(last.with_name(
            last.name.replace("model_", "model_vecnormalize_").replace(".zip", ".pkl"))), venv)
        model = PPO.load(str(last), env=venv, device="cpu")
        print(f"[{run}] resume at {model.num_timesteps} steps", flush=True)
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, gamma=hp["gamma"])
        model = PPO(
            "MlpPolicy", venv, seed=seed, device="cpu", verbose=0,
            learning_rate=_lr(hp), n_steps=hp["n_steps"], target_kl=hp.get("target_kl"),
            batch_size=hp["batch_size"], n_epochs=hp["n_epochs"], gamma=hp["gamma"],
            gae_lambda=hp["gae_lambda"], clip_range=hp["clip_range"], ent_coef=hp["ent_coef"],
            use_sde=hp.get("use_sde", False), sde_sample_freq=hp.get("sde_sample_freq", -1),
            policy_kwargs=_policy_kwargs(hp))
        if hp.get("init_from"):  # start from an imitation policy (planning rl_imitation.py)
            import pickle

            src = Path(hp["init_from"])
            model.policy.load_state_dict(PPO.load(src / "model.zip", device="cpu")
                                         .policy.state_dict())
            with open(src / "vecnormalize.pkl", "rb") as f:
                norm = pickle.load(f)
            venv.obs_rms, venv.ret_rms = norm.obs_rms, norm.ret_rms
            print(f"[{run}] initialised from {src}", flush=True)
    log = out / "progress.csv"  # SB3's csv logger overwrites it: keep the rows up to the resume
    old = [r for r in csv.DictReader(log.open())
           if int(r["time/total_timesteps"]) <= model.num_timesteps] if log.exists() else []
    from stable_baselines3.common.logger import configure

    model.set_logger(configure(str(out), ["csv"]))
    cb = CheckpointCallback(max(CKPT_EVERY // n, 1), str(ckpt), "model",
                            save_vecnormalize=True)
    tic = time.time()

    class _Clock(BaseCallback):  # keeps the wall time across resumes
        def _on_step(self) -> bool:
            if self.n_calls % cb.save_freq == 0:
                (ckpt / "time.json").write_text(json.dumps({"wall_s": t_prev + time.time() - tic}))
            return True

    class _Terms(BaseCallback):  # episode sums of the reward terms (envs that report "terms")
        def _on_rollout_start(self) -> None:
            self.eps: list[dict] = []

        def _on_step(self) -> bool:
            self.eps += [i["terms"] for i in self.locals["infos"] if "terms" in i]
            return True

        def _on_rollout_end(self) -> None:
            for k in self.eps[0] if self.eps else []:
                self.logger.record(f"terms/{k}", sum(e[k] for e in self.eps) / len(self.eps))

    model.learn(steps - model.num_timesteps, callback=[cb, _Clock(), _Terms()],
                reset_num_timesteps=False)
    wall = t_prev + time.time() - tic
    if old:
        model.logger.close()
        new = list(csv.DictReader(log.open()))
        keys = list(dict.fromkeys([*old[0], *(new[0] if new else {})]))
        with log.open("w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(old + new)
    model.save(out / "model.zip")
    venv.save(str(out / "vecnormalize.pkl"))
    venv.close()
    info = {"run": run, "hp": hp, "seed": seed, "randomize": randomize, "steps": steps,
            "wall_h": wall / 3600, "cpu_h": wall / 3600 * n,  # n env workers busy throughout
            "steps_per_s": steps / wall,
            **validate(out, hp)}
    (out / "info.json").write_text(json.dumps(info, indent=2))
    print(f"[{run}] done: J {info['J']:.3f}, {info['steps_per_s']:.0f} steps/s", flush=True)
    return info


def validate(out: Path, hp: dict) -> dict:
    """R3: objective J on the tuning protocol's validation episodes; A2 (``env: gates``): the
    race score on the validation gate courses (``dronelab.autonomy.race``); ``env: forest``:
    the same score on the P validation maps (``dronelab.planning.forest_env``)."""
    from dronelab.core.eval.parallel import EpisodePool

    gains = {"model": str(out / "model.zip"), "vecnormalize": str(out / "vecnormalize.pkl"),
             "action_tau": hp.get("action_tau", 0.0), "residual": hp.get("residual", 0.0),
             "history": hp.get("history", 0), "rays": hp.get("rays"),
             "yaw_follow": hp.get("yaw_follow", 0.0)}
    if hp.get("env") == "forest":
        from dronelab.planning.forest_env import forest_score, validation_specs

        with EpisodePool(2) as pool:
            return forest_score(pool.map(validation_specs("ppo_forest", gains)))
    if hp.get("env") == "gates":
        from dronelab.autonomy.race import race_score, validation_specs

        with EpisodePool(2) as pool:
            return race_score(pool.map(validation_specs("ppo_gates", gains)))
    from dronelab.control.tuning.protocol import objective_value, validation_episodes

    with EpisodePool(2) as pool:
        rows = pool.map(validation_episodes("ppo", gains))
    return objective_value(rows)


def _out(cfg: dict) -> Path:
    return Path(cfg.get("out", OUT / cfg["name"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="projects/control/configs/rl/r3.yaml")
    ap.add_argument("--stage", default="all",
                    choices=["smoke", "search", "final", "dr", "ablation", "all"])
    ap.add_argument("--steps", type=int, default=100_000, help="smoke only")
    ap.add_argument("--variant", default=None,
                    help="smoke / ablation: only this ablation entry (by name)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    if args.stage == "smoke":
        v = next((v for v in cfg["ablation"] if v["name"] == args.variant), {})
        name = f"smoke_{args.steps}" + (f"_{args.variant}" if args.variant else "")
        info = train(cfg, name, _hp(cfg, v), args.steps, 0, bool(v.get("randomize", False)))
        print(json.dumps(info, indent=2))
        return
    search = []
    if args.stage != "smoke":
        for v in cfg.get("search", []):
            if args.stage in ("search", "all") or (_out(cfg) / f"search_{v['name']}"
                                                  / "info.json").exists():
                search.append(train(cfg, f"search_{v['name']}", _hp(cfg, v),
                                    cfg["steps_search"], 0, False))
    if args.stage == "search":
        return
    if search:
        best = min(search, key=lambda i: i["J"])
        print(f"best configuration: {best['run']} (J {best['J']:.3f})", flush=True)
    else:  # no search stage (A2): the base configuration
        best = {"hp": cfg["base"]}
    if args.stage in ("final", "all"):
        for s in cfg["seeds_final"]:
            train(cfg, f"final_s{s}", best["hp"], cfg["steps_final"], s, False)
    if args.stage in ("dr", "all"):
        for s in cfg["seeds_dr"]:
            train(cfg, f"dr_s{s}", best["hp"], cfg["steps_dr"], s, True)
    if args.stage == "ablation":
        for v in cfg["ablation"]:
            if args.variant and v["name"] != args.variant:
                continue
            s = v.get("seed", 0)
            train(cfg, f"{cfg.get('prefix', 'abl_')}{v['name']}_s{s}", _hp({"base": best["hp"]}, v),
                  v.get("steps", cfg["steps_ablation"]), s, bool(v.get("randomize", False)))


if __name__ == "__main__":
    main()
