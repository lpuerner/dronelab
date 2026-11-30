"""Tests for the A2 gate-racing environment and its benchmark wrapper (need PyBullet)."""

import numpy as np
import pytest

from dronelab.autonomy.gate_env import CRASH_PENALTY, GATE_BONUS, OBS_DIM, GateEnv

pytestmark = pytest.mark.sim


@pytest.fixture(scope="module")
def env():
    e = GateEnv(rank=0)
    yield e
    e.close()


def _place(env, pos, vel):
    """Put the drone at ``pos`` with ``vel``, level, and restart the gate bookkeeping."""
    env.state = env.be.reset(np.asarray(pos, float), seed=0, init_vel=np.asarray(vel, float))
    env.d_prev = env._dist(env.state.pos)


# Shapes, and the same course sequence for the same (stream, rank).
def test_reset_and_determinism(env):
    env.n_episodes = 0
    o1, _ = env.reset()
    assert o1.shape == (OBS_DIM,) and env.course.family == "gates" and env.t0 == 0.0
    o, r, *_ = env.step(np.zeros(4))
    assert o.shape == (OBS_DIM,) and np.isfinite(r)
    env.n_episodes = 0
    o2, _ = env.reset()
    assert np.allclose(o1, o2)


# Flying through the centre of the first gate gives the gate bonus and advances the next gate.
def test_gate_pass_bonus(env):
    env.reset()
    g = env.course.gates[0]
    _place(env, g.center - 0.05 * g.normal, 2.0 * g.normal)
    rewards = []
    for _ in range(5):
        _, r, term, _, info = env.step(np.zeros(4))
        rewards.append(r)
        if info["gates"] == 1:
            break
    assert info["gates"] == 1 and max(rewards) > GATE_BONUS - 1 and not term


# Touching a frame bar is a crash: penalty and episode end.
def test_frame_hit_crashes(env):
    env.reset()
    g = env.course.gates[0]
    bar = g.center + (g.width / 2 + g.bar / 2) * g.lateral  # on the side bar
    _place(env, bar - 0.1 * g.normal, 1.0 * g.normal)
    for _ in range(10):
        _, r, term, _, info = env.step(np.zeros(4))
        if term:
            break
    assert term and info["crash"] == "gate_frame" and r < -CRASH_PENALTY + 2


# The benchmark wrapper builds the same observation as the environment.
def test_wrapper_observation_matches(env, tmp_path):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from dronelab.autonomy.gate_env import gate_observation
    from dronelab.control import make_controller

    venv = VecNormalize(DummyVecEnv([lambda: GateEnv(rank=1)]))
    PPO("MlpPolicy", venv, n_steps=64, batch_size=32, device="cpu").save(tmp_path / "m.zip")
    venv.save(str(tmp_path / "vn.pkl"))
    venv.close()
    gains = {"model": str(tmp_path / "m.zip"), "vecnormalize": str(tmp_path / "vn.pkl")}
    ctrl = make_controller("ppo_gates", env.p, env.dt, gains)
    env.reset()
    ctrl.reset()
    ctrl.set_course(env.course)
    s = env.be.observe()
    ctrl.act(s, env.course.reference(0.0))
    assert ctrl.tracker.next == 0
    assert np.allclose(gate_observation(s, env.course.gates, 0, np.zeros(4)), env._obs(s))


# Gate noise moves only the observed gates; the course (collisions, passes) stays exact.
def test_gate_noise_only_observed():
    e = GateEnv(rank=0, gate_noise=0.03)
    try:
        e.reset()
        pairs = zip(e.seen, e.course.gates, strict=True)
        d = [np.linalg.norm(a.center - b.center) for a, b in pairs]
        assert 0 < max(d) < 0.2 and e.tracker.gates[0] is e.course.gates[0]
    finally:
        e.close()


def test_seen_course_moves_gates_and_path():
    from dronelab.autonomy.race import seen_course
    from dronelab.core.tasks.courses import make_course

    c = make_course("gates", 1.0, 1000)
    s = seen_course(c, 0.1, 1000)
    d = np.array([g.center - t.center for g, t in zip(s.gates, c.gates, strict=True)])
    assert 0 < np.abs(d).max() < 0.5
    for g in s.gates:  # the re-drawn spline passes through the moved centres
        assert np.linalg.norm(s.path.pos - g.center, axis=1).min() < 0.01
    assert seen_course(c, 0.1, 1000).gates[0].center == pytest.approx(s.gates[0].center)


def test_history_observation_matches_wrapper():
    """Env and benchmark wrapper build the same history; it holds the previous steps."""
    from dronelab.autonomy.gate_env import HIST_FEATURES, History

    h = History(2)
    o1, o2 = np.arange(41, dtype=np.float32), np.arange(41, dtype=np.float32) + 100
    a = h(o1)
    assert a.shape == (41 + 2 * HIST_FEATURES,) and not a[41:].any()
    b = h(o2)
    assert b[41:48] == pytest.approx(np.r_[o1[24:27], o1[-4:]]) and not b[48:].any()
    env = GateEnv(history=4)
    obs, _ = env.reset()
    assert obs.shape == env.observation_space.shape == (41 + 4 * HIST_FEATURES,)
    obs, *_ = env.step(np.zeros(4, np.float32))
    assert obs[41:48].any() and not obs[48:].any()
