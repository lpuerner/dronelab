import numpy as np
import pytest

from dronelab.core.tasks.gates import DRONE_RADIUS
from dronelab.planning.forest import MARGIN, Bars, Forest, _occupancy, make_forest
from dronelab.planning.search import astar, path_length, rrt_star, shortcut
from dronelab.planning.trajectory import (
    SMOOTH_CLEARANCE,
    _first_violation,
    flight_course,
    minsnap_coeffs,
    minsnap_eval,
)

# one vertical bar right on the straight line from start to goal
WALL = Bars(np.array([[0.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 3.0]]), np.array([0.3]))
START, GOAL = np.array([-3.5, 0.0, 1.5]), np.array([3.5, 0.0, 1.5])


def _forest():
    return Forest(0, "test", WALL, START, GOAL, _occupancy(WALL))


def test_bar_distance():
    assert np.isclose(WALL.distance(np.array([1.0, 0.0, 1.0])), 0.7)
    assert np.isclose(WALL.distance(np.array([0.0, 2.0, 5.0])), np.hypot(2.0, 2.0) - 0.3)
    assert WALL.hit(np.array([0.35, 0.0, 1.0])) and not WALL.hit(np.array([0.4, 0.0, 1.0]))


def test_forest_deterministic_and_free_ends():
    a, b = make_forest(40000, "sparse"), make_forest(40000, "sparse")
    assert np.array_equal(a.bars.a, b.bars.a) and np.array_equal(a.goal, b.goal)
    assert a.bars.distance(a.start) > DRONE_RADIUS + MARGIN
    assert a.bars.distance(a.goal) > DRONE_RADIUS + MARGIN


def test_astar_and_shortcut_avoid_the_bar():
    f = _forest()
    raw = astar(f)
    wp = shortcut(f, raw)
    assert np.allclose(wp[0], START) and np.allclose(wp[-1], GOAL)
    assert path_length(wp) <= path_length(raw) + 1e-9
    assert path_length(wp) > 7.0  # had to go around
    assert all(f.free_segment(p, q) for p, q in zip(wp[:-1], wp[1:], strict=True))


def test_rrt_star_finds_free_path():
    f = _forest()
    wp = rrt_star(f, 0, iters=1500)
    assert wp is not None and np.allclose(wp[-1], GOAL)
    assert all(f.free_segment(p, q) for p, q in zip(wp[:-1], wp[1:], strict=True))


def test_minsnap_hits_waypoints_rests_and_is_smooth():
    pts = np.array([[0.0, 0, 1], [1.0, 1, 1], [2.0, 0, 1.5], [3.0, 0, 1]])
    T = np.array([1.0, 1.5, 1.0])
    c = minsnap_coeffs(pts, T)
    edges = np.concatenate([[0.0], np.cumsum(T)])
    assert np.allclose(minsnap_eval(c, T, edges), pts, atol=1e-8)
    for r in (1, 2, 3):
        assert np.allclose(minsnap_eval(c, T, edges[[0, -1]], r), 0.0, atol=1e-8)
    for t in edges[1:-1]:  # continuity across the inner waypoints
        for r in (1, 2, 3, 4):
            lo, hi = minsnap_eval(c, T, np.array([t - 1e-6, t + 1e-6]), r)
            assert np.allclose(lo, hi, atol=1e-3)


def test_goal_plane_crossed_beside_the_window_is_a_violation():
    f = _forest()
    x = np.linspace(3.02, 4.52, 31)[:, None]
    through = np.hstack([x, np.zeros_like(x), np.full_like(x, 1.5)])
    beside = through + [0.0, 0.5, 0.0]
    assert _first_violation(f, through) is None
    assert _first_violation(f, beside) == 10  # first sample beyond x = 3.5 (3.52 m)


def test_flight_course_keeps_budget_and_clearance():
    f = _forest()
    wp = shortcut(f, astar(f))
    for be in ("spline", "minsnap", "minsnap_opt"):
        c = flight_course(f, wp, be, 0.5)
        assert c is not None
        ts = np.arange(0.0, c.profile.t_end, 0.01)
        ref = [c.reference(t) for t in ts]
        assert max(np.linalg.norm(r.acc) for r in ref) <= 0.5 * 9.81 * 1.05
        assert _first_violation(f, np.array([r.pos for r in ref])) is None
        assert f.bars.distance(np.array([r.pos for r in ref])).min() >= SMOOTH_CLEARANCE - 0.01


def test_ray_distances_match_the_bar_geometry():
    o = np.array([-1.0, 0.0, 1.5])
    dirs = np.array([[1.0, 0, 0], [-1.0, 0, 0], [0, 0, 1.0], [np.sqrt(0.5), np.sqrt(0.5), 0]])
    d = WALL.ray_distances(o, dirs, 3.0)
    assert np.isclose(d[0], 0.7)  # straight at the bar: 1 m minus radius 0.3
    assert np.allclose(d[1:3], 3.0)  # away from it, or up past it: nothing within range
    lying = Bars(np.array([[0.0, -1.0, 1.0]]), np.array([[0.0, 1.0, 1.0]]), np.array([0.1]))
    assert np.isclose(lying.ray_distances(np.array([0.0, -2.0, 1.0]),
                                          np.array([[0.0, 1.0, 0]]), 3.0)[0], 0.9)  # end cap


def test_room_rays_and_ceiling():
    from dronelab.planning.forest_env import CEILING, WithCeiling, room_ray_distances

    o = np.array([0.0, 0.0, 1.0])
    dirs = np.array([[0, 0, -1.0], [0, 0, 1.0], [1.0, 0, 0], [np.sqrt(0.75), 0, 0.5]])
    assert np.allclose(room_ray_distances(o, dirs, 3.0), [1.0, 2.0, 3.0, 3.0])  # 4 m capped
    assert np.isclose(room_ray_distances(o, dirs[3:], 5.0)[0], 4.0)  # (3 - 1) / sin 30 deg
    room = WithCeiling(WALL)
    assert np.isclose(room.distance(np.array([-2.0, 0.0, CEILING - 0.1])), 0.1)


def test_nearest_bar_distance_and_direction():
    d, u = WALL.nearest(np.array([-1.0, 0.2, 1.5]))
    assert np.isclose(d, WALL.distance(np.array([-1.0, 0.2, 1.5])))
    assert np.isclose(np.linalg.norm(u), 1.0) and u[0] > 0.9  # towards the bar at x = 0


@pytest.mark.sim
def test_forest_env_curriculum_and_crash_speed(monkeypatch):
    from dronelab.planning import forest_env
    from dronelab.planning.forest_env import ForestEnv

    f = make_forest(40000, "sparse")
    monkeypatch.setattr(forest_env, "_training_map", lambda i, d: (f.bars, f.start, f.goal))
    cur = [[0, ["sparse"]], [100, ["sparse", "mid"]]]
    env = ForestEnv(rays={"n_az": 4, "elev": [0.0], "range": 3.0}, curriculum=cur,
                    n_envs=2, t0=90, crash_v=4.0, w_approach=10.0)
    assert env.densities() == ["sparse"]
    env.reset()
    for _ in range(5):
        env.step(np.zeros(4, np.float32))
    assert env.densities() == ["sparse", "mid"]  # 90 + 2 x 5 steps
    env.reset()
    total, done, info = 0.0, False, {}
    while not done:
        _, r, te, tr, info = env.step(np.array([0.5, 0.0, 0.3, 0.0], np.float32))
        total, done = total + r, te or tr
    t = info["terms"]
    parts = ("progress", "rate", "dact", "near", "approach", "goal", "crash")
    assert np.isclose(total, sum(t[k] for k in parts))  # the logged terms add up to the reward
    assert t["crashed"] == 0.0 or t["crash"] <= -20.0 - 4.0 * t["end_speed"] ** 2 + 1e-9
    env.close()


@pytest.mark.sim
def test_forest_env_runs_and_is_deterministic(monkeypatch):
    from dronelab.planning import forest_env
    from dronelab.planning.forest_env import ForestEnv, obs_dim

    f = make_forest(40000, "sparse")  # instead of the precomputed training maps (data/)
    monkeypatch.setattr(forest_env, "_training_map", lambda i, d: (f.bars, f.start, f.goal))

    rays = {"n_az": 8, "elev": [0.0], "range": 3.0}
    runs = []
    for _ in range(2):
        env = ForestEnv(rays=rays, history=2)
        obs, _ = env.reset()
        assert obs.shape == (obs_dim(env.rays, 2),) == env.observation_space.shape
        out = [env.step(np.zeros(4, np.float32))[:3] for _ in range(20)]
        runs.append((obs, out))
        env.close()
    assert np.array_equal(runs[0][0], runs[1][0])
    assert all(np.array_equal(a[0], b[0]) and a[1] == b[1]
               for a, b in zip(runs[0][1], runs[1][1], strict=True))
