"""P2 front ends: map -> collision-free waypoint path from start to goal.

* :func:`astar` – A* (Hart et al. 1968) on the inflated voxel grid, 26-neighbourhood, Euclidean
  heuristic (admissible) -> shortest path on the grid.
* :func:`rrt_star` – RRT* (Karaman & Frazzoli 2011) in continuous space, fixed number of
  iterations, fixed rewiring radius, collision checks against the exact bars.
* :func:`shortcut` – line-of-sight smoothing (Chiciudean & Oniga 2022), applied to both.
"""

from __future__ import annotations

import heapq
import itertools

import numpy as np

from dronelab.planning.forest import RES, SPACE, Z_FLY, Forest

_OFFSETS = np.array([d for d in itertools.product((-1, 0, 1), repeat=3) if any(d)])
_COSTS = np.linalg.norm(_OFFSETS, axis=1) * RES


def path_length(pts: np.ndarray) -> float:
    """Length [m] of the polyline through ``pts`` (k, 3)."""
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def astar(forest: Forest) -> np.ndarray | None:
    """Waypoints (k, 3) from start to goal of ``forest`` through free cell centres, or None."""
    occ = np.pad(forest.occ, 1, constant_values=True)  # border: no bounds checks needed
    shape = occ.shape
    strides = np.array([shape[1] * shape[2], shape[2], 1])
    nbr = (_OFFSETS @ strides).tolist()
    cost = _COSTS.tolist()
    flat = occ.ravel()
    s = int(np.dot(np.array(forest.cell(forest.start)) + 1, strides))
    g_idx = np.array(forest.cell(forest.goal)) + 1
    goal = int(np.dot(g_idx, strides))
    if flat[s] or flat[goal]:
        return None
    ii, jj, kk = np.unravel_index(np.arange(flat.size), shape)
    h = RES * np.sqrt((ii - g_idx[0]) ** 2 + (jj - g_idx[1]) ** 2 + (kk - g_idx[2]) ** 2)
    g = np.full(flat.size, np.inf)
    parent = np.full(flat.size, -1, np.int64)
    closed = np.zeros(flat.size, bool)
    g[s] = 0.0
    heap = [(h[s], s)]
    while heap:
        _, u = heapq.heappop(heap)
        if closed[u]:
            continue
        if u == goal:
            break
        closed[u] = True
        gu = g[u]
        for d, c in zip(nbr, cost, strict=True):
            v = u + d
            if flat[v] or closed[v]:
                continue
            gv = gu + c
            if gv < g[v]:
                g[v], parent[v] = gv, u
                heapq.heappush(heap, (gv + h[v], v))
    if parent[goal] < 0:
        return None
    cells = [goal]
    while cells[-1] != s:
        cells.append(int(parent[cells[-1]]))
    idx = np.array(np.unravel_index(np.array(cells[::-1]), shape)).T - 1
    pts = forest.center(idx)
    pts[0], pts[-1] = forest.start, forest.goal
    return pts


def shortcut(forest: Forest, pts: np.ndarray) -> np.ndarray:
    """Greedy line-of-sight smoothing: from each kept point jump to the farthest visible one.

    Args:
        forest: map (for the free-segment test).
        pts: waypoints (k, 3) from start to goal.
    """
    out, i = [pts[0]], 0
    while i < len(pts) - 1:
        j = len(pts) - 1
        while j > i + 1 and not forest.free_segment(pts[i], pts[j]):
            j -= 1
        out.append(pts[j])
        i = j
    return np.array(out)


def rrt_star(forest: Forest, seed: int = 0, iters: int = 5000, step: float = 0.5,
             radius: float = 1.0, goal_bias: float = 0.05) -> np.ndarray | None:
    """Waypoints (k, 3) from start to goal, or None if the goal was never connected.

    Args:
        forest: map.
        seed: extra seed, so several RRT* runs on the same map differ.
        iters: number of samples.
        step: maximal edge length [m].
        radius: rewiring radius [m].
        goal_bias: probability of sampling the goal.
    """
    rng = np.random.default_rng([forest.seed, seed, 777])
    lo = np.array([SPACE[0, 0], SPACE[1, 0], Z_FLY[0]])
    hi = np.array([SPACE[0, 1], SPACE[1, 1], Z_FLY[1]])
    nodes = np.empty((iters + 1, 3))
    cost = np.empty(iters + 1)
    parent = np.full(iters + 1, -1)
    children: list[list[int]] = [[]]
    nodes[0], cost[0], n = forest.start, 0.0, 1
    for _ in range(iters):
        x = forest.goal if rng.random() < goal_bias else rng.uniform(lo, hi)
        d = np.linalg.norm(nodes[:n] - x, axis=1)
        i = int(np.argmin(d))
        new = nodes[i] + (x - nodes[i]) * min(1.0, step / max(d[i], 1e-9))
        if not forest.free_segment(nodes[i], new):
            continue
        dn = np.linalg.norm(nodes[:n] - new, axis=1)
        near = np.nonzero(dn < radius)[0]
        best = i
        for j in near[np.argsort(cost[near] + dn[near])]:  # cheapest visible parent
            if j == i or forest.free_segment(nodes[j], new):
                best = int(j)
                break
        nodes[n], cost[n], parent[n] = new, cost[best] + dn[best], best
        children[best].append(n)
        children.append([])
        for j in near:  # rewire through the new node
            c = cost[n] + dn[j]
            if c < cost[j] - 1e-9 and forest.free_segment(new, nodes[j]):
                children[parent[j]].remove(j)
                parent[j] = n
                children[n].append(int(j))
                delta, stack = cost[j] - c, [int(j)]
                while stack:  # propagate the saving to the subtree
                    k = stack.pop()
                    cost[k] -= delta
                    stack.extend(children[k])
        n += 1
    dg = np.linalg.norm(nodes[:n] - forest.goal, axis=1)
    cand = [(cost[j] + dg[j], j) for j in np.nonzero(dg < radius)[0]
            if forest.free_segment(nodes[j], forest.goal)]
    if not cand:
        return None
    j = min(cand)[1]
    path = [forest.goal] if dg[j] > 1e-9 else []  # the goal itself may be a node
    while j >= 0:
        path.append(nodes[j])
        j = parent[j]
    return np.array(path[::-1])
