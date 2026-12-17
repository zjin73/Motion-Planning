from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Callable

import numpy as np


@dataclass
class Node:
    q: np.ndarray
    parent: int


class RRTConnect:
    def __init__(
        self,
        lower: np.ndarray,
        upper: np.ndarray,
        state_valid: Callable[[np.ndarray], bool],
        *,
        step_size: float = 0.22,
        edge_resolution: float = 0.055,
        maximum_iterations: int = 3500,
        goal_bias: float = 0.08,
        rng: np.random.Generator,
    ):
        self.lower = np.asarray(lower, dtype=np.float64)
        self.upper = np.asarray(upper, dtype=np.float64)
        self.state_valid = state_valid
        self.step_size = float(step_size)
        self.edge_resolution = float(edge_resolution)
        self.maximum_iterations = int(maximum_iterations)
        self.goal_bias = float(goal_bias)
        self.rng = rng

    def edge_valid(self, start: np.ndarray, end: np.ndarray) -> bool:
        distance = float(np.linalg.norm(end - start))
        segments = max(1, int(math.ceil(distance / self.edge_resolution)))
        for index in range(1, segments + 1):
            q = start + (end - start) * (index / segments)
            if not self.state_valid(q):
                return False
        return True

    @staticmethod
    def _nearest(tree: list[Node], target: np.ndarray) -> int:
        points = np.stack([node.q for node in tree])
        return int(np.argmin(np.linalg.norm(points - target[None, :], axis=1)))

    def _extend(self, tree: list[Node], target: np.ndarray) -> tuple[str, int]:
        nearest_index = self._nearest(tree, target)
        nearest = tree[nearest_index].q
        delta = target - nearest
        distance = float(np.linalg.norm(delta))
        if distance <= 1.0e-12:
            return "reached", nearest_index
        new_q = target if distance <= self.step_size else nearest + delta * (self.step_size / distance)
        if not self.edge_valid(nearest, new_q):
            return "trapped", nearest_index
        tree.append(Node(new_q.copy(), nearest_index))
        return ("reached" if distance <= self.step_size else "advanced"), len(tree) - 1

    def _connect(self, tree: list[Node], target: np.ndarray) -> tuple[str, int]:
        while True:
            status, index = self._extend(tree, target)
            if status != "advanced":
                return status, index

    @staticmethod
    def _trace(tree: list[Node], index: int) -> list[np.ndarray]:
        result = []
        while index >= 0:
            result.append(tree[index].q)
            index = tree[index].parent
        return list(reversed(result))

    def plan(self, start: np.ndarray, goal: np.ndarray) -> tuple[np.ndarray | None, dict[str, float | int]]:
        start_time = time.perf_counter_ns()
        if not self.state_valid(start) or not self.state_valid(goal):
            return None, {"iterations": 0, "nodes": 0, "time_s": 0.0}
        if self.edge_valid(start, goal):
            return np.stack([start, goal]), {
                "iterations": 0,
                "nodes": 2,
                "time_s": (time.perf_counter_ns() - start_time) / 1.0e9,
            }
        tree_a = [Node(np.asarray(start, dtype=np.float64), -1)]
        tree_b = [Node(np.asarray(goal, dtype=np.float64), -1)]
        a_from_start = True
        for iteration in range(1, self.maximum_iterations + 1):
            if self.rng.random() < self.goal_bias:
                target = tree_b[0].q
            else:
                target = self.rng.uniform(self.lower, self.upper)
            status_a, index_a = self._extend(tree_a, target)
            if status_a != "trapped":
                status_b, index_b = self._connect(tree_b, tree_a[index_a].q)
                if status_b == "reached":
                    path_a = self._trace(tree_a, index_a)
                    path_b = self._trace(tree_b, index_b)
                    if a_from_start:
                        path = path_a + list(reversed(path_b))[1:]
                    else:
                        path = path_b + list(reversed(path_a))[1:]
                    return np.asarray(path), {
                        "iterations": iteration,
                        "nodes": len(tree_a) + len(tree_b),
                        "time_s": (time.perf_counter_ns() - start_time) / 1.0e9,
                    }
            tree_a, tree_b = tree_b, tree_a
            a_from_start = not a_from_start
        return None, {
            "iterations": self.maximum_iterations,
            "nodes": len(tree_a) + len(tree_b),
            "time_s": (time.perf_counter_ns() - start_time) / 1.0e9,
        }

    def shortcut(self, path: np.ndarray, attempts: int = 80) -> np.ndarray:
        result = [point.copy() for point in path]
        for _ in range(attempts):
            if len(result) <= 2:
                break
            i, j = sorted(self.rng.choice(len(result), size=2, replace=False).tolist())
            if j <= i + 1:
                continue
            if self.edge_valid(result[i], result[j]):
                result = result[: i + 1] + result[j:]
        return np.asarray(result)
