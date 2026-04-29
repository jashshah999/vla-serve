from __future__ import annotations

import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ActionWaypoint:
    timestamp: float
    action: np.ndarray


class Interpolator(ABC):
    @abstractmethod
    def update(self, waypoints: list[ActionWaypoint]) -> None:
        ...

    @abstractmethod
    def query(self, t: float) -> Optional[np.ndarray]:
        ...

    @abstractmethod
    def reset(self) -> None:
        ...


class LinearInterpolator(Interpolator):
    def __init__(self):
        self._waypoints: list[ActionWaypoint] = []

    def update(self, waypoints: list[ActionWaypoint]) -> None:
        self._waypoints = sorted(waypoints, key=lambda w: w.timestamp)

    def query(self, t: float) -> Optional[np.ndarray]:
        if not self._waypoints:
            return None
        if len(self._waypoints) == 1:
            return self._waypoints[0].action.copy()

        if t <= self._waypoints[0].timestamp:
            return self._waypoints[0].action.copy()
        if t >= self._waypoints[-1].timestamp:
            return self._waypoints[-1].action.copy()

        for i in range(len(self._waypoints) - 1):
            t0 = self._waypoints[i].timestamp
            t1 = self._waypoints[i + 1].timestamp
            if t0 <= t <= t1:
                alpha = (t - t0) / (t1 - t0) if t1 != t0 else 0.0
                return (1 - alpha) * self._waypoints[i].action + alpha * self._waypoints[i + 1].action
        return self._waypoints[-1].action.copy()

    def reset(self) -> None:
        self._waypoints = []


class CubicSplineInterpolator(Interpolator):
    """Natural cubic spline through action waypoints, computed per-dimension."""

    def __init__(self):
        self._waypoints: list[ActionWaypoint] = []
        self._coeffs: Optional[list[np.ndarray]] = None  # per-segment [a, b, c, d] arrays
        self._ts: Optional[np.ndarray] = None

    def update(self, waypoints: list[ActionWaypoint]) -> None:
        self._waypoints = sorted(waypoints, key=lambda w: w.timestamp)
        self._coeffs = None
        if len(self._waypoints) >= 2:
            self._build_spline()

    def _build_spline(self) -> None:
        n = len(self._waypoints)
        ts = np.array([w.timestamp for w in self._waypoints])
        ys = np.stack([w.action for w in self._waypoints])  # (n, action_dim)
        self._ts = ts

        if n == 2:
            # Degenerate to linear
            h = ts[1] - ts[0]
            a = ys[0]
            d = ys[1]
            b = (d - a) / h if h > 0 else np.zeros_like(a)
            c = np.zeros_like(a)
            self._coeffs = [(a, b, c, np.zeros_like(a))]
            return

        h = np.diff(ts)
        action_dim = ys.shape[1]

        # Solve tridiagonal system for each dimension
        # Natural spline: second derivative = 0 at endpoints
        A = np.zeros((n, n))
        A[0, 0] = 1.0
        A[-1, -1] = 1.0
        for i in range(1, n - 1):
            A[i, i - 1] = h[i - 1]
            A[i, i] = 2 * (h[i - 1] + h[i])
            A[i, i + 1] = h[i]

        rhs = np.zeros((n, action_dim))
        for i in range(1, n - 1):
            rhs[i] = 3 * ((ys[i + 1] - ys[i]) / h[i] - (ys[i] - ys[i - 1]) / h[i - 1])

        c = np.linalg.solve(A, rhs)  # (n, action_dim)

        self._coeffs = []
        for i in range(n - 1):
            a_i = ys[i]
            c_i = c[i]
            c_next = c[i + 1]
            b_i = (ys[i + 1] - ys[i]) / h[i] - h[i] * (2 * c_i + c_next) / 3
            d_i = (c_next - c_i) / (3 * h[i])
            self._coeffs.append((a_i, b_i, c_i, d_i))

    def query(self, t: float) -> Optional[np.ndarray]:
        if not self._waypoints:
            return None
        if len(self._waypoints) == 1:
            return self._waypoints[0].action.copy()
        if self._coeffs is None:
            return self._waypoints[0].action.copy()

        t = np.clip(t, self._ts[0], self._ts[-1])

        # Find segment
        idx = np.searchsorted(self._ts, t, side="right") - 1
        idx = np.clip(idx, 0, len(self._coeffs) - 1)

        a, b, c, d = self._coeffs[idx]
        dt = t - self._ts[idx]
        return a + b * dt + c * dt**2 + d * dt**3

    def reset(self) -> None:
        self._waypoints = []
        self._coeffs = None
        self._ts = None


class ExponentialBlender(Interpolator):
    """Exponential weighted blending between old and new trajectories.

    When a new action chunk arrives, blend from the current action toward the
    new trajectory with exponential decay. This avoids hard switches and produces
    smooth, jerk-free transitions.
    """

    def __init__(self, blend_half_life: float = 0.1):
        self._blend_half_life = blend_half_life
        self._decay = np.log(2) / blend_half_life
        self._old_trajectory: Optional[list[ActionWaypoint]] = None
        self._new_trajectory: Optional[list[ActionWaypoint]] = None
        self._blend_start_time: Optional[float] = None
        self._linear = LinearInterpolator()
        self._old_linear = LinearInterpolator()

    def update(self, waypoints: list[ActionWaypoint]) -> None:
        if self._new_trajectory is not None:
            self._old_trajectory = self._new_trajectory
            self._old_linear.update(self._old_trajectory)
        self._new_trajectory = sorted(waypoints, key=lambda w: w.timestamp)
        self._linear.update(self._new_trajectory)
        if self._new_trajectory:
            self._blend_start_time = self._new_trajectory[0].timestamp

    def query(self, t: float) -> Optional[np.ndarray]:
        new_action = self._linear.query(t)
        if new_action is None:
            return None

        if self._old_trajectory is None or self._blend_start_time is None:
            return new_action

        old_action = self._old_linear.query(t)
        if old_action is None:
            return new_action

        elapsed = max(0.0, t - self._blend_start_time)
        # Weight on new trajectory: 1 - exp(-decay * elapsed)
        alpha = 1.0 - np.exp(-self._decay * elapsed)
        return (1 - alpha) * old_action + alpha * new_action

    def reset(self) -> None:
        self._old_trajectory = None
        self._new_trajectory = None
        self._blend_start_time = None
        self._linear.reset()
        self._old_linear.reset()
