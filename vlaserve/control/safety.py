from __future__ import annotations

import time
import threading
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Callable


@dataclass
class SafetyLimits:
    joint_limits: Optional[np.ndarray] = None     # (n_joints, 2) [min, max] radians
    velocity_limits: Optional[np.ndarray] = None   # (n_joints,) rad/s
    acceleration_limits: Optional[np.ndarray] = None  # (n_joints,) rad/s^2
    workspace_bounds: Optional[np.ndarray] = None  # (3, 2) [min, max] for xyz


# UR5e: 6-DOF, limits from UR datasheet
UR5E_LIMITS = SafetyLimits(
    joint_limits=np.array([
        [-2 * np.pi, 2 * np.pi],
        [-2 * np.pi, 2 * np.pi],
        [-2 * np.pi, 2 * np.pi],
        [-2 * np.pi, 2 * np.pi],
        [-2 * np.pi, 2 * np.pi],
        [-2 * np.pi, 2 * np.pi],
    ]),
    velocity_limits=np.array([3.14, 3.14, 3.14, 6.28, 6.28, 6.28]),
    acceleration_limits=np.array([40.0, 40.0, 40.0, 40.0, 40.0, 40.0]),
)

# Franka Panda: 7-DOF
FRANKA_LIMITS = SafetyLimits(
    joint_limits=np.array([
        [-2.8973, 2.8973],
        [-1.7628, 1.7628],
        [-2.8973, 2.8973],
        [-3.0718, -0.0698],
        [-2.8973, 2.8973],
        [-0.0175, 3.7525],
        [-2.8973, 2.8973],
    ]),
    velocity_limits=np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61]),
    acceleration_limits=np.array([15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0]),
)

# SO-100: 6-DOF low-cost arm (conservative limits)
SO100_LIMITS = SafetyLimits(
    joint_limits=np.array([
        [-3.14, 3.14],
        [-1.57, 1.57],
        [-1.57, 1.57],
        [-3.14, 3.14],
        [-1.57, 1.57],
        [-3.14, 3.14],
    ]),
    velocity_limits=np.array([2.0, 2.0, 2.0, 4.0, 4.0, 4.0]),
    acceleration_limits=np.array([10.0, 10.0, 10.0, 10.0, 10.0, 10.0]),
)


class SafetyMonitor:
    def __init__(self, limits: SafetyLimits):
        self.limits = limits
        self._prev_action: Optional[np.ndarray] = None
        self._prev_time: Optional[float] = None

    def check_and_clip(self, action: np.ndarray, dt: float = 0.0) -> tuple[np.ndarray, list[str]]:
        """Check action against safety limits, clip if needed. Returns (clipped_action, violations)."""
        violations = []
        action = action.copy()

        if self.limits.joint_limits is not None and action.shape[0] <= self.limits.joint_limits.shape[0]:
            n = action.shape[0]
            lo = self.limits.joint_limits[:n, 0]
            hi = self.limits.joint_limits[:n, 1]
            mask = (action < lo) | (action > hi)
            if mask.any():
                violations.append(f"joint_limit_violation: joints {np.where(mask)[0].tolist()}")
            action = np.clip(action, lo, hi)

        if self.limits.velocity_limits is not None and self._prev_action is not None and dt > 0:
            n = min(action.shape[0], self._prev_action.shape[0], self.limits.velocity_limits.shape[0])
            vel = np.abs(action[:n] - self._prev_action[:n]) / dt
            vlim = self.limits.velocity_limits[:n]
            mask = vel > vlim
            if mask.any():
                violations.append(f"velocity_limit_violation: joints {np.where(mask)[0].tolist()}")
                # Scale down the delta to respect velocity limits
                scale = np.where(mask, vlim / np.maximum(vel, 1e-8), 1.0)
                delta = action[:n] - self._prev_action[:n]
                action[:n] = self._prev_action[:n] + delta * scale

        self._prev_action = action.copy()
        self._prev_time = time.monotonic()
        return action, violations

    def reset(self) -> None:
        self._prev_action = None
        self._prev_time = None


class Watchdog:
    """Monitors inference heartbeat. Calls callback if no heartbeat within timeout."""

    def __init__(
        self,
        timeout: float = 1.0,
        on_timeout: Optional[Callable[[], None]] = None,
        check_interval: float = 0.05,
    ):
        self._timeout = timeout
        self._on_timeout = on_timeout
        self._check_interval = check_interval
        self._last_heartbeat = time.monotonic()
        self._triggered = False
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

    def heartbeat(self) -> None:
        with self._lock:
            self._last_heartbeat = time.monotonic()
            self._triggered = False

    @property
    def is_timed_out(self) -> bool:
        with self._lock:
            return self._triggered

    def start(self) -> None:
        self._stop_event.clear()
        self._running = True
        self._last_heartbeat = time.monotonic()
        self._thread = threading.Thread(target=self._run, daemon=True, name="watchdog")
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _run(self) -> None:
        while not self._stop_event.is_set():
            self._stop_event.wait(self._check_interval)
            with self._lock:
                elapsed = time.monotonic() - self._last_heartbeat
                if elapsed > self._timeout and not self._triggered:
                    self._triggered = True
                    if self._on_timeout is not None:
                        try:
                            self._on_timeout()
                        except Exception:
                            pass
