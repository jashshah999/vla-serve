from __future__ import annotations

import time
import threading
import logging
import numpy as np
from collections import deque
from typing import Optional, Callable, Any

from .interpolation import (
    ActionWaypoint,
    Interpolator,
    LinearInterpolator,
    CubicSplineInterpolator,
    ExponentialBlender,
)
from .safety import SafetyLimits, SafetyMonitor, Watchdog

logger = logging.getLogger(__name__)

_INTERPOLATOR_MAP = {
    "linear": LinearInterpolator,
    "cubic": CubicSplineInterpolator,
    "exponential_blend": ExponentialBlender,
}


class AsyncControlLoop:
    """Decouples slow VLA inference (3-10Hz) from fast robot control (30-100Hz).

    A background thread continuously runs model inference on the latest observation,
    producing action chunks. The main thread queries interpolated actions at
    control_freq Hz. Smooth blending handles transitions between chunks.
    """

    def __init__(
        self,
        model: Any,
        control_freq: float = 30.0,
        interpolation: str = "linear",
        safety_limits: Optional[SafetyLimits] = None,
        watchdog_timeout: float = 2.0,
        emergency_stop_cb: Optional[Callable[[], None]] = None,
        action_dim: int = 7,
        # How long (seconds) each action in a chunk is spaced
        action_dt: float = 0.033,
        # Extrapolation decay: velocity decays to zero over this many seconds
        extrapolation_decay: float = 0.5,
    ):
        self._model = model
        self._control_freq = control_freq
        self._control_dt = 1.0 / control_freq
        self._action_dim = action_dim
        self._action_dt = action_dt
        self._extrapolation_decay = extrapolation_decay

        if interpolation not in _INTERPOLATOR_MAP:
            raise ValueError(f"Unknown interpolation: {interpolation}. Choose from {list(_INTERPOLATOR_MAP.keys())}")
        self._interpolator: Interpolator = _INTERPOLATOR_MAP[interpolation]()

        self._safety_monitor: Optional[SafetyMonitor] = None
        if safety_limits is not None:
            self._safety_monitor = SafetyMonitor(safety_limits)

        self._emergency_stop_cb = emergency_stop_cb

        # Observation state (protected by _obs_lock)
        self._obs_lock = threading.Lock()
        self._obs_image: Optional[np.ndarray] = None
        self._obs_instruction: Optional[str] = None
        self._obs_state: Optional[np.ndarray] = None
        self._obs_ready = threading.Event()

        # Action state (protected by _action_lock)
        self._action_lock = threading.Lock()
        self._current_waypoints: list[ActionWaypoint] = []
        self._last_action: Optional[np.ndarray] = None
        self._last_action_time: float = 0.0
        self._inference_chunk_time: float = 0.0  # when the latest chunk was produced

        # Inference thread
        self._inference_thread: Optional[threading.Thread] = None
        self._running = False
        self._stop_event = threading.Event()

        # Watchdog
        self._watchdog = Watchdog(
            timeout=watchdog_timeout,
            on_timeout=self._on_watchdog_timeout,
        )

        # Stats
        self._stats_lock = threading.Lock()
        self._inference_times: deque[float] = deque(maxlen=100)
        self._control_times: deque[float] = deque(maxlen=100)
        self._last_inference_time: float = 0.0
        self._inference_count: int = 0
        self._control_count: int = 0
        self._interpolation_active: bool = False
        self._e_stop_triggered: bool = False

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._stop_event.clear()
        self._e_stop_triggered = False

        self._watchdog.start()
        self._inference_thread = threading.Thread(
            target=self._inference_loop, daemon=True, name="vla-inference"
        )
        self._inference_thread.start()
        logger.info("AsyncControlLoop started (control_freq=%.1f Hz)", self._control_freq)

    def stop(self) -> None:
        self._running = False
        self._stop_event.set()
        self._obs_ready.set()  # unblock inference thread if waiting
        self._watchdog.stop()
        if self._inference_thread is not None:
            self._inference_thread.join(timeout=5.0)
            self._inference_thread = None
        self._interpolator.reset()
        logger.info("AsyncControlLoop stopped")

    def set_observation(self, image: np.ndarray, instruction: str, state: Optional[np.ndarray] = None) -> None:
        with self._obs_lock:
            self._obs_image = image
            self._obs_instruction = instruction
            self._obs_state = state
        self._obs_ready.set()

    def step(self, image: np.ndarray, instruction: str, state: Optional[np.ndarray] = None) -> np.ndarray:
        """Called at control_freq. Updates observation and returns the best current action."""
        t0 = time.monotonic()
        self.set_observation(image, instruction, state)
        action = self.get_latest_action()

        with self._stats_lock:
            self._control_count += 1
            self._control_times.append(time.monotonic() - t0)

        return action

    def get_latest_action(self) -> np.ndarray:
        """Non-blocking. Returns the best action estimate for right now."""
        now = time.monotonic()

        with self._action_lock:
            # Try interpolation first
            action = self._interpolator.query(now)

            if action is not None:
                self._interpolation_active = True
            elif self._last_action is not None:
                # Extrapolate with decay toward zero velocity
                self._interpolation_active = False
                elapsed = now - self._last_action_time
                decay = np.exp(-elapsed / max(self._extrapolation_decay, 1e-6))
                action = self._last_action * decay
            else:
                # No inference has completed yet -- return zeros
                self._interpolation_active = False
                action = np.zeros(self._action_dim)

            # Emergency stop: ramp to zero
            if self._e_stop_triggered or self._watchdog.is_timed_out:
                elapsed_since_timeout = now - self._last_action_time
                decay = np.exp(-elapsed_since_timeout / 0.2)  # fast decay
                action = action * decay

            self._last_action = action.copy()
            self._last_action_time = now

        # Safety clipping
        if self._safety_monitor is not None:
            action, violations = self._safety_monitor.check_and_clip(action, self._control_dt)
            if violations:
                logger.warning("Safety violations: %s", violations)

        return action

    def emergency_stop(self) -> None:
        self._e_stop_triggered = True
        if self._emergency_stop_cb is not None:
            try:
                self._emergency_stop_cb()
            except Exception:
                logger.exception("Emergency stop callback failed")

    def get_stats(self) -> dict:
        with self._stats_lock:
            inf_hz = 0.0
            if len(self._inference_times) >= 2:
                avg_inf = np.mean(list(self._inference_times))
                inf_hz = 1.0 / avg_inf if avg_inf > 0 else 0.0

            ctrl_hz = 0.0
            if len(self._control_times) >= 2:
                avg_ctrl = np.mean(list(self._control_times))
                ctrl_hz = 1.0 / avg_ctrl if avg_ctrl > 0 else 0.0

            latency_ms = self._last_inference_time * 1000

            return {
                "inference_hz": round(inf_hz, 2),
                "control_hz": round(ctrl_hz, 2),
                "latency_ms": round(latency_ms, 2),
                "inference_count": self._inference_count,
                "control_count": self._control_count,
                "interpolation_active": self._interpolation_active,
                "watchdog_timed_out": self._watchdog.is_timed_out,
                "e_stop": self._e_stop_triggered,
            }

    # --- Private ---

    def _inference_loop(self) -> None:
        while not self._stop_event.is_set():
            # Wait until we have an observation
            self._obs_ready.wait(timeout=0.5)
            if self._stop_event.is_set():
                break
            self._obs_ready.clear()

            with self._obs_lock:
                image = self._obs_image
                instruction = self._obs_instruction
                state = self._obs_state

            if image is None or instruction is None:
                continue

            t_start = time.monotonic()
            try:
                result = self._model.predict(image, instruction, state=state)
                actions = self._parse_model_output(result)
            except Exception:
                logger.exception("Model inference failed")
                continue

            t_elapsed = time.monotonic() - t_start

            # Build waypoints from the action chunk
            chunk_start_time = time.monotonic()
            waypoints = []
            for i, act in enumerate(actions):
                wp = ActionWaypoint(
                    timestamp=chunk_start_time + i * self._action_dt,
                    action=np.asarray(act, dtype=np.float64),
                )
                waypoints.append(wp)

            with self._action_lock:
                self._current_waypoints = waypoints
                self._interpolator.update(waypoints)
                self._inference_chunk_time = chunk_start_time
                if waypoints:
                    self._last_action = waypoints[0].action.copy()
                    self._last_action_time = chunk_start_time

            self._watchdog.heartbeat()

            with self._stats_lock:
                self._inference_times.append(t_elapsed)
                self._last_inference_time = t_elapsed
                self._inference_count += 1

    def _parse_model_output(self, result: Any) -> list[np.ndarray]:
        """Normalize model output to a list of action arrays."""
        if isinstance(result, np.ndarray):
            if result.ndim == 1:
                return [result]
            elif result.ndim == 2:
                return [result[i] for i in range(result.shape[0])]
        if isinstance(result, (list, tuple)):
            return [np.asarray(a, dtype=np.float64) for a in result]
        if hasattr(result, "actions"):
            return self._parse_model_output(result.actions)
        raise ValueError(f"Cannot parse model output of type {type(result)}")

    def _on_watchdog_timeout(self) -> None:
        logger.warning("Watchdog timeout: inference stalled, ramping to zero velocity")

    @property
    def is_running(self) -> bool:
        return self._running
