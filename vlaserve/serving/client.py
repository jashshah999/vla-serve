from __future__ import annotations

import time
import socket
import threading
import logging
import numpy as np
from collections import deque
from typing import Optional, Generator, Any

from .grpc_defs import (
    serialize,
    deserialize,
    frame_message,
    read_framed_from_socket,
    make_predict_request,
    make_stream_observation,
    make_stats_request,
)

logger = logging.getLogger(__name__)


class VLAClient:
    def __init__(
        self,
        host: str = "localhost",
        port: int = 50051,
        timeout: float = 30.0,
        auto_reconnect: bool = True,
        max_reconnect_attempts: int = 10,
        reconnect_delay: float = 1.0,
    ):
        self._host = host
        self._port = port
        self._timeout = timeout
        self._auto_reconnect = auto_reconnect
        self._max_reconnect_attempts = max_reconnect_attempts
        self._reconnect_delay = reconnect_delay

        self._sock: Optional[socket.socket] = None
        self._lock = threading.Lock()
        self._connected = False

        # Latency tracking
        self._latencies: deque[float] = deque(maxlen=200)

    def connect(self) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.settimeout(self._timeout)
        self._sock.connect((self._host, self._port))
        self._connected = True
        logger.info("Connected to VLAServer at %s:%d", self._host, self._port)

    def close(self) -> None:
        self._connected = False
        if self._sock:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def _ensure_connected(self) -> None:
        if self._connected and self._sock:
            return
        if not self._auto_reconnect:
            raise ConnectionError("Not connected to server")
        self._reconnect()

    def _reconnect(self) -> None:
        for attempt in range(self._max_reconnect_attempts):
            try:
                self.close()
                self.connect()
                return
            except (OSError, ConnectionError) as e:
                logger.warning("Reconnect attempt %d/%d failed: %s", attempt + 1, self._max_reconnect_attempts, e)
                time.sleep(self._reconnect_delay)
        raise ConnectionError(f"Failed to reconnect after {self._max_reconnect_attempts} attempts")

    def predict(self, image: np.ndarray | bytes, instruction: str, state: Optional[list] = None) -> np.ndarray:
        if isinstance(image, np.ndarray):
            image_bytes = image.tobytes()
        else:
            image_bytes = image

        t0 = time.monotonic()

        with self._lock:
            self._ensure_connected()
            try:
                self._sock.sendall(make_predict_request(image_bytes, instruction, state))
                data = read_framed_from_socket(self._sock)
            except (OSError, ConnectionError):
                self._connected = False
                if self._auto_reconnect:
                    self._reconnect()
                    self._sock.sendall(make_predict_request(image_bytes, instruction, state))
                    data = read_framed_from_socket(self._sock)
                else:
                    raise

        elapsed = time.monotonic() - t0
        self._latencies.append(elapsed)

        if data is None:
            raise ConnectionError("Server closed connection")

        msg = deserialize(data)
        if msg.get("type") == "error":
            raise RuntimeError(f"Server error: {msg.get('message')}")

        actions = msg.get("actions", [])
        return np.array(actions)

    def stream(self, observation_generator) -> Generator[np.ndarray, None, None]:
        """Bidirectional streaming: send observations, yield actions."""
        seq = 0
        with self._lock:
            self._ensure_connected()

        for obs in observation_generator:
            image = obs.get("image")
            instruction = obs.get("instruction", "")
            state = obs.get("state")

            if isinstance(image, np.ndarray):
                image_bytes = image.tobytes()
            else:
                image_bytes = image

            t0 = time.monotonic()
            try:
                with self._lock:
                    self._sock.sendall(make_stream_observation(image_bytes, instruction, state, seq))
                    data = read_framed_from_socket(self._sock)
            except (OSError, ConnectionError):
                if self._auto_reconnect:
                    self._reconnect()
                    continue
                else:
                    raise

            elapsed = time.monotonic() - t0
            self._latencies.append(elapsed)

            if data is None:
                break

            msg = deserialize(data)
            if msg.get("type") == "error":
                logger.error("Stream error: %s", msg.get("message"))
                continue

            actions = msg.get("actions", [])
            yield np.array(actions)
            seq += 1

    def get_stats(self) -> dict:
        with self._lock:
            self._ensure_connected()
            self._sock.sendall(make_stats_request())
            data = read_framed_from_socket(self._sock)

        if data is None:
            raise ConnectionError("Server closed connection")

        msg = deserialize(data)
        return msg.get("stats", {})

    def get_latency_stats(self) -> dict:
        if not self._latencies:
            return {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
        lats = np.array(self._latencies) * 1000
        return {
            "count": len(lats),
            "mean_ms": round(float(np.mean(lats)), 2),
            "p50_ms": round(float(np.percentile(lats, 50)), 2),
            "p95_ms": round(float(np.percentile(lats, 95)), 2),
            "p99_ms": round(float(np.percentile(lats, 99)), 2),
        }

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *args):
        self.close()
