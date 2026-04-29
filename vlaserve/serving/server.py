from __future__ import annotations

import time
import socket
import threading
import logging
import numpy as np
from collections import deque
from typing import Any, Optional

from .grpc_defs import (
    serialize,
    deserialize,
    frame_message,
    read_framed_from_socket,
    make_predict_response,
    make_stream_action,
    make_stats_response,
    make_error,
)

logger = logging.getLogger(__name__)


class _BatchAccumulator:
    """Accumulates requests for up to `max_wait` seconds, then fires batch inference."""

    def __init__(self, max_wait: float = 0.005, max_batch: int = 32):
        self._max_wait = max_wait
        self._max_batch = max_batch
        self._lock = threading.Lock()
        self._batch_ready = threading.Event()
        self._pending: list[dict] = []
        self._results: dict[int, Any] = {}
        self._result_events: dict[int, threading.Event] = {}
        self._counter = 0

    def submit(self, request: dict) -> tuple[int, threading.Event]:
        with self._lock:
            req_id = self._counter
            self._counter += 1
            request["_id"] = req_id
            self._pending.append(request)
            evt = threading.Event()
            self._result_events[req_id] = evt
            if len(self._pending) >= self._max_batch:
                self._batch_ready.set()
        return req_id, evt

    def get_result(self, req_id: int, timeout: float = 30.0) -> Any:
        evt = self._result_events.get(req_id)
        if evt is None:
            return None
        evt.wait(timeout=timeout)
        with self._lock:
            result = self._results.pop(req_id, None)
            self._result_events.pop(req_id, None)
        return result

    def drain(self) -> list[dict]:
        self._batch_ready.wait(timeout=self._max_wait)
        with self._lock:
            batch = self._pending[:]
            self._pending = []
            self._batch_ready.clear()
        return batch

    def set_results(self, results: dict[int, Any]) -> None:
        with self._lock:
            self._results.update(results)
            for req_id in results:
                evt = self._result_events.get(req_id)
                if evt:
                    evt.set()


class VLAServer:
    def __init__(
        self,
        model: Any,
        host: str = "0.0.0.0",
        port: int = 50051,
        max_batch_wait: float = 0.005,
        max_batch_size: int = 32,
    ):
        self._model = model
        self._host = host
        self._port = port
        self._rest_port = port + 1
        self._accumulator = _BatchAccumulator(max_wait=max_batch_wait, max_batch=max_batch_size)

        self._server_socket: Optional[socket.socket] = None
        self._running = False
        self._stop_event = threading.Event()
        self._threads: list[threading.Thread] = []
        self._client_threads: list[threading.Thread] = []

        # Stats
        self._stats_lock = threading.Lock()
        self._request_count = 0
        self._total_latency = 0.0
        self._batch_count = 0

    def start(self) -> None:
        self._running = True
        self._stop_event.clear()

        # TCP server for the wire protocol
        self._server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server_socket.settimeout(1.0)
        self._server_socket.bind((self._host, self._port))
        self._server_socket.listen(128)

        accept_thread = threading.Thread(target=self._accept_loop, daemon=True, name="vla-accept")
        accept_thread.start()
        self._threads.append(accept_thread)

        batch_thread = threading.Thread(target=self._batch_loop, daemon=True, name="vla-batch")
        batch_thread.start()
        self._threads.append(batch_thread)

        # REST API (optional, non-blocking start)
        rest_thread = threading.Thread(target=self._start_rest_api, daemon=True, name="vla-rest")
        rest_thread.start()
        self._threads.append(rest_thread)

        logger.info("VLAServer listening on %s:%d (TCP) and %s:%d (REST)", self._host, self._port, self._host, self._rest_port)

    def stop(self) -> None:
        self._running = False
        self._stop_event.set()
        if self._server_socket:
            self._server_socket.close()
        for t in self._client_threads:
            t.join(timeout=2.0)
        for t in self._threads:
            t.join(timeout=2.0)
        logger.info("VLAServer stopped")

    def serve_forever(self) -> None:
        self.start()
        try:
            self._stop_event.wait()
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def get_stats(self) -> dict:
        with self._stats_lock:
            avg_lat = (self._total_latency / self._request_count * 1000) if self._request_count > 0 else 0.0
            return {
                "request_count": self._request_count,
                "batch_count": self._batch_count,
                "avg_latency_ms": round(avg_lat, 2),
            }

    # --- Private ---

    def _accept_loop(self) -> None:
        while self._running:
            try:
                conn, addr = self._server_socket.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            logger.debug("Client connected from %s", addr)
            t = threading.Thread(target=self._handle_client, args=(conn, addr), daemon=True)
            t.start()
            self._client_threads.append(t)

    def _handle_client(self, conn: socket.socket, addr: tuple) -> None:
        try:
            conn.settimeout(30.0)
            while self._running:
                data = read_framed_from_socket(conn)
                if data is None:
                    break
                msg = deserialize(data)
                msg_type = msg.get("type")

                if msg_type == "predict":
                    self._handle_predict(conn, msg)
                elif msg_type == "stream_obs":
                    self._handle_stream_obs(conn, msg)
                elif msg_type == "get_stats":
                    stats = self.get_stats()
                    conn.sendall(make_stats_response(stats))
                else:
                    conn.sendall(make_error(f"Unknown message type: {msg_type}"))
        except Exception as e:
            logger.debug("Client %s disconnected: %s", addr, e)
        finally:
            conn.close()

    def _handle_predict(self, conn: socket.socket, msg: dict) -> None:
        t0 = time.monotonic()
        req_id, evt = self._accumulator.submit(msg)
        result = self._accumulator.get_result(req_id, timeout=30.0)
        elapsed = time.monotonic() - t0

        if result is None:
            conn.sendall(make_error("Inference timeout"))
            return

        actions = result if isinstance(result, list) else result.tolist() if hasattr(result, "tolist") else [result]
        conn.sendall(make_predict_response(actions, elapsed * 1000))

        with self._stats_lock:
            self._request_count += 1
            self._total_latency += elapsed

    def _handle_stream_obs(self, conn: socket.socket, msg: dict) -> None:
        # For streaming, treat each observation as a predict request and send back actions
        self._handle_predict(conn, msg)

    def _batch_loop(self) -> None:
        while not self._stop_event.is_set():
            batch = self._accumulator.drain()
            if not batch:
                continue

            try:
                # Prepare batch inputs
                images = []
                instructions = []
                states = []
                for req in batch:
                    img_data = req.get("image")
                    if isinstance(img_data, bytes):
                        img = np.frombuffer(img_data, dtype=np.uint8)
                    else:
                        img = np.asarray(img_data) if img_data is not None else np.zeros(1)
                    images.append(img)
                    instructions.append(req.get("instruction", ""))
                    states.append(req.get("state"))

                if len(batch) == 1:
                    result = self._model.predict(images[0], instructions[0], state=states[0])
                    results = {batch[0]["_id"]: result}
                elif hasattr(self._model, "predict_batch"):
                    batch_results = self._model.predict_batch(images, instructions, states=states)
                    results = {batch[i]["_id"]: batch_results[i] for i in range(len(batch))}
                else:
                    # Fallback: sequential inference
                    results = {}
                    for i, req in enumerate(batch):
                        r = self._model.predict(images[i], instructions[i], state=states[i])
                        results[req["_id"]] = r

                self._accumulator.set_results(results)
                with self._stats_lock:
                    self._batch_count += 1

            except Exception:
                logger.exception("Batch inference failed")
                error_results = {req["_id"]: None for req in batch}
                self._accumulator.set_results(error_results)

    def _start_rest_api(self) -> None:
        try:
            import uvicorn
            from fastapi import FastAPI, UploadFile, File, Form
            from fastapi.responses import JSONResponse
        except ImportError:
            logger.info("FastAPI/uvicorn not installed, REST API disabled")
            return

        app = FastAPI(title="VLA Serve")

        @app.post("/predict")
        async def predict(
            image: UploadFile = File(...),
            instruction: str = Form(...),
        ):
            img_bytes = await image.read()
            img = np.frombuffer(img_bytes, dtype=np.uint8)
            t0 = time.monotonic()
            result = self._model.predict(img, instruction)
            elapsed = time.monotonic() - t0
            actions = result.tolist() if hasattr(result, "tolist") else result
            return JSONResponse({
                "actions": actions,
                "latency_ms": round(elapsed * 1000, 2),
            })

        @app.get("/stats")
        async def stats():
            return JSONResponse(self.get_stats())

        @app.get("/health")
        async def health():
            return JSONResponse({"status": "ok"})

        try:
            uvicorn.run(app, host=self._host, port=self._rest_port, log_level="warning")
        except Exception:
            logger.exception("REST API failed to start")
