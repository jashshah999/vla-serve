"""Wire protocol for VLA serving.

Uses msgpack over TCP for speed. Falls back to pickle if msgpack unavailable.
Each message is framed as: [4-byte big-endian length][payload].

Message types:
  - predict_request: {type: "predict", image: bytes, instruction: str, state: list|None}
  - predict_response: {type: "predict_response", actions: list[list[float]], latency_ms: float}
  - stream_observation: {type: "stream_obs", image: bytes, instruction: str, state: list|None, seq: int}
  - stream_action: {type: "stream_action", actions: list[list[float]], seq: int}
  - stats_request: {type: "get_stats"}
  - stats_response: {type: "stats_response", stats: dict}
  - error: {type: "error", message: str}
"""

from __future__ import annotations

import struct
import io
from typing import Any

try:
    import msgpack

    def serialize(obj: Any) -> bytes:
        return msgpack.packb(obj, use_bin_type=True)

    def deserialize(data: bytes) -> Any:
        return msgpack.unpackb(data, raw=False)

except ImportError:
    import pickle

    def serialize(obj: Any) -> bytes:
        return pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)

    def deserialize(data: bytes) -> Any:
        return pickle.loads(data)


HEADER_SIZE = 4


def frame_message(payload: bytes) -> bytes:
    return struct.pack(">I", len(payload)) + payload


def read_framed(stream: io.BufferedIOBase) -> bytes | None:
    header = _read_exact(stream, HEADER_SIZE)
    if header is None:
        return None
    length = struct.unpack(">I", header)[0]
    return _read_exact(stream, length)


def read_framed_from_socket(sock) -> bytes | None:
    header = _recv_exact(sock, HEADER_SIZE)
    if header is None:
        return None
    length = struct.unpack(">I", header)[0]
    return _recv_exact(sock, length)


def _read_exact(stream: io.BufferedIOBase, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def _recv_exact(sock, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


# Message constructors

def make_predict_request(image_bytes: bytes, instruction: str, state: list | None = None) -> bytes:
    msg = {"type": "predict", "image": image_bytes, "instruction": instruction, "state": state}
    return frame_message(serialize(msg))


def make_predict_response(actions: list, latency_ms: float) -> bytes:
    msg = {"type": "predict_response", "actions": actions, "latency_ms": latency_ms}
    return frame_message(serialize(msg))


def make_stream_observation(image_bytes: bytes, instruction: str, state: list | None, seq: int) -> bytes:
    msg = {"type": "stream_obs", "image": image_bytes, "instruction": instruction, "state": state, "seq": seq}
    return frame_message(serialize(msg))


def make_stream_action(actions: list, seq: int) -> bytes:
    msg = {"type": "stream_action", "actions": actions, "seq": seq}
    return frame_message(serialize(msg))


def make_stats_request() -> bytes:
    return frame_message(serialize({"type": "get_stats"}))


def make_stats_response(stats: dict) -> bytes:
    return frame_message(serialize({"type": "stats_response", "stats": stats}))


def make_error(message: str) -> bytes:
    return frame_message(serialize({"type": "error", "message": message}))
