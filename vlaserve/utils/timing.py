import time
import functools
import math
from dataclasses import dataclass, field


def timed(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = fn(*args, **kwargs)
        elapsed_ms = (time.perf_counter() - start) * 1000
        wrapper.last_elapsed_ms = elapsed_ms
        return result
    wrapper.last_elapsed_ms = 0.0
    return wrapper


class Timer:
    def __init__(self):
        self.elapsed_ms = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000
        return False


class CUDATimer:
    def __init__(self):
        self.elapsed_ms = 0.0
        self._start_event = None
        self._end_event = None

    def __enter__(self):
        import torch
        self._start_event = torch.cuda.Event(enable_timing=True)
        self._end_event = torch.cuda.Event(enable_timing=True)
        self._start_event.record()
        return self

    def __exit__(self, *exc):
        import torch
        self._end_event.record()
        torch.cuda.synchronize()
        self.elapsed_ms = self._start_event.elapsed_time(self._end_event)
        return False


class LatencyTracker:
    def __init__(self):
        self._samples: list[float] = []

    def record(self, ms: float):
        self._samples.append(ms)

    @property
    def count(self) -> int:
        return len(self._samples)

    @property
    def mean(self) -> float:
        if not self._samples:
            return 0.0
        return sum(self._samples) / len(self._samples)

    @property
    def median(self) -> float:
        return self._percentile(50)

    @property
    def p95(self) -> float:
        return self._percentile(95)

    @property
    def p99(self) -> float:
        return self._percentile(99)

    @property
    def min(self) -> float:
        return min(self._samples) if self._samples else 0.0

    @property
    def max(self) -> float:
        return max(self._samples) if self._samples else 0.0

    @property
    def std(self) -> float:
        if len(self._samples) < 2:
            return 0.0
        m = self.mean
        variance = sum((x - m) ** 2 for x in self._samples) / (len(self._samples) - 1)
        return math.sqrt(variance)

    def _percentile(self, p: float) -> float:
        if not self._samples:
            return 0.0
        s = sorted(self._samples)
        k = (p / 100) * (len(s) - 1)
        f = int(k)
        c = f + 1
        if c >= len(s):
            return s[-1]
        return s[f] + (k - f) * (s[c] - s[f])

    def reset(self):
        self._samples.clear()
