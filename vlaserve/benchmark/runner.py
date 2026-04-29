import time
from dataclasses import dataclass, field

from vlaserve.utils.timing import LatencyTracker, CUDATimer, Timer


@dataclass
class BenchmarkResult:
    model_name: str
    device: str
    precision: str
    mean_ms: float = 0.0
    median_ms: float = 0.0
    p95_ms: float = 0.0
    p99_ms: float = 0.0
    min_ms: float = 0.0
    max_ms: float = 0.0
    throughput: float = 0.0
    gpu_memory_mb: float = 0.0
    vision_encoder_ms: float = 0.0
    language_model_ms: float = 0.0
    action_head_ms: float = 0.0
    num_iters: int = 0


@dataclass
class ComparisonTable:
    results: list[BenchmarkResult] = field(default_factory=list)

    def render(self) -> str:
        try:
            from rich.table import Table
            from rich.console import Console
            import io

            table = Table(title="Benchmark Comparison")
            table.add_column("Model", style="cyan")
            table.add_column("Device")
            table.add_column("Precision")
            table.add_column("Mean (ms)", justify="right")
            table.add_column("P95 (ms)", justify="right")
            table.add_column("Throughput", justify="right")
            table.add_column("GPU Mem (MB)", justify="right")

            baseline = self.results[0] if self.results else None
            for r in self.results:
                speedup = ""
                if baseline and r is not baseline and baseline.mean_ms > 0:
                    ratio = baseline.mean_ms / r.mean_ms
                    speedup = f" ({ratio:.2f}x)"

                table.add_row(
                    r.model_name,
                    r.device,
                    r.precision,
                    f"{r.mean_ms:.2f}",
                    f"{r.p95_ms:.2f}",
                    f"{r.throughput:.1f} act/s{speedup}",
                    f"{r.gpu_memory_mb:.0f}",
                )

            buf = io.StringIO()
            console = Console(file=buf, width=120)
            console.print(table)
            return buf.getvalue()
        except ImportError:
            lines = ["Model | Device | Precision | Mean(ms) | P95(ms) | Throughput | GPU Mem(MB)"]
            lines.append("-" * 80)
            for r in self.results:
                lines.append(
                    f"{r.model_name} | {r.device} | {r.precision} | "
                    f"{r.mean_ms:.2f} | {r.p95_ms:.2f} | {r.throughput:.1f} | {r.gpu_memory_mb:.0f}"
                )
            return "\n".join(lines)


def _make_dummy_image(image_size: tuple[int, int]):
    import numpy as np
    return np.random.randint(0, 255, (image_size[0], image_size[1], 3), dtype=np.uint8)


def benchmark_model(
    model,
    num_iters: int = 100,
    warmup: int = 10,
    image_size: tuple[int, int] = (224, 224),
    device: str = "cuda",
    instruction: str = "pick up the object",
) -> BenchmarkResult:
    import torch

    use_cuda = device.startswith("cuda") and torch.cuda.is_available()

    model_name = getattr(model, "model_name", type(model).__name__)
    dtype = getattr(model, "dtype", None)
    precision = str(dtype) if dtype is not None else "unknown"

    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    image = _make_dummy_image(image_size)

    # Warmup
    for _ in range(warmup):
        if hasattr(model, "predict"):
            model.predict(image, instruction)
        elif callable(model):
            model(image, instruction)

    if use_cuda:
        torch.cuda.synchronize()

    tracker = LatencyTracker()
    vision_tracker = LatencyTracker()
    lm_tracker = LatencyTracker()
    action_tracker = LatencyTracker()

    has_staged = (
        hasattr(model, "encode_image")
        and hasattr(model, "run_language_model")
        and hasattr(model, "decode_action")
    )

    for _ in range(num_iters):
        image = _make_dummy_image(image_size)

        if has_staged:
            if use_cuda:
                with CUDATimer() as vt:
                    model.encode_image(image)
                vision_tracker.record(vt.elapsed_ms)

                with CUDATimer() as lt:
                    model.run_language_model(instruction)
                lm_tracker.record(lt.elapsed_ms)

                with CUDATimer() as at:
                    model.decode_action()
                action_tracker.record(at.elapsed_ms)

                total = vt.elapsed_ms + lt.elapsed_ms + at.elapsed_ms
                tracker.record(total)
            else:
                with Timer() as vt:
                    model.encode_image(image)
                vision_tracker.record(vt.elapsed_ms)

                with Timer() as lt:
                    model.run_language_model(instruction)
                lm_tracker.record(lt.elapsed_ms)

                with Timer() as at:
                    model.decode_action()
                action_tracker.record(at.elapsed_ms)

                tracker.record(vt.elapsed_ms + lt.elapsed_ms + at.elapsed_ms)
        else:
            predict_fn = getattr(model, "predict", model)
            if use_cuda:
                with CUDATimer() as t:
                    predict_fn(image, instruction)
                tracker.record(t.elapsed_ms)
            else:
                with Timer() as t:
                    predict_fn(image, instruction)
                tracker.record(t.elapsed_ms)

    gpu_mem = 0.0
    if use_cuda:
        gpu_mem = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

    mean_ms = tracker.mean
    throughput = 1000.0 / mean_ms if mean_ms > 0 else 0.0

    return BenchmarkResult(
        model_name=model_name,
        device=device,
        precision=precision,
        mean_ms=mean_ms,
        median_ms=tracker.median,
        p95_ms=tracker.p95,
        p99_ms=tracker.p99,
        min_ms=tracker.min,
        max_ms=tracker.max,
        throughput=throughput,
        gpu_memory_mb=gpu_mem,
        vision_encoder_ms=vision_tracker.mean,
        language_model_ms=lm_tracker.mean,
        action_head_ms=action_tracker.mean,
        num_iters=num_iters,
    )


def compare_benchmarks(results: list[BenchmarkResult]) -> ComparisonTable:
    return ComparisonTable(results=results)
