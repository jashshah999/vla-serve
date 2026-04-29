"""TensorRT export for VLA models with hardware-aware optimization."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_TRT_AVAILABLE = False
_ORT_AVAILABLE = False

try:
    import tensorrt as trt
    _TRT_AVAILABLE = True
except ImportError:
    pass

try:
    import onnxruntime as ort
    _ORT_AVAILABLE = True
except ImportError:
    pass


@dataclass
class HardwareInfo:
    name: str
    compute_capability: Tuple[int, int]
    memory_gb: float
    is_jetson: bool
    supports_int8: bool
    supports_fp16: bool


@dataclass
class TensorRTExportResult:
    engine_path: str
    precision: str
    hardware: HardwareInfo
    build_time_s: float
    metadata: Dict[str, Any] = field(default_factory=dict)


def detect_hardware() -> HardwareInfo:
    """Detect GPU hardware capabilities."""
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA GPU detected")

        props = torch.cuda.get_device_properties(0)
        cc = (props.major, props.minor)
        mem_gb = props.total_mem / (1024 ** 3)
        name = props.name

        is_jetson = any(tag in name.lower() for tag in ("orin", "xavier", "thor", "tegra"))
        if not is_jetson:
            # Check /proc/device-tree for Jetson
            try:
                with open("/proc/device-tree/model", "r") as f:
                    model_str = f.read().lower()
                    is_jetson = "jetson" in model_str or "tegra" in model_str
            except (FileNotFoundError, PermissionError):
                pass

        return HardwareInfo(
            name=name,
            compute_capability=cc,
            memory_gb=mem_gb,
            is_jetson=is_jetson,
            supports_int8=cc >= (6, 1),
            supports_fp16=cc >= (5, 3),
        )
    except Exception as e:
        logger.warning(f"Hardware detection failed: {e}")
        return HardwareInfo(
            name="unknown",
            compute_capability=(0, 0),
            memory_gb=0,
            is_jetson=False,
            supports_int8=False,
            supports_fp16=False,
        )


class Int8Calibrator:
    """INT8 calibration using a dataset of robot observation images."""

    def __init__(
        self,
        calibration_data: List[np.ndarray],
        cache_file: str = "calibration.cache",
        batch_size: int = 1,
    ):
        if not _TRT_AVAILABLE:
            raise ImportError("tensorrt is required for INT8 calibration: pip install tensorrt")

        self.calibration_data = calibration_data
        self.cache_file = cache_file
        self.batch_size = batch_size
        self.current_index = 0

        # TRT calibrator interface
        self._base = trt.IInt8EntropyCalibrator2.__init__(self)

    def get_batch_size(self) -> int:
        return self.batch_size

    def get_batch(self, names: List[str]) -> Optional[List[int]]:
        if self.current_index >= len(self.calibration_data):
            return None

        import torch

        batch_end = min(self.current_index + self.batch_size, len(self.calibration_data))
        batch = np.stack(self.calibration_data[self.current_index:batch_end])
        self.current_index = batch_end

        device_input = torch.from_numpy(batch).cuda()
        return [int(device_input.data_ptr())]

    def read_calibration_cache(self) -> Optional[bytes]:
        if os.path.exists(self.cache_file):
            with open(self.cache_file, "rb") as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache: bytes) -> None:
        with open(self.cache_file, "wb") as f:
            f.write(cache)


def _build_trt_engine(
    onnx_path: str,
    output_path: str,
    precision: str = "fp16",
    max_batch_size: int = 1,
    workspace_size_mb: int = 4096,
    calibrator: Optional[Int8Calibrator] = None,
    optimization_profiles: Optional[List[Dict]] = None,
) -> str:
    """Build a TensorRT engine from an ONNX model."""
    if not _TRT_AVAILABLE:
        raise ImportError("tensorrt is required: pip install tensorrt")

    trt_logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(trt_logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, trt_logger)

    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            errors = [parser.get_error(i) for i in range(parser.num_errors)]
            raise RuntimeError(f"ONNX parse failed: {errors}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_size_mb * (1 << 20))

    if precision == "fp16":
        if not builder.platform_has_fast_fp16:
            logger.warning("FP16 not natively fast on this platform, building anyway")
        config.set_flag(trt.BuilderFlag.FP16)
    elif precision == "int8":
        if not builder.platform_has_fast_int8:
            logger.warning("INT8 not natively fast on this platform")
        config.set_flag(trt.BuilderFlag.INT8)
        config.set_flag(trt.BuilderFlag.FP16)  # fallback layers
        if calibrator is not None:
            config.int8_calibrator = calibrator
        else:
            raise ValueError("INT8 precision requires a calibrator. Pass calibration_data.")

    # Set up optimization profiles for dynamic shapes
    profile = builder.create_optimization_profile()
    for i in range(network.num_inputs):
        inp = network.get_input(i)
        shape = inp.shape
        # Replace -1 dims with min/opt/max
        min_shape = list(shape)
        opt_shape = list(shape)
        max_shape = list(shape)
        for j, dim in enumerate(shape):
            if dim == -1:
                if j == 0:  # batch dimension
                    min_shape[j] = 1
                    opt_shape[j] = max(1, max_batch_size // 2)
                    max_shape[j] = max_batch_size
                else:  # sequence or spatial dimension
                    min_shape[j] = 1
                    opt_shape[j] = 128
                    max_shape[j] = 2048

        profile.set_shape(inp.name, tuple(min_shape), tuple(opt_shape), tuple(max_shape))

    config.add_optimization_profile(profile)

    logger.info(f"Building TensorRT engine ({precision})...")
    t0 = time.time()
    serialized_engine = builder.build_serialized_network(network, config)
    build_time = time.time() - t0

    if serialized_engine is None:
        raise RuntimeError("TensorRT engine build failed")

    with open(output_path, "wb") as f:
        f.write(serialized_engine)

    logger.info(f"Engine saved to {output_path} (build time: {build_time:.1f}s)")
    return output_path


def _fallback_ort_optimize(
    onnx_path: str,
    output_path: str,
    precision: str = "fp16",
) -> str:
    """Fallback: optimize with ONNX Runtime when TensorRT is unavailable."""
    if not _ORT_AVAILABLE:
        raise ImportError(
            "Neither tensorrt nor onnxruntime is available. Install one of:\n"
            "  pip install tensorrt\n"
            "  pip install onnxruntime-gpu"
        )

    import onnxruntime as ort

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_options.optimized_model_filepath = output_path

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

    # Trigger optimization by creating a session
    _ = ort.InferenceSession(onnx_path, sess_options, providers=providers)
    logger.info(f"ORT-optimized model saved to {output_path}")
    return output_path


def _profile_strategies(
    onnx_path: str,
    output_dir: str,
    max_batch_size: int,
    workspace_size_mb: int,
) -> Tuple[str, str]:
    """Try FP16 and FP32, return the fastest engine path and its precision."""
    if not _TRT_AVAILABLE:
        return onnx_path, "onnx"

    results = []
    for prec in ("fp16", "fp32"):
        engine_path = os.path.join(output_dir, f"engine_{prec}.trt")
        try:
            if prec == "fp16":
                _build_trt_engine(onnx_path, engine_path, "fp16", max_batch_size, workspace_size_mb)
            else:
                _build_trt_engine(onnx_path, engine_path, "fp32", max_batch_size, workspace_size_mb)

            # Benchmark
            latency = _benchmark_trt_engine(engine_path, max_batch_size)
            results.append((engine_path, prec, latency))
            logger.info(f"  {prec}: {latency:.2f}ms")
        except Exception as e:
            logger.warning(f"  {prec} failed: {e}")

    if not results:
        raise RuntimeError("All TRT build strategies failed")

    results.sort(key=lambda x: x[2])
    best_path, best_prec, _ = results[0]

    # Clean up non-best engines
    for path, prec, _ in results[1:]:
        if os.path.exists(path):
            os.remove(path)

    return best_path, best_prec


def _benchmark_trt_engine(engine_path: str, batch_size: int = 1, warmup: int = 10, iterations: int = 50) -> float:
    """Benchmark a TRT engine, returns median latency in ms."""
    import torch

    trt_logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(trt_logger)

    with open(engine_path, "rb") as f:
        engine = runtime.deserialize_cuda_engine(f.read())

    context = engine.create_execution_context()
    stream = torch.cuda.Stream()

    # Allocate buffers
    buffers = []
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        shape = list(engine.get_tensor_shape(name))
        for j, s in enumerate(shape):
            if s == -1:
                shape[j] = batch_size if j == 0 else 128
        context.set_input_shape(name, shape)
        dtype = trt.nptype(engine.get_tensor_dtype(name))
        buf = torch.empty(shape, dtype=torch.from_numpy(np.empty(1, dtype=dtype)).dtype, device="cuda")
        buffers.append(buf)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            context.set_tensor_address(name, buf.data_ptr())
        else:
            context.set_tensor_address(name, buf.data_ptr())

    # Warmup
    for _ in range(warmup):
        context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()

    # Timed runs
    latencies = []
    for _ in range(iterations):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record(stream)
        context.execute_async_v3(stream.cuda_stream)
        end.record(stream)
        stream.synchronize()
        latencies.append(start.elapsed_time(end))

    return float(np.median(latencies))


def export_to_tensorrt(
    model_or_onnx_path,
    output_path: str,
    precision: str = "fp16",
    max_batch_size: int = 1,
    workspace_size: int = 4096,
    calibration_data: Optional[List[np.ndarray]] = None,
    calibration_cache: str = "calibration.cache",
    profile_strategies: bool = False,
) -> TensorRTExportResult:
    """Export a model to TensorRT for maximum inference speed.

    Args:
        model_or_onnx_path: Either a VLA model object or path to an ONNX file.
        output_path: Where to save the TRT engine (or ORT-optimized model).
        precision: "fp16", "int8", or "fp32".
        max_batch_size: Maximum batch size for the engine.
        workspace_size: TRT workspace in MB.
        calibration_data: List of numpy arrays for INT8 calibration.
        calibration_cache: Path to cache calibration data.
        profile_strategies: If True, build multiple engines and pick the fastest.

    Returns:
        TensorRTExportResult with engine path and metadata.
    """
    hw = detect_hardware()
    logger.info(f"Hardware: {hw.name} (CC {hw.compute_capability[0]}.{hw.compute_capability[1]}, "
                f"{hw.memory_gb:.1f}GB, jetson={hw.is_jetson})")

    # If given a model, export to ONNX first
    onnx_path = model_or_onnx_path
    if not isinstance(model_or_onnx_path, (str, Path)):
        from vlaserve.export.onnx_export import export_to_onnx

        onnx_dir = os.path.join(os.path.dirname(output_path), "onnx_tmp")
        result = export_to_onnx(model_or_onnx_path, onnx_dir)
        onnx_path = result.vision_encoder_path
        logger.info("Exported model to ONNX for TensorRT conversion")

    onnx_path = str(onnx_path)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    # Validate precision vs hardware
    if precision == "fp16" and not hw.supports_fp16:
        logger.warning(f"FP16 not supported on {hw.name}, falling back to fp32")
        precision = "fp32"
    if precision == "int8" and not hw.supports_int8:
        logger.warning(f"INT8 not supported on {hw.name}, falling back to fp16")
        precision = "fp16" if hw.supports_fp16 else "fp32"

    t0 = time.time()

    if not _TRT_AVAILABLE:
        logger.warning("TensorRT not available, using ONNX Runtime optimization as fallback")
        engine_path = _fallback_ort_optimize(onnx_path, output_path, precision)
        return TensorRTExportResult(
            engine_path=engine_path,
            precision=precision,
            hardware=hw,
            build_time_s=time.time() - t0,
            metadata={"backend": "onnxruntime"},
        )

    if profile_strategies:
        output_dir = os.path.dirname(output_path) or "."
        engine_path, precision = _profile_strategies(onnx_path, output_dir, max_batch_size, workspace_size)
        # Rename to requested output_path
        if engine_path != output_path:
            os.rename(engine_path, output_path)
            engine_path = output_path
    else:
        calibrator = None
        if precision == "int8":
            if calibration_data is None or len(calibration_data) == 0:
                raise ValueError("INT8 calibration requires calibration_data (list of numpy images)")
            calibrator = Int8Calibrator(calibration_data, calibration_cache)

        engine_path = _build_trt_engine(
            onnx_path, output_path, precision, max_batch_size, workspace_size, calibrator
        )

    build_time = time.time() - t0

    return TensorRTExportResult(
        engine_path=engine_path,
        precision=precision,
        hardware=hw,
        build_time_s=build_time,
        metadata={"backend": "tensorrt", "workspace_mb": workspace_size},
    )
