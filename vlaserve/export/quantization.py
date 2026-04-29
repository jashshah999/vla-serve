"""Quantization utilities for VLA models.

Supports AWQ, GPTQ, and PyTorch dynamic quantization with proper validation.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


@dataclass
class QuantizationResult:
    model: nn.Module
    method: str
    bits: int
    original_size_mb: float
    quantized_size_mb: float
    compression_ratio: float


@dataclass
class BenchmarkResult:
    method: str
    bits: int
    mean_latency_ms: float
    p95_latency_ms: float
    throughput_samples_per_sec: float
    max_abs_diff: float
    mean_abs_diff: float


def _model_size_mb(model: nn.Module) -> float:
    """Compute model size in MB from parameters."""
    total_bytes = sum(p.nelement() * p.element_size() for p in model.parameters())
    return total_bytes / (1024 * 1024)


def _quantize_awq(model: nn.Module, bits: int = 4, group_size: int = 128, **kwargs) -> nn.Module:
    """AWQ quantization using the autoawq library."""
    try:
        from awq import AutoAWQForCausalLM
    except ImportError:
        raise ImportError(
            "AWQ quantization requires autoawq: pip install autoawq\n"
            "For CUDA 12.x: pip install autoawq --extra-index-url https://download.pytorch.org/whl/cu121"
        )

    # AWQ works on HuggingFace models. If the model has a backbone LLM, quantize that.
    quant_config = {"zero_point": True, "q_group_size": group_size, "w_bit": bits, "version": "GEMM"}

    # If model is already an AutoAWQ-compatible model or has model_id
    if hasattr(model, "model_id") or hasattr(model, "name_or_path"):
        model_id = getattr(model, "model_id", None) or getattr(model, "name_or_path", None)
        awq_model = AutoAWQForCausalLM.from_pretrained(model_id)

        tokenizer = kwargs.get("tokenizer")
        calib_data = kwargs.get("calibration_data")

        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(model_id)

        if calib_data is None:
            calib_data = _get_default_calibration_text()

        awq_model.quantize(tokenizer, quant_config=quant_config, calib_data=calib_data)
        return awq_model.model

    # Direct quantization of the backbone
    backbone = None
    for attr in ("backbone", "language_model", "llm", "transformer"):
        if hasattr(model, attr):
            backbone = getattr(model, attr)
            break

    if backbone is None:
        raise ValueError(
            "AWQ requires a language model backbone. "
            "Model must have one of: backbone, language_model, llm, transformer. "
            "For non-LLM models, use method='dynamic' instead."
        )

    if hasattr(backbone, "model_id") or hasattr(backbone, "name_or_path"):
        model_id = getattr(backbone, "model_id", None) or getattr(backbone, "name_or_path", None)
        awq_model = AutoAWQForCausalLM.from_pretrained(model_id)
        tokenizer = kwargs.get("tokenizer")
        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(model_id)
        calib_data = kwargs.get("calibration_data") or _get_default_calibration_text()
        awq_model.quantize(tokenizer, quant_config=quant_config, calib_data=calib_data)
        setattr(model, attr, awq_model.model)
        return model

    raise ValueError(
        "AWQ quantization requires a model with a known model_id or name_or_path. "
        "Use method='dynamic' for arbitrary models."
    )


def _quantize_gptq(model: nn.Module, bits: int = 4, group_size: int = 128, **kwargs) -> nn.Module:
    """GPTQ quantization using auto-gptq."""
    try:
        from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
    except ImportError:
        raise ImportError(
            "GPTQ quantization requires auto-gptq: pip install auto-gptq\n"
            "For CUDA 12.x: pip install auto-gptq --extra-index-url https://download.pytorch.org/whl/cu121"
        )

    quant_config = BaseQuantizeConfig(
        bits=bits,
        group_size=group_size,
        desc_act=False,  # faster without activation reordering
    )

    model_id = None
    target_model = model
    target_attr = None

    for attr in ("model_id", "name_or_path"):
        if hasattr(model, attr):
            model_id = getattr(model, attr)
            break

    if model_id is None:
        for attr in ("backbone", "language_model", "llm", "transformer"):
            if hasattr(model, attr):
                backbone = getattr(model, attr)
                target_attr = attr
                for id_attr in ("model_id", "name_or_path"):
                    if hasattr(backbone, id_attr):
                        model_id = getattr(backbone, id_attr)
                        target_model = backbone
                        break
                if model_id:
                    break

    if model_id is None:
        raise ValueError(
            "GPTQ requires a model with model_id or name_or_path. "
            "Use method='dynamic' for arbitrary models."
        )

    tokenizer = kwargs.get("tokenizer")
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_id)

    calib_data = kwargs.get("calibration_data") or _get_default_calibration_text()
    # Format for GPTQ
    examples = [tokenizer(text, return_tensors="pt") for text in calib_data[:128]]

    gptq_model = AutoGPTQForCausalLM.from_pretrained(model_id, quant_config)
    gptq_model.quantize(examples)

    if target_attr is not None:
        setattr(model, target_attr, gptq_model.model)
        return model

    return gptq_model.model


def _quantize_dynamic(model: nn.Module, bits: int = 8, **kwargs) -> nn.Module:
    """PyTorch native dynamic quantization. Works on any model, no calibration needed."""
    if bits not in (8, 16):
        logger.warning(f"PyTorch dynamic quantization supports 8-bit (qint8). Got {bits}, using 8.")
        bits = 8

    dtype = torch.qint8 if bits == 8 else torch.float16

    # Quantize linear layers throughout the model
    quantized = torch.ao.quantization.quantize_dynamic(
        model,
        {nn.Linear},
        dtype=dtype,
    )
    return quantized


def _get_default_calibration_text() -> List[str]:
    """Default calibration text for VLA models -- robot instruction-style text."""
    return [
        "Pick up the red block and place it on the blue plate.",
        "Move the gripper to the left side of the table.",
        "Rotate the object 90 degrees clockwise.",
        "Push the cube towards the center of the workspace.",
        "Grasp the bottle and pour it into the cup.",
        "Stack the three blocks in order from largest to smallest.",
        "Open the drawer and retrieve the tool inside.",
        "Place the screw into the hole and tighten it.",
        "Fold the cloth in half along the center line.",
        "Insert the peg into the round hole.",
        "Navigate to the waypoint marked on the table.",
        "Align the connector and push it into the socket.",
        "Sweep the debris into the dustpan.",
        "Lift the lid off the container.",
        "Sort the objects by color into separate bins.",
        "Thread the cable through the guide ring.",
    ]


def quantize_model(
    model: nn.Module,
    method: str = "awq",
    bits: int = 4,
    group_size: int = 128,
    **kwargs,
) -> QuantizationResult:
    """Quantize a VLA model.

    Args:
        model: The model to quantize.
        method: One of "awq", "gptq", "dynamic".
        bits: Quantization bits (4 for awq/gptq, 8 for dynamic).
        group_size: Group size for awq/gptq.
        **kwargs: Additional arguments (tokenizer, calibration_data).

    Returns:
        QuantizationResult with the quantized model and metrics.
    """
    original_size = _model_size_mb(model)
    logger.info(f"Quantizing with {method} ({bits}-bit), original size: {original_size:.1f}MB")

    dispatch = {
        "awq": _quantize_awq,
        "gptq": _quantize_gptq,
        "dynamic": _quantize_dynamic,
    }

    if method not in dispatch:
        raise ValueError(f"Unknown quantization method '{method}'. Choose from: {list(dispatch.keys())}")

    quantized_model = dispatch[method](model, bits=bits, group_size=group_size, **kwargs)
    quantized_size = _model_size_mb(quantized_model)

    compression = original_size / quantized_size if quantized_size > 0 else float("inf")
    logger.info(f"Quantized size: {quantized_size:.1f}MB (compression: {compression:.1f}x)")

    return QuantizationResult(
        model=quantized_model,
        method=method,
        bits=bits,
        original_size_mb=original_size,
        quantized_size_mb=quantized_size,
        compression_ratio=compression,
    )


def benchmark_quantized(
    original_model: nn.Module,
    quantized_model: nn.Module,
    input_fn: Optional[Callable[[], Dict[str, torch.Tensor]]] = None,
    num_samples: int = 100,
    device: str = "cuda",
) -> BenchmarkResult:
    """Compare latency and accuracy between original and quantized models.

    Args:
        original_model: The original (unquantized) model.
        quantized_model: The quantized model.
        input_fn: Callable that returns a dict of input tensors. If None, uses a default.
        num_samples: Number of inference samples for benchmarking.
        device: Device to benchmark on.

    Returns:
        BenchmarkResult with latency and accuracy metrics.
    """
    if input_fn is None:
        hidden_dim = 768
        for attr in ("config",):
            if hasattr(original_model, attr) and hasattr(original_model.config, "hidden_size"):
                hidden_dim = original_model.config.hidden_size
                break

        def input_fn():
            return {"pixel_values": torch.randn(1, 3, 224, 224, device=device)}

    original_model.eval()
    quantized_model.eval()

    # Accuracy comparison: run both and measure divergence
    abs_diffs = []
    with torch.no_grad():
        for _ in range(min(num_samples, 20)):
            inputs = input_fn()
            try:
                orig_out = original_model(**inputs)
                quant_out = quantized_model(**inputs)
            except TypeError:
                # Fallback for models that take positional args
                vals = list(inputs.values())
                orig_out = original_model(*vals)
                quant_out = quantized_model(*vals)

            if isinstance(orig_out, (tuple, list)):
                orig_out = orig_out[0]
            if isinstance(quant_out, (tuple, list)):
                quant_out = quant_out[0]

            diff = (orig_out.float() - quant_out.float()).abs()
            abs_diffs.append(diff.cpu().numpy())

    all_diffs = np.concatenate([d.flatten() for d in abs_diffs])
    max_abs_diff = float(np.max(all_diffs))
    mean_abs_diff = float(np.mean(all_diffs))

    # Latency benchmark (quantized model only)
    latencies = []
    with torch.no_grad():
        # Warmup
        for _ in range(10):
            inputs = input_fn()
            try:
                quantized_model(**inputs)
            except TypeError:
                quantized_model(*list(inputs.values()))

        if device == "cuda":
            torch.cuda.synchronize()

        for _ in range(num_samples):
            inputs = input_fn()
            if device == "cuda":
                torch.cuda.synchronize()

            t0 = time.perf_counter()
            try:
                quantized_model(**inputs)
            except TypeError:
                quantized_model(*list(inputs.values()))

            if device == "cuda":
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000)

    latencies_np = np.array(latencies)
    mean_lat = float(np.mean(latencies_np))
    p95_lat = float(np.percentile(latencies_np, 95))
    throughput = 1000.0 / mean_lat if mean_lat > 0 else 0

    logger.info(
        f"Benchmark: mean={mean_lat:.2f}ms, p95={p95_lat:.2f}ms, "
        f"throughput={throughput:.1f} samples/s, "
        f"max_diff={max_abs_diff:.6f}, mean_diff={mean_abs_diff:.6f}"
    )

    method = "unknown"
    bits = 0
    if hasattr(quantized_model, "_quantization_method"):
        method = quantized_model._quantization_method

    return BenchmarkResult(
        method=method,
        bits=bits,
        mean_latency_ms=mean_lat,
        p95_latency_ms=p95_lat,
        throughput_samples_per_sec=throughput,
        max_abs_diff=max_abs_diff,
        mean_abs_diff=mean_abs_diff,
    )
