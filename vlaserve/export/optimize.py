"""High-level optimization pipeline for VLA models."""

from __future__ import annotations

import hashlib
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from vlaserve.export.tensorrt_export import detect_hardware, HardwareInfo

logger = logging.getLogger(__name__)


@dataclass
class OptimizationConfig:
    target: str = "tensorrt"
    precision: str = "fp16"
    hardware: str = "auto"
    action_chunk_size: int = 4
    vision_cache_threshold: float = 0.95
    # Autoregressive-specific
    kv_cache_enabled: bool = True
    speculative_steps: int = 0
    # Flow-matching-specific
    flow_steps: int = 10
    flow_distilled: bool = False
    # Diffusion-specific
    diffusion_steps: int = 10
    diffusion_scheduler: str = "ddim"


class VisionCache:
    """Cache vision encoder outputs when consecutive frames are similar."""

    def __init__(self, similarity_threshold: float = 0.95):
        self.threshold = similarity_threshold
        self._last_image: Optional[torch.Tensor] = None
        self._last_image_hash: Optional[str] = None
        self._last_features: Optional[torch.Tensor] = None
        self.hits = 0
        self.misses = 0

    def _image_hash(self, image: torch.Tensor) -> str:
        # Downsample for fast comparison
        small = torch.nn.functional.adaptive_avg_pool2d(image, (16, 16))
        return hashlib.md5(small.cpu().numpy().tobytes()).hexdigest()

    def _cosine_similarity(self, img1: torch.Tensor, img2: torch.Tensor) -> float:
        """Fast cosine similarity between downsampled images."""
        v1 = torch.nn.functional.adaptive_avg_pool2d(img1, (8, 8)).flatten()
        v2 = torch.nn.functional.adaptive_avg_pool2d(img2, (8, 8)).flatten()
        sim = torch.nn.functional.cosine_similarity(v1.unsqueeze(0), v2.unsqueeze(0))
        return sim.item()

    def get_or_compute(
        self,
        image: torch.Tensor,
        compute_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        if self._last_features is not None and self._last_image is not None:
            sim = self._cosine_similarity(image, self._last_image)
            if sim >= self.threshold:
                self.hits += 1
                return self._last_features

        self.misses += 1
        features = compute_fn(image)
        self._last_image = image.detach()
        self._last_features = features.detach()
        return features

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0

    def reset(self):
        self._last_image = None
        self._last_features = None
        self.hits = 0
        self.misses = 0


class ActionChunker:
    """Predict N future actions at once, serve them one at a time."""

    def __init__(self, chunk_size: int = 4):
        self.chunk_size = chunk_size
        self._buffer: List[np.ndarray] = []
        self._step = 0

    def has_cached_action(self) -> bool:
        return len(self._buffer) > 0

    def get_cached_action(self) -> np.ndarray:
        return self._buffer.pop(0)

    def store_chunk(self, actions: np.ndarray):
        """Store a chunk of predicted actions. Shape: (chunk_size, action_dim) or (action_dim,)."""
        if actions.ndim == 1:
            self._buffer = [actions]
        else:
            self._buffer = [actions[i] for i in range(len(actions))]

    def reset(self):
        self._buffer.clear()
        self._step = 0


class OptimizedModel:
    """Wraps an optimized VLA model with the same predict() interface."""

    def __init__(
        self,
        model: nn.Module,
        config: OptimizationConfig,
        hardware: HardwareInfo,
        vision_encoder_fn: Optional[Callable] = None,
        action_head_fn: Optional[Callable] = None,
        trt_engine_path: Optional[str] = None,
    ):
        self.model = model
        self.config = config
        self.hardware = hardware
        self._vision_encoder_fn = vision_encoder_fn
        self._action_head_fn = action_head_fn
        self._trt_engine_path = trt_engine_path

        self.vision_cache = VisionCache(config.vision_cache_threshold)
        self.action_chunker = ActionChunker(config.action_chunk_size)
        self._architecture = self._detect_architecture()

        self._trt_context = None
        if trt_engine_path and os.path.exists(trt_engine_path):
            self._init_trt(trt_engine_path)

    def _detect_architecture(self) -> str:
        if hasattr(self.model, "architecture"):
            return self.model.architecture
        if hasattr(self.model, "action_head"):
            cls_name = type(self.model.action_head).__name__.lower()
            if "flow" in cls_name:
                return "flow_matching"
            if "diffusion" in cls_name:
                return "diffusion"
        return "autoregressive"

    def _init_trt(self, engine_path: str):
        try:
            import tensorrt as trt
            trt_logger = trt.Logger(trt.Logger.WARNING)
            runtime = trt.Runtime(trt_logger)
            with open(engine_path, "rb") as f:
                engine = runtime.deserialize_cuda_engine(f.read())
            self._trt_context = engine.create_execution_context()
            logger.info(f"Loaded TensorRT engine from {engine_path}")
        except Exception as e:
            logger.warning(f"Failed to load TRT engine: {e}")
            self._trt_context = None

    def _encode_vision(self, image: torch.Tensor) -> torch.Tensor:
        """Run vision encoder with caching."""
        if self._vision_encoder_fn is not None:
            compute_fn = self._vision_encoder_fn
        else:
            vision_enc = None
            for attr in ("vision_encoder", "visual", "vit", "image_encoder", "vision_tower"):
                if hasattr(self.model, attr):
                    vision_enc = getattr(self.model, attr)
                    break
            if vision_enc is None:
                raise RuntimeError("No vision encoder found on model")
            compute_fn = vision_enc

        return self.vision_cache.get_or_compute(image, compute_fn)

    def _predict_actions(self, image: torch.Tensor, instruction: Optional[str] = None) -> np.ndarray:
        """Run the full model to get action predictions."""
        if hasattr(self.model, "predict"):
            if instruction is not None:
                out = self.model.predict(image, instruction)
            else:
                out = self.model.predict(image)

            if isinstance(out, torch.Tensor):
                return out.detach().cpu().numpy()
            return np.asarray(out)

        # Manual forward: encode vision, run backbone + action head
        with torch.no_grad():
            vis_features = self._encode_vision(image)

            if self._action_head_fn is not None:
                actions = self._action_head_fn(vis_features)
            elif hasattr(self.model, "action_head"):
                if self._architecture == "flow_matching":
                    actions = self._predict_flow_matching(vis_features)
                elif self._architecture == "diffusion":
                    actions = self._predict_diffusion(vis_features)
                else:
                    actions = self.model.action_head(vis_features)
            else:
                raise RuntimeError("Model has no action_head or predict() method")

            if isinstance(actions, torch.Tensor):
                return actions.detach().cpu().numpy()
            return np.asarray(actions)

    def _predict_flow_matching(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Flow-matching inference with configurable denoising steps."""
        action_head = self.model.action_head
        batch_size = hidden_states.shape[0]
        device = hidden_states.device

        action_dim = getattr(action_head, "action_dim", None) or getattr(action_head, "out_features", 7)
        chunk = self.config.action_chunk_size

        # Initialize from noise
        x = torch.randn(batch_size, chunk, action_dim, device=device)

        num_steps = self.config.flow_steps
        dt = 1.0 / num_steps

        for i in range(num_steps):
            t = torch.full((batch_size,), i * dt, device=device)
            if hasattr(action_head, "forward"):
                # Concat hidden states with current prediction for conditioning
                velocity = action_head(hidden_states, t, x)
            else:
                velocity = action_head(hidden_states, t)
            x = x + velocity * dt

        return x

    def _predict_diffusion(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Diffusion inference with DDIM or DDPM scheduling."""
        action_head = self.model.action_head
        batch_size = hidden_states.shape[0]
        device = hidden_states.device

        action_dim = getattr(action_head, "action_dim", None) or getattr(action_head, "out_features", 7)
        chunk = self.config.action_chunk_size

        x = torch.randn(batch_size, chunk, action_dim, device=device)
        num_steps = self.config.diffusion_steps

        # DDIM schedule: linear beta schedule
        betas = torch.linspace(1e-4, 0.02, 1000, device=device)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        # Select timesteps uniformly
        step_indices = torch.linspace(999, 0, num_steps, dtype=torch.long, device=device)

        for i, t_idx in enumerate(step_indices):
            t = torch.full((batch_size,), t_idx.item(), device=device, dtype=torch.long)
            alpha_t = alphas_cumprod[t_idx]

            noise_pred = action_head(hidden_states, t, x) if hasattr(action_head, "__call__") else action_head(hidden_states)

            if self.config.diffusion_scheduler == "ddim" and i < len(step_indices) - 1:
                alpha_next = alphas_cumprod[step_indices[i + 1]]
                x0_pred = (x - (1 - alpha_t).sqrt() * noise_pred) / alpha_t.sqrt()
                x = alpha_next.sqrt() * x0_pred + (1 - alpha_next).sqrt() * noise_pred
            else:
                # DDPM step
                x0_pred = (x - (1 - alpha_t).sqrt() * noise_pred) / alpha_t.sqrt()
                x = x0_pred

        return x

    @torch.no_grad()
    def predict(
        self,
        image: torch.Tensor,
        instruction: Optional[str] = None,
    ) -> np.ndarray:
        """Predict the next action.

        Uses action chunking to amortize inference cost: predicts N actions at
        once and serves them sequentially on subsequent calls.

        Args:
            image: Input image tensor [B, C, H, W] or [C, H, W].
            instruction: Optional language instruction.

        Returns:
            Action as numpy array of shape (action_dim,).
        """
        if self.action_chunker.has_cached_action():
            return self.action_chunker.get_cached_action()

        if image.dim() == 3:
            image = image.unsqueeze(0)

        actions = self._predict_actions(image, instruction)

        if actions.ndim >= 2 and actions.shape[0] == 1:
            actions = actions.squeeze(0)

        self.action_chunker.store_chunk(actions)
        return self.action_chunker.get_cached_action()

    def reset(self):
        """Reset caches. Call at the start of a new episode."""
        self.vision_cache.reset()
        self.action_chunker.reset()

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "vision_cache_hit_rate": self.vision_cache.hit_rate,
            "vision_cache_hits": self.vision_cache.hits,
            "vision_cache_misses": self.vision_cache.misses,
            "architecture": self._architecture,
            "action_chunk_size": self.config.action_chunk_size,
            "hardware": self.hardware.name,
            "precision": self.config.precision,
        }


def _get_optimal_config(
    model: nn.Module,
    hardware: HardwareInfo,
    target: str,
    precision: str,
) -> OptimizationConfig:
    """Choose optimal settings based on model architecture and hardware."""
    architecture = "autoregressive"
    if hasattr(model, "architecture"):
        architecture = model.architecture
    elif hasattr(model, "action_head"):
        cls_name = type(model.action_head).__name__.lower()
        if "flow" in cls_name:
            architecture = "flow_matching"
        elif "diffusion" in cls_name:
            architecture = "diffusion"

    config = OptimizationConfig(target=target, precision=precision)

    if hardware.is_jetson:
        config.action_chunk_size = 8  # amortize more on edge
        config.vision_cache_threshold = 0.90  # more aggressive caching
        if hardware.memory_gb < 8:
            config.precision = "int8" if hardware.supports_int8 else "fp16"

    if architecture == "autoregressive":
        config.kv_cache_enabled = True
        config.speculative_steps = 2 if not hardware.is_jetson else 0
    elif architecture == "flow_matching":
        config.flow_steps = 5 if hardware.is_jetson else 10
        config.flow_distilled = True
    elif architecture == "diffusion":
        config.diffusion_steps = 5 if hardware.is_jetson else 10
        config.diffusion_scheduler = "ddim"

    return config


def optimize(
    model: nn.Module,
    target: str = "tensorrt",
    precision: str = "fp16",
    hardware: str = "auto",
    output_dir: Optional[str] = None,
    config: Optional[OptimizationConfig] = None,
    **kwargs,
) -> OptimizedModel:
    """Optimize a VLA model for deployment.

    Args:
        model: The VLA model to optimize.
        target: Backend target ("tensorrt", "onnx", "quantized", "torch").
        precision: "fp16", "int8", or "fp32".
        hardware: "auto", "jetson_orin", "jetson_thor", "desktop", or "cpu".
        output_dir: Directory for exported artifacts.
        config: Override auto-detected optimization config.
        **kwargs: Extra args forwarded to export functions.

    Returns:
        OptimizedModel wrapping the optimized model.
    """
    hw = detect_hardware()
    if hardware != "auto":
        hw.is_jetson = hardware.startswith("jetson")
        hw.name = hardware

    if config is None:
        config = _get_optimal_config(model, hw, target, precision)

    logger.info(f"Optimizing for {hw.name} with target={target}, precision={config.precision}")

    trt_engine_path = None

    if target == "tensorrt":
        if output_dir is None:
            output_dir = "/tmp/vla_optimize"
        os.makedirs(output_dir, exist_ok=True)

        from vlaserve.export.onnx_export import export_to_onnx
        from vlaserve.export.tensorrt_export import export_to_tensorrt

        onnx_result = export_to_onnx(model, os.path.join(output_dir, "onnx"), **kwargs)

        # Export vision encoder to TRT (most latency-sensitive)
        vis_trt = os.path.join(output_dir, "vision_encoder.trt")
        try:
            export_to_tensorrt(
                onnx_result.vision_encoder_path,
                vis_trt,
                precision=config.precision,
                max_batch_size=kwargs.get("max_batch_size", 1),
            )
            trt_engine_path = vis_trt
        except Exception as e:
            logger.warning(f"TensorRT export failed, using PyTorch fallback: {e}")

        # Action head TRT (usually small, big speedup)
        head_trt = os.path.join(output_dir, "action_head.trt")
        try:
            export_to_tensorrt(
                onnx_result.action_head_path,
                head_trt,
                precision=config.precision,
                max_batch_size=kwargs.get("max_batch_size", 1),
            )
        except Exception as e:
            logger.warning(f"Action head TRT export failed: {e}")

    elif target == "onnx":
        if output_dir is None:
            output_dir = "/tmp/vla_optimize"
        from vlaserve.export.onnx_export import export_to_onnx
        export_to_onnx(model, os.path.join(output_dir, "onnx"), **kwargs)

    elif target == "quantized":
        from vlaserve.export.quantization import quantize_model
        method = kwargs.pop("method", "dynamic")
        bits = 8 if method == "dynamic" else 4
        result = quantize_model(model, method=method, bits=bits, **kwargs)
        model = result.model

    elif target == "torch":
        # FP16 conversion only
        if config.precision == "fp16":
            model = model.half()
    else:
        raise ValueError(f"Unknown target '{target}'. Choose from: tensorrt, onnx, quantized, torch")

    return OptimizedModel(
        model=model,
        config=config,
        hardware=hw,
        trt_engine_path=trt_engine_path,
    )
