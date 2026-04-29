"""ONNX export for VLA models with separate vision encoder / action head export."""

from __future__ import annotations

import os
import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


@dataclass
class OnnxExportResult:
    vision_encoder_path: str
    action_head_path: str
    backbone_path: Optional[str]
    metadata: Dict[str, Any]


class _VisionEncoderWrapper(nn.Module):
    """Wraps the vision encoder to produce a clean export boundary."""

    def __init__(self, vision_encoder: nn.Module):
        super().__init__()
        self.vision_encoder = vision_encoder

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.vision_encoder(pixel_values)


class _ActionHeadWrapper(nn.Module):
    """Wraps the action head for standalone export."""

    def __init__(self, action_head: nn.Module, architecture: str):
        super().__init__()
        self.action_head = action_head
        self.architecture = architecture

    def forward(self, hidden_states: torch.Tensor, *args) -> torch.Tensor:
        if self.architecture == "flow_matching":
            timestep = args[0] if args else torch.zeros(hidden_states.shape[0], device=hidden_states.device)
            return self.action_head(hidden_states, timestep)
        return self.action_head(hidden_states)


def _get_architecture(model) -> str:
    """Detect VLA architecture type from model attributes."""
    if hasattr(model, "architecture"):
        return model.architecture
    if hasattr(model, "action_head"):
        head = model.action_head
        cls_name = type(head).__name__.lower()
        if "flow" in cls_name:
            return "flow_matching"
        if "diffusion" in cls_name:
            return "diffusion"
    return "autoregressive"


def _get_model_components(model) -> Tuple[nn.Module, Optional[nn.Module], nn.Module]:
    """Extract vision_encoder, backbone, action_head from a VLA model.

    Supports common attribute naming conventions across VLA implementations.
    """
    vision_encoder = None
    backbone = None
    action_head = None

    for attr in ("vision_encoder", "visual", "vit", "image_encoder", "vision_tower"):
        if hasattr(model, attr):
            vision_encoder = getattr(model, attr)
            break

    for attr in ("backbone", "language_model", "llm", "transformer", "lm"):
        if hasattr(model, attr):
            backbone = getattr(model, attr)
            break

    for attr in ("action_head", "head", "policy_head", "actor"):
        if hasattr(model, attr):
            action_head = getattr(model, attr)
            break

    if vision_encoder is None:
        raise ValueError(
            "Could not find vision encoder. Model must have one of: "
            "vision_encoder, visual, vit, image_encoder, vision_tower"
        )
    if action_head is None:
        raise ValueError(
            "Could not find action head. Model must have one of: "
            "action_head, head, policy_head, actor"
        )

    return vision_encoder, backbone, action_head


def _validate_onnx(
    onnx_path: str,
    pytorch_module: nn.Module,
    dummy_inputs: Dict[str, torch.Tensor],
    atol: float = 1e-3,
) -> float:
    """Run ONNX inference and compare against PyTorch. Returns max abs diff."""
    try:
        import onnxruntime as ort
    except ImportError:
        raise ImportError("onnxruntime is required for validation: pip install onnxruntime-gpu")

    pytorch_module.eval()
    with torch.no_grad():
        input_list = list(dummy_inputs.values())
        pt_out = pytorch_module(*input_list)
        if isinstance(pt_out, (tuple, list)):
            pt_out = pt_out[0]
        pt_np = pt_out.cpu().numpy()

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ort_inputs = {k: v.cpu().numpy() for k, v in dummy_inputs.items()}
    ort_out = sess.run(None, ort_inputs)[0]

    max_diff = float(np.max(np.abs(pt_np - ort_out)))
    if max_diff > atol:
        raise RuntimeError(
            f"ONNX validation failed: max abs diff {max_diff:.6f} > tolerance {atol}"
        )
    logger.info(f"ONNX validation passed (max diff: {max_diff:.6f})")
    return max_diff


def _export_single(
    module: nn.Module,
    dummy_inputs: Dict[str, torch.Tensor],
    output_path: str,
    opset_version: int,
    dynamic_axes: Dict[str, Dict[int, str]],
    simplify: bool,
) -> None:
    """Export a single module to ONNX."""
    module.eval()
    input_names = list(dummy_inputs.keys())

    torch.onnx.export(
        module,
        tuple(dummy_inputs.values()),
        output_path,
        opset_version=opset_version,
        input_names=input_names,
        output_names=["output"],
        dynamic_axes=dynamic_axes,
        do_constant_folding=True,
    )

    if simplify:
        try:
            import onnx
            from onnxsim import simplify as onnx_simplify

            model_onnx = onnx.load(output_path)
            model_simplified, check = onnx_simplify(model_onnx)
            if check:
                onnx.save(model_simplified, output_path)
                logger.info(f"Simplified {output_path}")
            else:
                logger.warning(f"Simplification check failed for {output_path}, keeping original")
        except ImportError:
            logger.warning("onnx-simplifier not installed, skipping simplification")


def export_to_onnx(
    model,
    output_dir: str,
    opset_version: int = 17,
    simplify: bool = True,
    image_size: Tuple[int, int] = (224, 224),
    max_seq_len: int = 256,
    hidden_dim: Optional[int] = None,
    action_dim: Optional[int] = None,
    validate: bool = True,
    atol: float = 1e-3,
) -> OnnxExportResult:
    """Export a VLA model to ONNX, splitting vision encoder and action head.

    Args:
        model: VLA model with vision_encoder, (optional) backbone, and action_head.
        output_dir: Directory to write .onnx files.
        opset_version: ONNX opset.
        simplify: Run onnx-simplifier.
        image_size: (H, W) for dummy image input.
        max_seq_len: Max sequence length for dynamic axes.
        hidden_dim: Override hidden dim detection.
        action_dim: Override action dim detection.
        validate: Run validation after export.
        atol: Absolute tolerance for validation.

    Returns:
        OnnxExportResult with paths to exported models.
    """
    os.makedirs(output_dir, exist_ok=True)
    architecture = _get_architecture(model)
    vision_encoder, backbone, action_head = _get_model_components(model)
    device = next(model.parameters()).device

    # Infer dimensions from model
    if hidden_dim is None:
        for attr in ("config", "hidden_size", "d_model"):
            if hasattr(model, "config") and hasattr(model.config, "hidden_size"):
                hidden_dim = model.config.hidden_size
                break
            if hasattr(action_head, "in_features"):
                hidden_dim = action_head.in_features
                break
        if hidden_dim is None:
            # Probe by running a forward pass through the vision encoder
            with torch.no_grad():
                probe = torch.randn(1, 3, *image_size, device=device)
                probe_out = vision_encoder(probe)
                if isinstance(probe_out, (tuple, list)):
                    probe_out = probe_out[0]
                hidden_dim = probe_out.shape[-1]

    if action_dim is None:
        for attr in ("action_dim", "output_dim", "out_features"):
            if hasattr(action_head, attr):
                action_dim = getattr(action_head, attr)
                break
        if action_dim is None:
            action_dim = 7  # sensible default for 6-DoF + gripper

    logger.info(f"Architecture: {architecture}, hidden_dim: {hidden_dim}, action_dim: {action_dim}")

    # --- Export vision encoder ---
    vis_wrapper = _VisionEncoderWrapper(vision_encoder)
    vis_dummy = {"pixel_values": torch.randn(1, 3, *image_size, device=device)}
    vis_dynamic = {"pixel_values": {0: "batch_size"}, "output": {0: "batch_size"}}
    vis_path = os.path.join(output_dir, "vision_encoder.onnx")

    logger.info("Exporting vision encoder...")
    _export_single(vis_wrapper, vis_dummy, vis_path, opset_version, vis_dynamic, simplify)

    if validate:
        _validate_onnx(vis_path, vis_wrapper, vis_dummy, atol=atol)

    # --- Export action head ---
    head_wrapper = _ActionHeadWrapper(action_head, architecture)
    head_dynamic = {"hidden_states": {0: "batch_size", 1: "seq_len"}, "output": {0: "batch_size"}}

    if architecture == "flow_matching":
        head_dummy = {
            "hidden_states": torch.randn(1, max_seq_len, hidden_dim, device=device),
            "timestep": torch.rand(1, device=device),
        }
        head_dynamic["timestep"] = {0: "batch_size"}
    else:
        head_dummy = {
            "hidden_states": torch.randn(1, max_seq_len, hidden_dim, device=device),
        }

    head_path = os.path.join(output_dir, "action_head.onnx")
    logger.info("Exporting action head...")
    _export_single(head_wrapper, head_dummy, head_path, opset_version, head_dynamic, simplify)

    if validate:
        _validate_onnx(head_path, head_wrapper, head_dummy, atol=atol)

    # --- Optionally export backbone (large, so optional) ---
    backbone_path = None
    if backbone is not None:
        backbone_path_candidate = os.path.join(output_dir, "backbone.onnx")
        try:
            logger.info("Exporting backbone (this may take a while)...")
            bb_dummy = {"input_ids": torch.randint(0, 1000, (1, max_seq_len), device=device)}
            bb_dynamic = {
                "input_ids": {0: "batch_size", 1: "seq_len"},
                "output": {0: "batch_size", 1: "seq_len"},
            }
            _export_single(backbone, bb_dummy, backbone_path_candidate, opset_version, bb_dynamic, simplify)
            backbone_path = backbone_path_candidate
        except Exception as e:
            logger.warning(f"Backbone export failed (this is common for large LLMs): {e}")
            logger.warning("Vision encoder and action head were exported successfully.")

    metadata = {
        "architecture": architecture,
        "opset_version": opset_version,
        "image_size": list(image_size),
        "hidden_dim": hidden_dim,
        "action_dim": action_dim,
        "simplified": simplify,
    }

    return OnnxExportResult(
        vision_encoder_path=vis_path,
        action_head_path=head_path,
        backbone_path=backbone_path,
        metadata=metadata,
    )
