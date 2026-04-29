import os
import subprocess
from dataclasses import dataclass


@dataclass
class HardwareInfo:
    gpu_model: str = "unknown"
    gpu_count: int = 0
    gpu_memory_mb: int = 0
    compute_capability: str = "unknown"
    cuda_version: str = "unknown"
    tensorrt_version: str = "unknown"
    cpu_model: str = "unknown"
    ram_gb: float = 0.0
    is_jetson: bool = False
    jetson_model: str = ""


def detect_hardware() -> HardwareInfo:
    info = HardwareInfo()

    # CPU
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    info.cpu_model = line.split(":")[1].strip()
                    break
    except (FileNotFoundError, PermissionError):
        pass

    # RAM
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    kb = int(line.split()[1])
                    info.ram_gb = round(kb / (1024 * 1024), 1)
                    break
    except (FileNotFoundError, PermissionError):
        pass

    # GPU via torch
    try:
        import torch
        if torch.cuda.is_available():
            info.gpu_count = torch.cuda.device_count()
            info.gpu_model = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info.gpu_memory_mb = props.total_mem // (1024 * 1024)
            info.compute_capability = f"{props.major}.{props.minor}"
            info.cuda_version = torch.version.cuda or "unknown"
    except ImportError:
        pass

    # TensorRT
    try:
        import tensorrt as trt
        info.tensorrt_version = trt.__version__
    except ImportError:
        pass

    # Jetson detection
    info.is_jetson = is_jetson()
    if info.is_jetson:
        info.jetson_model = get_jetson_model()

    return info


def is_jetson() -> bool:
    tegra_release = "/etc/nv_tegra_release"
    if os.path.exists(tegra_release):
        return True
    try:
        with open("/proc/device-tree/model") as f:
            model = f.read().lower()
            return "jetson" in model or "tegra" in model
    except (FileNotFoundError, PermissionError):
        pass
    return os.path.exists("/usr/lib/aarch64-linux-gnu/tegra")


def get_jetson_model() -> str:
    try:
        with open("/proc/device-tree/model") as f:
            model = f.read().lower().strip("\x00").strip()
    except (FileNotFoundError, PermissionError):
        return "unknown"

    if "agx" in model and "thor" in model:
        return "thor"
    if "agx" in model:
        return "orin_agx"
    if "nx" in model:
        return "orin_nx"
    if "nano" in model:
        return "orin_nano"
    return "unknown"


def recommend_precision(hardware: HardwareInfo) -> str:
    if hardware.is_jetson:
        if hardware.jetson_model == "orin_nano":
            return "int4"
        if hardware.jetson_model in ("orin_nx", "orin_agx"):
            return "int8"
        return "fp16"

    if hardware.gpu_memory_mb < 8000:
        return "int8"
    if hardware.gpu_memory_mb < 16000:
        return "fp16"
    return "fp16"
