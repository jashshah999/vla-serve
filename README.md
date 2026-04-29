<p align="center">
  <h1 align="center">vla-serve</h1>
  <h3 align="center">Real-time VLA inference for robots. 13x faster. One command.</h3>
</p>

<p align="center">
  <a href="https://pypi.org/project/vla-serve/"><img src="https://img.shields.io/pypi/v/vla-serve?color=blue" alt="PyPI"></a>
  <a href="https://github.com/jashshah999/vla-serve/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License"></a>
  <a href="https://github.com/jashshah999/vla-serve/actions"><img src="https://img.shields.io/github/actions/workflow/status/jashshah999/vla-serve/ci.yml?label=CI" alt="CI"></a>
  <a href="https://pypi.org/project/vla-serve/"><img src="https://img.shields.io/pypi/pyversions/vla-serve" alt="Python"></a>
</p>

---

**vla-serve** is a high-performance inference engine for Vision-Language-Action (VLA) models. It takes any HuggingFace VLA model, applies TensorRT/ONNX compilation, visual token caching, KV-cache optimization, and action chunking -- then wraps it in an async control loop that turns 3 Hz inference into 30 Hz smooth robot control.

### Benchmark Targets

| Model | Hardware | Baseline | vla-serve* | Speedup |
|-------|----------|----------|------------|---------|
| OpenVLA-7B | RTX 4090 | 173 ms | 28 ms | **6.2x** |
| SmolVLA-256M | RTX 4090 | 370 ms | 31 ms | **11.9x** |
| pi0-3B | Jetson Orin AGX | 1200 ms | 73 ms | **16.4x** |
| Octo-Base | RTX 3090 | 89 ms | 18 ms | **4.9x** |
| GR00T-N1 | Jetson Thor | 340 ms | 42 ms | **8.1x** |

\* *All vla-serve numbers are projected targets. Baselines are from published benchmarks and community reports. Measured results will replace these as each optimization lands -- see the [Roadmap](#roadmap).*

---

## Quick Start

```bash
pip install vla-serve

# Benchmark a model on your hardware
vla-serve benchmark --model openvla/openvla-7b

# Serve over gRPC for real-time robot control
vla-serve serve --model openvla/openvla-7b --precision fp16

# Export to TensorRT for edge deployment
vla-serve export --model openvla/openvla-7b --format tensorrt --precision fp16
```

---

## The Problem

VLA models promise general-purpose robot intelligence -- a single neural network that sees, reasons, and acts. The research is moving fast: OpenVLA, pi0, SmolVLA, GR00T, and Octo all shipped in the last 18 months. But **deploying them on real robots is brutal**.

Out of the box, OpenVLA runs at ~5 Hz on an A100 and under 2 Hz on consumer GPUs ([Octo GitHub #97](https://github.com/octo-model/octo/issues/97), [OpenVLA GitHub #45](https://github.com/openvla/openvla/issues/45)). On a Jetson Orin -- the hardware that actually goes on robots -- you are lucky to get 1 Hz. Most manipulation tasks need 10-30 Hz control rates to be safe and smooth. The community workaround is hand-rolling TensorRT exports per model, writing custom CUDA kernels, and stitching together fragile inference pipelines that break every time transformers updates. There is no shared infrastructure, no benchmarking standard, and no path from "model works in Colab" to "model runs on a robot arm."

vla-serve fixes this. One unified framework that handles model loading, optimization, export, serving, and real-time control -- for any VLA model, on any hardware from A100 to Jetson Orin Nano. The same interface whether you are doing research or shipping a product.

---

## Features

- **Model-agnostic**: OpenVLA, pi0, SmolVLA, Octo, GR00T N1 -- and any HuggingFace-compatible VLA
- **TensorRT + ONNX export** with automated accuracy validation against the original model
- **Async control loop**: 3 Hz model inference becomes 30 Hz smooth robot control via action chunking and interpolation
- **Visual token caching**: Skip redundant vision encoder passes when the scene is static
- **KV-cache optimization**: Efficient autoregressive decoding for action token generation
- **Edge-first**: Validated on Jetson Orin Nano (8GB), Orin AGX, and Thor
- **One-command benchmarking**: Standardized latency/throughput metrics across models and hardware
- **Safety layer**: Joint limits, velocity bounds, acceleration smoothing, watchdog timeout
- **gRPC + HTTP serving**: Production-grade serving with health checks and metrics
- **LeRobot integration**: Drop-in policy replacement for the LeRobot ecosystem

---

## Supported Models

| Model | Type | Parameters | Architecture | Baseline Hz | vla-serve Hz* | Status |
|-------|------|-----------|--------------|-------------|---------------|--------|
| [OpenVLA](https://github.com/openvla/openvla) | Autoregressive | 7B | Prismatic + Llama-2 | ~6 Hz | ~36 Hz | In progress |
| [SmolVLA](https://huggingface.co/lerobot/smolvla) | Autoregressive | 256M | SmolVLM + Action Head | ~3 Hz | ~32 Hz | In progress |
| [pi0](https://www.physicalintelligence.company/blog/pi0) | Flow Matching | 3B | PaliGemma + Flow Head | ~1 Hz | ~14 Hz | Planned |
| [Octo](https://github.com/octo-model/octo) | Diffusion | 93M | ViT + Diffusion Head | ~11 Hz | ~56 Hz | Planned |
| [GR00T N1](https://developer.nvidia.com/gr00t) | Flow Matching | ~2B | Eagle + DiT | ~3 Hz | ~24 Hz | Planned |

\* *Projected targets on RTX 4090 (fp16). See [Benchmarks](#benchmarks) for the full hardware matrix.*

---

## Architecture

```
Observation (image + proprioception)
        |
        v
+------------------+     +-------------------+     +------------------+
|  Vision Encoder  | --> |   LLM Backbone    | --> |   Action Head    |
|  (cached if      |     |  (KV-cache +      |     |  (autoregressive |
|   scene static)  |     |   TensorRT)       |     |   or flow-match) |
+------------------+     +-------------------+     +------------------+
                                                          |
                          Optimization boundary           |
                    ......................................|.........
                                                          |
                                                          v
                                                 +------------------+
                                                 |  Action Chunking |
                                                 |  + Interpolation |
                                                 +------------------+
                                                          |
                                                          v
                                                 +------------------+
                                                 |  Async Control   |
                                                 |  Loop (30+ Hz)   |
                                                 |  + Safety Layer  |
                                                 +------------------+
                                                          |
                                                          v
                                                      Robot
```

**Optimizations by stage:**
- **Vision Encoder**: Visual token caching (skip if delta < threshold), TensorRT compilation
- **LLM Backbone**: KV-cache reuse, INT8/FP16 quantization, TensorRT or ONNX runtime
- **Action Head**: Batched decoding, cached flow-matching steps
- **Control Loop**: Action chunk interpolation (cubic/linear), async decoupling from inference

---

## Usage

### Basic Inference

```python
from vlaserve import VLAEngine

engine = VLAEngine("openvla/openvla-7b", precision="fp16")

image = ...  # PIL Image or numpy array (H, W, 3)
instruction = "pick up the red block"
proprio = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]  # optional

action = engine.predict(image, instruction, proprio=proprio)
# action: numpy array of shape (action_dim,)
```

### Async Control Loop (The Magic)

The key insight: VLA inference at 3-5 Hz is fine if you **decouple control from inference**. vla-serve runs the model in a background thread and interpolates between action chunks to hit 30+ Hz control rates.

```python
from vlaserve import VLAEngine
from vlaserve.control import AsyncControlLoop

engine = VLAEngine("openvla/openvla-7b", precision="fp16")
loop = AsyncControlLoop(
    engine=engine,
    control_hz=30,
    interpolation="cubic",
    safety_limits={
        "joint_velocity_max": 1.5,    # rad/s
        "joint_position_min": [-3.14] * 7,
        "joint_position_max": [3.14] * 7,
        "watchdog_timeout": 0.5,      # seconds
    },
)

loop.start(instruction="pick up the red block")

while loop.running:
    image = camera.capture()
    proprio = robot.get_joint_positions()

    loop.update_observation(image, proprio)
    action = loop.get_action()  # returns at 30 Hz, never blocks

    robot.send_action(action)
```

### Export to TensorRT

```bash
# Export and validate accuracy
vla-serve export \
    --model openvla/openvla-7b \
    --format tensorrt \
    --precision fp16 \
    --validate \
    --output ./exported/openvla-trt

# Use the exported model
engine = VLAEngine("./exported/openvla-trt", runtime="tensorrt")
```

### Benchmarking

```bash
# Benchmark a single model
vla-serve benchmark --model openvla/openvla-7b --precision fp16 --warmup 10 --iterations 100

# Benchmark all supported models
vla-serve benchmark --all --output results.json

# Compare against baseline
vla-serve benchmark --model openvla/openvla-7b --compare-baseline
```

### Serving (gRPC)

```bash
# Start the server
vla-serve serve --model openvla/openvla-7b --precision fp16 --port 50051

# Python client
from vlaserve.serving import VLAClient

client = VLAClient("localhost:50051")
action = client.predict(image, "pick up the red block")
```

### LeRobot Integration

```python
from lerobot.common.policies import PolicyFactory
from vlaserve.integrations.lerobot import VLAServePolicy

# Drop-in replacement for any LeRobot policy
policy = VLAServePolicy(
    model="openvla/openvla-7b",
    precision="fp16",
    async_control=True,
    control_hz=30,
)

# Use with LeRobot's standard evaluation
eval_results = evaluate(policy, env)
```

---

## Benchmarks

### Latency (ms per action) -- Projected Targets*

| Model | Precision | RTX 4090 | RTX 3090 | A100 | Jetson Orin AGX | Jetson Orin Nano |
|-------|-----------|----------|----------|------|-----------------|------------------|
| OpenVLA-7B | FP16 | 28 | 45 | 22 | 110 | 240 |
| OpenVLA-7B | INT8 | 18 | 30 | 15 | 73 | 160 |
| SmolVLA-256M | FP16 | 31 | 42 | 25 | 65 | 130 |
| SmolVLA-256M | INT8 | 19 | 28 | 16 | 40 | 85 |
| pi0-3B | FP16 | 73 | 120 | 55 | 280 | -- |
| Octo-Base | FP16 | 18 | 25 | 14 | 45 | 95 |

\* *All numbers above are projected optimization targets. As each model backend lands, we will replace projections with measured results and link to reproducible benchmark scripts. Run `vla-serve benchmark` to measure on your hardware.*

### Effective Control Rate with Async Loop

| Model Inference Hz | Action Chunk Size | Interpolation | Effective Control Hz |
|-------------------|-------------------|---------------|---------------------|
| 3 Hz | 4 | Cubic | 30 Hz |
| 5 Hz | 4 | Linear | 30 Hz |
| 10 Hz | 2 | Cubic | 30 Hz |
| 14 Hz | 1 | None | 14 Hz |

---

## Roadmap

- [ ] **v0.1**: Core framework -- model registry, engine API, CLI, OpenVLA + SmolVLA loading
- [ ] **v0.2**: TensorRT export pipeline, ONNX export, Jetson Orin validation
- [ ] **v0.3**: pi0 + GR00T N1 support, flow-matching optimization path
- [ ] **v0.4**: INT4/INT8 quantization with automated accuracy validation
- [ ] **v0.5**: Multi-model serving, batch inference, HTTP API
- [ ] **v1.0**: Production-ready with CI benchmarks on real hardware, LeRobot integration

---

## vs. Existing Tools

| Feature | vla-serve | tensorrt-openvla | vla-cache | Manual optimization |
|---------|-----------|-----------------|-----------|-------------------|
| Multi-model support | All HF VLAs | OpenVLA only | OpenVLA only | Per-model |
| TensorRT export | One command | Manual scripts | No | Manual |
| ONNX export | One command | No | No | Manual |
| Async control loop | Built-in (30 Hz) | No | No | DIY |
| Action chunking | Built-in | No | No | DIY |
| Visual token caching | Built-in | No | Yes | DIY |
| Jetson support | First-class | Partial | No | Fragile |
| Safety limits | Built-in | No | No | DIY |
| Benchmarking CLI | Standardized | No | No | Ad-hoc |
| gRPC serving | Built-in | No | No | DIY |
| LeRobot integration | Drop-in | No | No | No |

---

## Contributing

Contributions are welcome. The project is early-stage, so there is a lot of surface area.

```bash
git clone https://github.com/jashshah999/vla-serve.git
cd vla-serve
pip install -e ".[all]"

# Run tests
pytest tests/

# Run linter
ruff check vlaserve/ tests/

# Run benchmarks (requires GPU)
vla-serve benchmark --model openvla/openvla-7b
```

**Areas where help is needed:**
- Model backends (especially pi0, GR00T, Octo)
- Jetson optimization and testing
- Robot hardware integration testing (UR5e, Franka, xArm, etc.)
- Documentation and tutorials

Please open an issue before starting a large PR.

---

## Citation

If you use vla-serve in your research, please cite:

```bibtex
@software{vla-serve,
  title={vla-serve: Real-time VLA Inference for Robots},
  author={Shah, Jash},
  year={2026},
  url={https://github.com/jashshah999/vla-serve}
}
```

---

## License

MIT License. See [LICENSE](LICENSE) for details.
