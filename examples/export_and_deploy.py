#!/usr/bin/env python3
"""Full pipeline: load, benchmark, export, benchmark exported, deploy."""

import numpy as np
import torch
from vlaserve import load_model
from vlaserve.export import export_to_tensorrt, optimize
from vlaserve.benchmark import benchmark_model, compare_benchmarks


# 1. Load the base model
print("=== Loading base model ===")
model = load_model("openvla/openvla-7b", device="cuda", dtype=torch.float16)

# 2. Benchmark the base model
print("\n=== Benchmarking base model ===")
base_result = benchmark_model(model, num_iters=50, warmup=10, device="cuda")
print(f"Base model: {base_result.mean_ms:.2f}ms mean, {base_result.throughput:.1f} act/s")

# 3. Export to TensorRT
print("\n=== Exporting to TensorRT ===")
export_result = export_to_tensorrt(
    model,
    output_path="./exported/openvla-7b-trt",
    precision="fp16",
    max_batch_size=1,
)
print(f"Exported to: {export_result.engine_path}")

# 4. Load the optimized model via the optimize() pipeline
print("\n=== Loading optimized model ===")
optimized = optimize(model, target="tensorrt", precision="fp16", output_dir="./exported/openvla-7b-opt")

# 5. Benchmark the exported model
print("\n=== Benchmarking exported model ===")
opt_result = benchmark_model(optimized, num_iters=50, warmup=10, device="cuda")
print(f"Optimized: {opt_result.mean_ms:.2f}ms mean, {opt_result.throughput:.1f} act/s")

# 6. Compare
print("\n=== Comparison ===")
comparison = compare_benchmarks([base_result, opt_result])
print(comparison.render())

# 7. Verify correctness
print("\n=== Verification ===")
test_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
instruction = "pick up the red cup"

base_action = model.predict(test_image, instruction)
opt_action = optimized.predict(test_image, instruction)

diff = np.abs(base_action - opt_action).max()
print(f"Max action difference: {diff:.6f}")
print(f"Outputs match: {diff < 0.01}")

# 8. Start serving
print("\n=== Starting server ===")
from vlaserve.serving import VLAServer

server = VLAServer(model=optimized, host="0.0.0.0", port=50051)
server.start()
print("Server running on 0.0.0.0:50051 (TCP) and 0.0.0.0:50052 (REST)")
print("Press Ctrl+C to stop.")
try:
    server.serve_forever()
except KeyboardInterrupt:
    server.stop()
