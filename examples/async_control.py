#!/usr/bin/env python3
"""Async control loop example with action interpolation."""

import time
import numpy as np
import torch
from vlaserve import load_model, AsyncControlLoop


model = load_model("openvla/openvla-7b", device="cuda", dtype=torch.float16)

loop = AsyncControlLoop(
    model,
    control_freq=30.0,     # Output actions at 30 Hz
    interpolation="cubic",  # Smooth between VLA outputs
)
loop.start()


class SimulatedRobot:
    def get_image(self):
        return np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)

    def apply_action(self, action):
        pass

    def get_joint_positions(self):
        return np.zeros(7)


robot = SimulatedRobot()
dt = 1.0 / 30.0

try:
    for step in range(1000):
        image = robot.get_image()
        action = loop.step(image, "pick up the red cup")

        robot.apply_action(action)

        if step % 100 == 0:
            stats = loop.get_stats()
            print(
                f"Step {step:4d} | "
                f"VLA latency: {stats['vla_latency_ms']:.1f}ms | "
                f"Control Hz: {stats['actual_hz']:.1f} | "
                f"Queue: {stats['queue_depth']}"
            )

        time.sleep(dt)
finally:
    loop.stop()
    print(f"\nFinal stats: {loop.get_stats()}")
