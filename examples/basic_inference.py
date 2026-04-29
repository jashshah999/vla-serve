#!/usr/bin/env python3
"""Basic VLA inference example."""

import numpy as np
import torch
from vlaserve import load_model

model = load_model("openvla/openvla-7b", device="cuda", dtype=torch.float16)

# Simulate a 224x224 RGB camera image (replace with real camera input)
image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)

action = model.predict(image, "pick up the red cup")
print(f"Action (7-DoF): {action}")
# action is a numpy array: [dx, dy, dz, droll, dpitch, dyaw, gripper]

# Run multiple predictions
instructions = [
    "pick up the red cup",
    "place it on the table",
    "push the block to the left",
]

for instruction in instructions:
    action = model.predict(image, instruction)
    print(f"[{instruction}] -> {action}")
