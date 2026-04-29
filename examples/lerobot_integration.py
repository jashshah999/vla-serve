#!/usr/bin/env python3
"""Integration with LeRobot's SO-100/SO-101 robot arm."""

import time
import numpy as np
import torch
from vlaserve import load_model, AsyncControlLoop


# Load a VLA model -- works with any supported model
model = load_model("openvla/openvla-7b", device="cuda", dtype=torch.float16)

# --- Option 1: Direct inference with LeRobot ---

from lerobot.common.robot_devices.robots.manipulator import ManipulatorRobot
from lerobot.common.robot_devices.motors.feetech import FeetechMotorsBus
from lerobot.common.robot_devices.cameras.opencv import OpenCVCamera

leader_arm = FeetechMotorsBus(
    port="/dev/ttyACM0",
    motors={
        "shoulder_pan": (1, "sts3215"),
        "shoulder_lift": (2, "sts3215"),
        "elbow_flex": (3, "sts3215"),
        "wrist_flex": (4, "sts3215"),
        "wrist_roll": (5, "sts3215"),
        "gripper": (6, "sts3215"),
    },
)

follower_arm = FeetechMotorsBus(
    port="/dev/ttyACM1",
    motors={
        "shoulder_pan": (1, "sts3215"),
        "shoulder_lift": (2, "sts3215"),
        "elbow_flex": (3, "sts3215"),
        "wrist_flex": (4, "sts3215"),
        "wrist_roll": (5, "sts3215"),
        "gripper": (6, "sts3215"),
    },
)

camera = OpenCVCamera(camera_index=0, fps=30, width=640, height=480)

robot = ManipulatorRobot(
    robot_type="so100",
    leader_arms={"main": leader_arm},
    follower_arms={"main": follower_arm},
    cameras={"top": camera},
)

robot.connect()

# Single-shot inference
observation = robot.capture_observation()
image = observation["observation.images.top"]  # (480, 640, 3) uint8

action = model.predict(image, "pick up the red block")
print(f"Predicted action (6-DoF): {action[:6]}")

# --- Option 2: Async control loop for smooth real-time control ---

loop = AsyncControlLoop(
    model,
    control_freq=30.0,
    interpolation="cubic",
)
loop.start()

try:
    for step in range(3000):  # ~100 seconds at 30Hz
        obs = robot.capture_observation()
        image = obs["observation.images.top"]

        action = loop.step(image, "pick up the red block and place it in the bin")

        # Map 7-DoF VLA output to 6-DoF SO-100 joints
        joint_targets = {
            "shoulder_pan": action[0],
            "shoulder_lift": action[1],
            "elbow_flex": action[2],
            "wrist_flex": action[3],
            "wrist_roll": action[4],
            "gripper": action[5],
        }

        robot.send_action(joint_targets)

        if step % 100 == 0:
            stats = loop.get_stats()
            print(
                f"Step {step:4d} | "
                f"VLA: {stats['vla_latency_ms']:.1f}ms | "
                f"Hz: {stats['actual_hz']:.1f}"
            )

        time.sleep(1.0 / 30.0)

finally:
    loop.stop()
    robot.disconnect()
    print("Done.")
