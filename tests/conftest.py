import numpy as np
import pytest
from PIL import Image


class FakeModel:
    """A fake VLA model for testing that returns deterministic actions."""

    def __init__(self, action_dim=7, chunk_size=4):
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.call_count = 0

    def predict(self, image, instruction, proprio=None):
        self.call_count += 1
        # Return a deterministic action based on call count
        base = np.ones(self.action_dim) * 0.1 * self.call_count
        return np.clip(base, -1.0, 1.0)

    def predict_chunk(self, image, instruction, proprio=None):
        self.call_count += 1
        base = np.ones((self.chunk_size, self.action_dim)) * 0.1 * self.call_count
        # Each step in the chunk is slightly different
        for i in range(self.chunk_size):
            base[i] += 0.01 * i
        return np.clip(base, -1.0, 1.0)


class FakeModelSlow(FakeModel):
    """A fake model that simulates slow inference."""

    def __init__(self, delay_ms=100, **kwargs):
        super().__init__(**kwargs)
        self.delay_ms = delay_ms

    def predict(self, image, instruction, proprio=None):
        import time
        time.sleep(self.delay_ms / 1000.0)
        return super().predict(image, instruction, proprio)

    def predict_chunk(self, image, instruction, proprio=None):
        import time
        time.sleep(self.delay_ms / 1000.0)
        return super().predict_chunk(image, instruction, proprio)


@pytest.fixture
def fake_model():
    return FakeModel()


@pytest.fixture
def fake_model_slow():
    return FakeModelSlow(delay_ms=50)


@pytest.fixture
def fake_image():
    return Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))


@pytest.fixture
def fake_proprio():
    return np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])


@pytest.fixture
def safety_limits():
    return {
        "joint_position_min": [-3.14] * 7,
        "joint_position_max": [3.14] * 7,
        "joint_velocity_max": 1.5,
        "watchdog_timeout": 0.5,
    }
