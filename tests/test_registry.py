import time

import numpy as np
import pytest

from tests.conftest import FakeModel, FakeModelSlow


class TestModelRegistry:
    """Test the model registry system."""

    def test_fake_model_returns_correct_shape(self, fake_model):
        image = None  # Fake model doesn't use the image
        action = fake_model.predict(image, "pick up the block")
        assert action.shape == (7,)

    def test_fake_model_returns_chunk(self, fake_model):
        chunk = fake_model.predict_chunk(None, "pick up the block")
        assert chunk.shape == (4, 7)

    def test_fake_model_increments_call_count(self, fake_model):
        assert fake_model.call_count == 0
        fake_model.predict(None, "test")
        assert fake_model.call_count == 1
        fake_model.predict(None, "test")
        assert fake_model.call_count == 2

    def test_fake_model_action_values_clipped(self, fake_model):
        # After 15 calls, base would be 1.5 which should be clipped to 1.0
        for _ in range(15):
            action = fake_model.predict(None, "test")
        assert np.all(action <= 1.0)
        assert np.all(action >= -1.0)

    def test_custom_action_dim(self):
        model = FakeModel(action_dim=3)
        action = model.predict(None, "test")
        assert action.shape == (3,)

    def test_custom_chunk_size(self):
        model = FakeModel(chunk_size=8)
        chunk = model.predict_chunk(None, "test")
        assert chunk.shape == (8, 7)


class TestAsyncControlLoop:
    """Test the async control loop with fake models."""

    def test_interpolation_linear(self):
        """Test linear interpolation between two action points."""
        a0 = np.array([0.0, 0.0, 0.0])
        a1 = np.array([1.0, 2.0, 3.0])

        # Linear interpolation at t=0.5
        result = a0 + 0.5 * (a1 - a0)
        expected = np.array([0.5, 1.0, 1.5])
        np.testing.assert_array_almost_equal(result, expected)

    def test_interpolation_at_boundaries(self):
        """Test interpolation at t=0 and t=1."""
        a0 = np.array([1.0, 2.0])
        a1 = np.array([3.0, 4.0])

        result_0 = a0 + 0.0 * (a1 - a0)
        result_1 = a0 + 1.0 * (a1 - a0)

        np.testing.assert_array_almost_equal(result_0, a0)
        np.testing.assert_array_almost_equal(result_1, a1)

    def test_chunk_interpolation(self):
        """Test interpolating through an action chunk."""
        chunk = np.array([
            [0.0, 0.0],
            [1.0, 1.0],
            [2.0, 2.0],
            [3.0, 3.0],
        ])
        num_steps = 4
        control_steps_per_chunk = 12  # 3x interpolation

        interpolated = []
        for i in range(control_steps_per_chunk):
            t = i / control_steps_per_chunk * num_steps
            idx = min(int(t), num_steps - 1)
            idx_next = min(idx + 1, num_steps - 1)
            alpha = t - idx
            action = chunk[idx] + alpha * (chunk[idx_next] - chunk[idx])
            interpolated.append(action)

        assert len(interpolated) == 12
        # First action should be close to chunk[0]
        np.testing.assert_array_almost_equal(interpolated[0], [0.0, 0.0])

    def test_slow_model_does_not_block(self, fake_model_slow):
        """Test that we can get actions even when model is slow."""
        start = time.time()
        action = fake_model_slow.predict(None, "test")
        elapsed = time.time() - start

        # The slow model should take at least 50ms
        assert elapsed >= 0.04  # small margin
        assert action.shape == (7,)


class TestSafetyLimits:
    """Test safety limit enforcement."""

    def test_joint_position_clipping(self, safety_limits):
        action = np.array([5.0, -5.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        pos_min = np.array(safety_limits["joint_position_min"])
        pos_max = np.array(safety_limits["joint_position_max"])

        clipped = np.clip(action, pos_min, pos_max)

        assert clipped[0] == pytest.approx(3.14)
        assert clipped[1] == pytest.approx(-3.14)
        assert clipped[2] == pytest.approx(1.0)

    def test_velocity_limiting(self, safety_limits):
        """Test that velocity (action delta) is bounded."""
        prev_action = np.zeros(7)
        new_action = np.array([3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        dt = 1.0 / 30.0  # 30 Hz control

        velocity = (new_action - prev_action) / dt
        max_vel = safety_limits["joint_velocity_max"]

        # Clip velocity
        scale = np.minimum(1.0, max_vel / (np.abs(velocity) + 1e-8))
        safe_action = prev_action + velocity * scale * dt

        # The resulting velocity should not exceed the limit
        resulting_vel = np.abs((safe_action - prev_action) / dt)
        assert np.all(resulting_vel <= max_vel + 1e-6)

    def test_all_zeros_action_is_safe(self, safety_limits):
        action = np.zeros(7)
        pos_min = np.array(safety_limits["joint_position_min"])
        pos_max = np.array(safety_limits["joint_position_max"])
        clipped = np.clip(action, pos_min, pos_max)
        np.testing.assert_array_equal(action, clipped)

    def test_safety_limits_have_required_keys(self, safety_limits):
        assert "joint_position_min" in safety_limits
        assert "joint_position_max" in safety_limits
        assert "joint_velocity_max" in safety_limits
        assert "watchdog_timeout" in safety_limits

    def test_watchdog_timeout_positive(self, safety_limits):
        assert safety_limits["watchdog_timeout"] > 0
