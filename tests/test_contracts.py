"""Contract checks that do not need the model checkpoints or a simulator."""
from pathlib import Path
import unittest

import numpy as np

from trackflow.depth_contract import depth_mm_to_inputs
from trackflow.geometry import evaluate
from trackflow.reference_frame_contract import reference_condition
from trackflow.snapshot_data import load_snapshot

ROOT = Path(__file__).resolve().parents[1]


class BernsteinTests(unittest.TestCase):
    def test_endpoint_position_velocity_and_acceleration(self):
        controls = np.arange(24, dtype=float).reshape(8, 3) / 10
        duration = 1.6
        position, velocity, acceleration, _ = evaluate(
            controls, duration, np.array([0.0, duration]))
        np.testing.assert_allclose(position[0], controls[0], atol=1e-12)
        np.testing.assert_allclose(velocity[0], 7 * (controls[1] - controls[0]) / duration,
                                   atol=1e-12)
        np.testing.assert_allclose(
            acceleration[0], 42 * (controls[2] - 2 * controls[1] + controls[0]) / duration**2,
            atol=1e-12)
        np.testing.assert_allclose(position[1], controls[-1], atol=1e-12)

    def test_time_beyond_duration_extrapolates_position(self):
        controls = np.zeros((8, 3))
        controls[:, 0] = np.arange(8)
        position, velocity, _, _ = evaluate(controls, 1.6, np.array([1.7]))
        np.testing.assert_allclose(position[0], controls[-1] + 0.1 * velocity[0])


class DepthContractTests(unittest.TestCase):
    def test_uint16_metres_and_normalization(self):
        for value, expected in [(0, 0.0), (5000, 0.25), (25000, 1.0)]:
            raw = np.full((270, 480), value, dtype=np.uint16)
            normalized, metres = depth_mm_to_inputs(raw)
            self.assertEqual(normalized.shape, (96, 160))
            self.assertEqual(metres.shape, (96, 160))
            np.testing.assert_allclose(normalized, expected)
            if value == 0:
                self.assertTrue(np.isnan(metres).all())

    def test_rejects_non_millimetre_input(self):
        with self.assertRaises(ValueError):
            depth_mm_to_inputs(np.zeros((96, 160), dtype=np.float32))


class ReferenceFrameTests(unittest.TestCase):
    def test_identity_frame_keeps_reference_and_target_separate(self):
        out = reference_condition(
            [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0, 1],
            ([10, 0, 0], [0, 0, 0], [0, 0, 0]), [13, 0, 0], [0, 0, 0])
        np.testing.assert_allclose(out["state_goal_raw"][:3], [10, 0, 0])
        np.testing.assert_allclose(out["reference_error_body"][:3], [-10, 0, 0])
        np.testing.assert_allclose(out["fixed_controls_body"][0], [10, 0, 0])
        np.testing.assert_allclose(out["goal_world"], [13, 0, 0])

    def test_invalid_quaternion_is_rejected(self):
        with self.assertRaises(ValueError):
            reference_condition(
                [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0, 2],
                ([10, 0, 0], [0, 0, 0], [0, 0, 0]), [13, 0, 0], [0, 0, 0])


class SnapshotTests(unittest.TestCase):
    def test_shipped_window_matches_the_training_contract(self):
        sample = load_snapshot(ROOT / "examples/pilot/window_009")
        self.assertEqual(sample["raw"].shape, (25,))
        self.assertEqual(sample["history"].shape, (9, 10))
        self.assertEqual(sample["controls"].shape, (8, 3))
        self.assertEqual(sample["depth_video"].shape, (9, 96, 160))
        self.assertGreaterEqual(sample["depth_video"].min(), 0.0)
        self.assertLessEqual(sample["depth_video"].max(), 1.0)
        raw = sample["raw"]
        fixed = np.stack([
            raw[:3],
            raw[:3] + raw[3:6] * 1.6 / 7,
            raw[:3] + 2 * raw[3:6] * 1.6 / 7 + raw[6:9] * 1.6**2 / 42,
        ])
        np.testing.assert_allclose(fixed, sample["controls"][:3], atol=1e-5)


if __name__ == "__main__":
    unittest.main()
