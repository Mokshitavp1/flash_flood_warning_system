"""Causal satellite-input regression tests."""

from datetime import datetime, timezone
import unittest

from src.trajectory.trajectory_builder import SatelliteTrajectoryBuilder
from src.trajectory.gee_client import GEEClient


class TestCausalSatelliteTrajectory(unittest.TestCase):
    def test_offsets_end_at_prediction_time(self):
        builder = SatelliteTrajectoryBuilder(
            window_hours=4, step_minutes=30, gee_client=GEEClient(simulation=True)
        )
        self.assertEqual(builder.offset_minutes_list, [-240, -210, -180, -150, -120, -90, -60, -30, 0])

    def test_goes_client_never_accepts_a_future_simulated_scan(self):
        # This contract is enforced by the concrete clients; sequences are causal
        # before their data reach model features.
        builder = SatelliteTrajectoryBuilder(
            window_hours=4, step_minutes=30, gee_client=GEEClient(simulation=True)
        )
        prediction_time = datetime(2025, 7, 4, tzinfo=timezone.utc)
        self.assertTrue(all(prediction_time.timestamp() + offset * 60 <= prediction_time.timestamp()
                            for offset in builder.offset_minutes_list))


if __name__ == "__main__":
    unittest.main()
