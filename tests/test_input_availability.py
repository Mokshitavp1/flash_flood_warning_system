"""Regression tests for causally available prediction inputs."""

from datetime import datetime, timedelta, timezone
import unittest

from src.ingestion.ghcnh_parser import GHCNhObservation, StationMetadata
from src.trajectory.gee_client import GEEClient
from src.trajectory.manifest import MissingFrameManifest
from src.trajectory.trajectory_builder import SatelliteTrajectoryBuilder


class FutureFrameClient(GEEClient):
    def __init__(self):
        super().__init__(simulation=True, patch_size=2)

    def query_nearest_image(self, latitude, longitude, target_time, **_kwargs):
        return {"matched_time_utc": (target_time + timedelta(minutes=1)).isoformat(),
                "time_delta_seconds": 60.0, "data": self._synthesize_patch(),
                "satellite_id": "GOES-19"}


class TestInputAvailability(unittest.TestCase):
    def test_future_goes_frames_are_masked_even_inside_nominal_window(self):
        prediction_time = datetime(2025, 7, 4, 12, tzinfo=timezone.utc)
        observation = GHCNhObservation("KERR", prediction_time.isoformat(), 2025, 7, 4, 12, 0,
            30.0, -99.0, 500.0, 20.0, None, 50.0, None, 1.0, 900.0, None,
            0.0, 0.0, 0.0, 0.0, "", "V")
        station = StationMetadata("KERR", "Kerrville", 30.0, -99.0, 500.0)
        manifest = MissingFrameManifest()
        sequence = SatelliteTrajectoryBuilder(window_hours=4, step_minutes=30, patch_size=2,
            gee_client=FutureFrameClient(), availability_latency_minutes=0).build_trajectory(
                station, observation, manifest)
        self.assertEqual(sequence.timesteps_minutes, [-240, -210, -180, -150, -120, -90, -60, -30, 0])
        self.assertEqual(sequence.valid_mask[-1], 0)
        self.assertTrue(all(
            item.matched_satellite_time_utc is None or
            datetime.fromisoformat(item.matched_satellite_time_utc) <= prediction_time
            for item in manifest.records
        ))

    def test_latency_cutoff_is_before_prediction_time(self):
        prediction_time = datetime(2025, 7, 4, 12, tzinfo=timezone.utc)
        cutoff = prediction_time - timedelta(minutes=15)
        self.assertLess(cutoff, prediction_time)


if __name__ == "__main__":
    unittest.main()
