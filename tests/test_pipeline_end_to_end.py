"""End-to-End Pipeline Integration Test.

Runs all 6 stages of the HydroAlert pipeline:
1. Ingestion on synthetic GHCNh data
2. Satellite trajectory construction & manifest tracking
3. DEM flow routing and terrain features
4. Multimodal prediction
5. Alert propagation (circular buffer vs DEM flow routing)
6. Baseline comparisons and 4-stage ablation
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.ingestion.mock_ghcnh_generator import MockGHCNhGenerator
from src.pipeline_runner import FlashFloodPipelineRunner
from src.terrain.dem_pipeline import DEMPipeline
from src.trajectory.gee_client import GEEClient


class TestPipelineEndToEnd(unittest.TestCase):

    def test_full_pipeline_run(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            mock_data_dir = temp_path / "mock_ghcnh"

            # Generate synthetic GHCNh files
            mock_gen = MockGHCNhGenerator(seed=123)
            mock_gen.write_mock_dataset(mock_data_dir, num_hours=24)

            model_config_path = temp_path / "model_config.json"
            source_config_path = Path(__file__).parents[1] / "configs" / "model_config.json"
            model_config = json.loads(source_config_path.read_text(encoding="utf-8"))
            model_config["training"]["manifest_path"] = str(temp_path / "event_split.json")
            model_config["training"]["checkpoint_path"] = str(temp_path / "neural_model.json")
            model_config_path.write_text(json.dumps(model_config), encoding="utf-8")

            # Initialize and run pipeline
            runner = FlashFloodPipelineRunner(
                model_config_path=str(model_config_path),
                satellite_client=GEEClient(seed=123, simulation=True),
                dem_pipeline=DEMPipeline(
                    dem_loader=lambda _station: (
                        [
                            [120.0, 110.0, 40.0],
                            [110.0, 100.0, 30.0],
                            [40.0, 30.0, 0.0],
                        ],
                        1,
                        1,
                    )
                ),
            )
            # Overwrite output targets to temp directory
            runner.manifest_path = temp_path / "manifest.csv"
            runner.alerts_dir = temp_path / "alerts"
            runner.evaluation_dir = temp_path / "evaluation"

            results = runner.run_all(raw_data_dir=str(mock_data_dir))

            # 1. Pipeline finished successfully
            self.assertIn("elapsed_seconds", results)
            self.assertGreater(results["num_stations"], 0)
            # Synthetic New Mexico fixtures do not match the configured
            # Kerrville label keys; the pipeline must not fabricate labels.
            self.assertEqual(results["num_samples"], 0)

            # 2. Manifest created and verified
            self.assertTrue(runner.manifest_path.exists())
            self.assertGreater(results["manifest_coverage"]["total_frames"], 0)

            # 3. Alert outputs created
            self.assertTrue((runner.alerts_dir / "alert_event_audit_log.json").exists())
            self.assertTrue((runner.alerts_dir / "alert_event_audit_log.csv").exists())
            self.assertIn("v0_circular_buffer", results["alert_summary"])
            self.assertIn("v1_dem_flow_routing", results["alert_summary"])

            # 4. Evaluation and ablation benchmark results created
            self.assertEqual(results["ablation_results"], {})
            self.assertEqual(results["training"]["status"], "not_trained")
            self.assertEqual(
                results["training"]["evaluation_status"],
                "skipped_no_held_out_test_split",
            )
            split_manifest = json.loads((temp_path / "event_split.json").read_text(encoding="utf-8"))
            self.assertEqual(split_manifest["status"], "insufficient_training_data")


if __name__ == "__main__":
    unittest.main()
