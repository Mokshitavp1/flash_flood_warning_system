"""Tests for the learned risk backend and checkpoint contract."""

from __future__ import annotations

import tempfile
import unittest
import json
from pathlib import Path

from src.model.dataset import MultimodalEventSample, StationAnchoredFloodDataset
from src.model.multimodal_model import MultimodalFlashFloodNet
from src.model.training import (
    InsufficientTrainingDataError,
    LearnedRiskModel,
    NeuralModelTrainer,
    split_by_event,
)
from src.pipeline_runner import FlashFloodPipelineRunner


def _sample(day: str, label: int) -> MultimodalEventSample:
    return MultimodalEventSample(
        sample_id=f"{day}-{label}",
        station_id="station",
        timestamp_utc=f"{day}T12:00:00Z",
        trajectory_patches=[[[[float(label)]], [[float(label)]], [[float(label)]]]],
        trajectory_mask=[1],
        tabular_features=[[float(label)] * 6],
        terrain_features=[float(label)] * 5,
        target_flood_label=label,
        rainfall_1h_mm=float(label),
        rainfall_3h_mm=float(label),
        elevation_m=2000.0,
        is_elevated_terrain=bool(label),
    )


class TestLearnedRiskModel(unittest.TestCase):
    def test_fit_saves_and_reloads_checkpoint_with_held_out_metrics(self):
        samples = [
            _sample("2025-07-01", 0),
            _sample("2025-07-01", 1),
            _sample("2025-07-02", 0),
            _sample("2025-07-02", 1),
            _sample("2025-07-03", 0),
            _sample("2025-07-03", 1),
        ]
        split = split_by_event(samples)
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "risk-model.json"
            report = LearnedRiskModel(learning_rate=0.1).fit(
                split, epochs=5, checkpoint_path=checkpoint
            )
            loaded = LearnedRiskModel.load_checkpoint(checkpoint)

            self.assertTrue(checkpoint.exists())
            self.assertEqual(report["backend"], "pure_python_logistic_sgd")
            self.assertIn("held_out_test", report)
            self.assertEqual(
                loaded.evaluate(split.test).to_dict(),
                report["held_out_test"],
            )

    def test_pipeline_trains_and_reloads_neural_fusion_head(self):
        samples = [
            _sample(day, label)
            for day in ("2025-07-01", "2025-07-02", "2025-07-03")
            for label in (0, 1)
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(__file__).parents[1] / "configs" / "model_config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["training"]["epochs"] = 5
            config["training"]["manifest_path"] = str(Path(temp_dir) / "split.json")
            config["training"]["checkpoint_path"] = str(Path(temp_dir) / "neural-model.json")
            local_config = Path(temp_dir) / "model_config.json"
            local_config.write_text(json.dumps(config), encoding="utf-8")

            runner = FlashFloodPipelineRunner(model_config_path=str(local_config))
            held_out = runner.run_training_stage(StationAnchoredFloodDataset(samples))
            checkpoint = Path(config["training"]["checkpoint_path"])

            self.assertEqual(len(held_out), 2)
            self.assertEqual(
                runner.training_report["backend"],
                "multimodal_neural_fusion_sgd",
            )
            self.assertEqual(runner.training_report["status"], "trained")
            self.assertTrue(checkpoint.exists())

            restored = MultimodalFlashFloodNet(config=config)
            restored.load_checkpoint(checkpoint)
            for sample in held_out.samples:
                self.assertEqual(
                    restored.predict_sample(sample),
                    runner.model.predict_sample(sample),
                )
            runner.evaluation_dir = Path(temp_dir) / "evaluation"
            evaluation = runner.run_stage_6_evaluation(
                StationAnchoredFloodDataset(),
                [],
                evaluation_dataset=held_out,
            )
            self.assertIn("stage_3_multimodal", evaluation)
            self.assertEqual(
                runner.training_report["held_out_test"]["metrics"],
                evaluation["stage_3_multimodal"]["metrics"],
            )
            self.assertTrue(
                (runner.evaluation_dir / "ablation_benchmark_results.json").exists()
            )

    def test_neural_training_requires_both_classes_in_training_events(self):
        samples = [
            _sample("2025-07-01", 0),
            _sample("2025-07-02", 0),
            _sample("2025-07-03", 1),
        ]
        split = split_by_event(samples)
        with self.assertRaises(InsufficientTrainingDataError):
            NeuralModelTrainer(MultimodalFlashFloodNet()).fit(split, epochs=1)


if __name__ == "__main__":
    unittest.main()
