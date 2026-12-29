#!/usr/bin/env python3
"""Train and evaluate the multimodal neural fusion head."""

import sys

from src.pipeline_runner import FlashFloodPipelineRunner


def main() -> int:
    runner = FlashFloodPipelineRunner()
    station_data = runner.run_stage_1_ingestion("data")
    events = runner.run_stage_2_trajectories(station_data)
    runner.run_stage_3_terrain([meta for meta, _ in station_data.values()])
    dataset, _ = runner.run_stage_4_multimodal_inference(events)
    held_out_test = runner.run_training_stage(dataset)
    if not held_out_test.samples:
        print(f"TRAINING NOT STARTED: {runner.training_report['reason']}")
        return 2
    print(f"TRAINING COMPLETE: {runner.training_report['event_names']}")
    print(f"HELD-OUT TEST: {runner.training_report['held_out_test']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
