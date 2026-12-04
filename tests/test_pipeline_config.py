"""Regression tests for the configured HydroAlert study area."""

from __future__ import annotations

import json
import unittest
from pathlib import Path


class TestPipelineConfig(unittest.TestCase):
    def test_region_is_kerrville_texas_hill_country(self):
        config_path = Path(__file__).resolve().parents[1] / "configs" / "pipeline_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        region = config["region"]

        self.assertEqual(region["name"], "Kerrville_Texas_Hill_Country")
        self.assertIn("Kerrville", region["description"])
        self.assertIn("Texas Hill Country", region["description"])
        self.assertLess(region["bbox"]["min_lat"], 30.0474)
        self.assertGreater(region["bbox"]["max_lat"], 30.0474)
        self.assertLess(region["bbox"]["min_lon"], -99.1403)
        self.assertGreater(region["bbox"]["max_lon"], -99.1403)
        serialized = json.dumps(region).lower()
        self.assertNotIn("new mexico", serialized)
        self.assertNotIn("colorado", serialized)


if __name__ == "__main__":
    unittest.main()
