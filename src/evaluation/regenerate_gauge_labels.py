"""Regenerate causal 1--3 hour USGS-gauge flood targets from archived stage rows."""
from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Official flood stages documented in data/labels/README.md (USGS station pages).
FLOOD_STAGE_FT = {"08165500": 10.0, "08166200": 9.0}
GAUGE_COLUMNS = {"08165500": "usgs_08165500_max_stage_ft", "08166200": "usgs_08166200_max_stage_ft"}
TARGET_COLUMN = "flood_onset_or_exceedance_next_1_3h"

def regenerate(source: Path, destination: Path, comparison_destination: Path) -> None:
    with source.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    by_station_time = {(r["station_id"], r["timestamp_utc"]): r for r in rows}
    output, comparison = [], []
    for row in rows:
        timestamp = datetime.fromisoformat(row["timestamp_utc"].replace("Z", "+00:00"))
        future = [by_station_time.get((row["station_id"], (timestamp + timedelta(hours=h)).isoformat().replace("+00:00", "Z"))) for h in (1, 2, 3)]
        stages = [float(candidate[column]) for candidate in future if candidate for column in GAUGE_COLUMNS.values() if candidate.get(column) not in (None, "")]
        target = "" if not stages else str(int(any(
            float(candidate[column]) >= FLOOD_STAGE_FT[gauge]
            for candidate in future if candidate
            for gauge, column in GAUGE_COLUMNS.items() if candidate.get(column) not in (None, "")
        )))
        output.append({"station_id": row["station_id"], "timestamp_utc": row["timestamp_utc"], TARGET_COLUMN: target,
                       **{column: row.get(column, "") for column in GAUGE_COLUMNS.values()}})
        comparison.append({"station_id": row["station_id"], "timestamp_utc": row["timestamp_utc"],
                           "nws_warning_active": row.get("nws_warning_active", "")})
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=output[0].keys()); writer.writeheader(); writer.writerows(output)
    with comparison_destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=comparison[0].keys()); writer.writeheader(); writer.writerows(comparison)

if __name__ == "__main__":
    labels = Path("data/labels/flood_labels_2025-07-03_2025-07-05.csv")
    regenerate(labels, labels, labels.with_name("nws_warning_comparison_2025-07-03_2025-07-05.csv"))
