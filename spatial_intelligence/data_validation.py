from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .config import SpatialConfig


@dataclass
class ValidationReport:
    phase1_valid: bool
    discrepancies: list[str]
    counts: dict[str, int]
    schemas: dict[str, list[str]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase1_valid": self.phase1_valid,
            "discrepancies": self.discrepancies,
            "counts": self.counts,
            "schemas": self.schemas,
        }


def validate_phase1(config: SpatialConfig | None = None) -> ValidationReport:
    config = config or SpatialConfig()
    root = config.data_root
    discrepancies: list[str] = []
    schemas: dict[str, list[str]] = {}

    grid = pd.read_csv(root / "spi_outputs" / "arabian_spi_grid_2022.csv")
    schemas["spi_grid"] = grid.columns.tolist()
    marine = grid["marine_cell"].astype(str).str.lower().isin({"true", "1", "1.0"})
    marine_count = int(marine.sum())
    high_count = int(grid.loc[marine, "high_priority"].astype(str).str.lower().isin({"true", "1", "1.0"}).sum())
    spi_max = float(grid.loc[marine, "spi"].max())
    if len(grid) != 616:
        discrepancies.append(f"Grid has {len(grid)} rows; expected 616.")
    if marine_count != 505:
        discrepancies.append(f"Marine grid has {marine_count} cells; expected 505.")
    if high_count != 7:
        discrepancies.append(f"High-priority count is {high_count}; expected 7.")
    if abs(spi_max - 0.7686187343798915) > 1e-9:
        discrepancies.append(f"SPI maximum is {spi_max}; expected 0.76862.")

    unmatched = pd.read_csv(root / "spi_outputs" / "sar_unmatched_detections_2022.csv")
    schemas["unmatched_sar"] = unmatched.columns.tolist()
    unmatched_count = len(unmatched)
    if unmatched_count != 28167:
        discrepancies.append(f"Unmatched SAR rows are {unmatched_count}; expected 28167.")

    encounter = pd.read_excel(root / "Encounters" / "arabian_sea_encounters_2022.xlsx")
    schemas["encounters"] = encounter.columns.tolist()
    if "timestamp" not in encounter.columns:
        discrepancies.append("Encounter data lacks required timestamp column.")
    else:
        parsed = pd.to_datetime(encounter["timestamp"], utc=True, errors="coerce")
        if parsed.isna().any():
            discrepancies.append("Some encounter timestamp values cannot be parsed.")
    encounter_ids = encounter["event_id"].astype(str)
    unique_encounters = int(encounter_ids.str.rsplit(".", n=1).str[0].nunique()) if "event_id" in encounter else 0
    if unique_encounters != 292:
        discrepancies.append(f"Unique encounter events are {unique_encounters}; expected 292.")

    ais_files = sorted((root / "AIS").glob("fleet-monthly-csvs-10-v3-2022-*.csv"))
    schemas["ais_example"] = pd.read_csv(ais_files[0], nrows=5).columns.tolist() if ais_files else []
    sar_files = sorted((root / "SAR").glob("*.xlsx"))
    schemas["sar_example"] = pd.read_excel(sar_files[0], nrows=5).columns.tolist() if sar_files else []
    if len(ais_files) != 12:
        discrepancies.append(f"Found {len(ais_files)} AIS monthly files; expected 12.")
    if len(sar_files) != 12:
        discrepancies.append(f"Found {len(sar_files)} SAR monthly files; expected 12.")

    report = ValidationReport(
        phase1_valid=not discrepancies,
        discrepancies=discrepancies,
        counts={
            "grid_rows": len(grid),
            "marine_cells": marine_count,
            "high_priority_cells": high_count,
            "unmatched_sar_detections": unmatched_count,
            "participant_encounter_rows": len(encounter),
            "unique_encounters": unique_encounters,
            "ais_months": len(ais_files),
            "sar_months": len(sar_files),
        },
        schemas=schemas,
    )
    return report
