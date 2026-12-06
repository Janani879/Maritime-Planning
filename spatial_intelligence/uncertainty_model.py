from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import SpatialConfig


@dataclass
class UncertaintyWeights:
    availability: float = 0.25
    sar_confidence: float = 0.20
    matching_confidence: float = 0.20
    disagreement: float = 0.20
    recency: float = 0.15

    def normalized(self) -> "UncertaintyWeights":
        total = (
            self.availability + self.sar_confidence + self.matching_confidence
            + self.disagreement + self.recency
        )
        if total <= 0:
            raise ValueError("Uncertainty weights must have positive sum.")
        return UncertaintyWeights(
            *(float(v / total) for v in (
                self.availability, self.sar_confidence, self.matching_confidence,
                self.disagreement, self.recency
            ))
        )


def minmax(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros_like(values)
    low, high = float(np.min(values[finite])), float(np.max(values[finite]))
    if high <= low:
        return np.zeros_like(values)
    result = np.zeros_like(values)
    result[finite] = (values[finite] - low) / (high - low)
    return result


def build_monthly_uncertainty(
    config: SpatialConfig,
    weights: UncertaintyWeights | None = None,
) -> dict[str, np.ndarray]:
    weights = (weights or UncertaintyWeights()).normalized()
    root = config.data_root
    grid = pd.read_csv(root / "spi_outputs" / "arabian_spi_grid_2022.csv")
    marine = grid["marine_cell"].astype(str).str.lower().isin({"true", "1", "1.0"})
    grid = grid.loc[marine].reset_index(drop=True)
    n = len(grid)
    cell_lookup = {
        (int(r), int(c)): i
        for i, (r, c) in enumerate(zip(grid["grid_row"], grid["grid_col"]))
    }

    ais = np.zeros((12, n), dtype=float)
    sar_count = np.zeros((12, n), dtype=float)
    sar_confidence = np.zeros((12, n), dtype=float)
    sar_matching = np.zeros((12, n), dtype=float)
    encounter = np.zeros((12, n), dtype=float)
    ais_observed = np.zeros((12, n), dtype=bool)
    sar_observed = np.zeros((12, n), dtype=bool)
    encounter_observed = np.zeros((12, n), dtype=bool)

    for month in range(1, 13):
        ais_file = root / "AIS" / f"fleet-monthly-csvs-10-v3-2022-{month:02d}-01.csv"
        ais_df = pd.read_csv(ais_file)
        ais_df.columns = ais_df.columns.str.strip().str.lower()
        lat = pd.to_numeric(ais_df["cell_ll_lat"], errors="coerce")
        lon = pd.to_numeric(ais_df["cell_ll_lon"], errors="coerce")
        hours = pd.to_numeric(ais_df["fishing_hours"], errors="coerce").fillna(0)
        rows = np.floor((lat - config.lat_min) / config.cell_size).astype("Int64")
        cols = np.floor((lon - config.lon_min) / config.cell_size).astype("Int64")
        for r, c, value in zip(rows, cols, hours):
            if pd.isna(r) or pd.isna(c):
                continue
            i = cell_lookup.get((int(r), int(c)))
            if i is not None:
                ais[month - 1, i] += float(value)
                ais_observed[month - 1, i] |= True

    sar_file_paths = sorted((root / "SAR").glob("*.xlsx"))
    for month, sar_file in enumerate(sar_file_paths[:12], start=1):
        sar_df = pd.read_excel(sar_file)
        sar_df.columns = sar_df.columns.str.strip().str.lower()
        lat = pd.to_numeric(sar_df["lat"], errors="coerce")
        lon = pd.to_numeric(sar_df["lon"], errors="coerce")
        presence = pd.to_numeric(sar_df.get("presence_score"), errors="coerce")
        matching = pd.to_numeric(sar_df.get("matching_score"), errors="coerce")
        category = sar_df.get("matched_category", pd.Series("", index=sar_df.index)).astype(str).str.lower()
        unmatched = category.eq("unmatched")
        rows = np.floor((lat - config.lat_min) / config.cell_size).astype("Int64")
        cols = np.floor((lon - config.lon_min) / config.cell_size).astype("Int64")
        for r, c, confidence, match, is_unmatched in zip(rows, cols, presence, matching, unmatched):
            if pd.isna(r) or pd.isna(c) or not bool(is_unmatched):
                continue
            i = cell_lookup.get((int(r), int(c)))
            if i is not None:
                sar_count[month - 1, i] += 1
                sar_confidence[month - 1, i] += float(confidence) if pd.notna(confidence) else 0.0
                sar_matching[month - 1, i] += float(match) if pd.notna(match) else 0.0
                sar_observed[month - 1, i] |= True

    encounters = pd.read_excel(root / "Encounters" / "arabian_sea_encounters_2022.xlsx")
    encounters.columns = encounters.columns.str.strip().str.lower()
    encounters["timestamp"] = pd.to_datetime(encounters["timestamp"], utc=True, errors="coerce")
    encounters["base_event_id"] = encounters["event_id"].astype(str).str.rsplit(".", n=1).str[0]
    encounters = encounters.drop_duplicates(subset=["base_event_id"])
    for month in range(1, 13):
        monthly = encounters[encounters["timestamp"].dt.month == month]
        rows = np.floor((monthly["lat"] - config.lat_min) / config.cell_size).astype("Int64")
        cols = np.floor((monthly["lon"] - config.lon_min) / config.cell_size).astype("Int64")
        for r, c in zip(rows, cols):
            if pd.isna(r) or pd.isna(c):
                continue
            i = cell_lookup.get((int(r), int(c)))
            if i is not None:
                encounter[month - 1, i] += 1
                encounter_observed[month - 1, i] |= True

    availability = (
        ais_observed.astype(float) + sar_observed.astype(float) + encounter_observed.astype(float)
    ) / 3.0
    availability_missing = 1.0 - availability

    sar_confidence_mean = np.divide(
        sar_confidence,
        np.maximum(sar_count, 1.0),
        out=np.zeros_like(sar_confidence),
        where=np.maximum(sar_count, 1.0) > 0,
    )
    sar_detection_uncertainty = 1.0 - np.clip(sar_confidence_mean, 0.0, 1.0)

    sar_match_mean = np.divide(
        sar_matching,
        np.maximum(sar_count, 1.0),
        out=np.zeros_like(sar_matching),
        where=np.maximum(sar_count, 1.0) > 0,
    )
    matching_uncertainty = 1.0 - np.clip(sar_match_mean, 0.0, 1.0)

    source_matrix = np.stack([
        minmax(ais.reshape(-1)).reshape(12, n),
        minmax(sar_count.reshape(-1)).reshape(12, n),
        minmax(encounter.reshape(-1)).reshape(12, n),
    ])
    disagreement = np.nanstd(source_matrix, axis=0)
    disagreement = np.vstack([minmax(disagreement[m]) for m in range(12)])

    recency = np.zeros((12, n), dtype=float)
    observed_any = ais_observed | sar_observed | encounter_observed
    for i in range(n):
        last = -1
        for month in range(12):
            if observed_any[month, i]:
                last = month
            months_since = 12 if last < 0 else month - last
            recency[month, i] = np.clip(months_since / 12.0, 0.0, 1.0)

    uncertainty = (
        weights.availability * availability_missing
        + weights.sar_confidence * sar_detection_uncertainty
        + weights.matching_confidence * matching_uncertainty
        + weights.disagreement * disagreement
        + weights.recency * recency
    )
    uncertainty = np.clip(uncertainty, 0.0, 1.0)

    return {
        "uncertainty": uncertainty,
        "availability_missing": availability_missing,
        "sar_detection_uncertainty": sar_detection_uncertainty,
        "matching_uncertainty": matching_uncertainty,
        "disagreement": disagreement,
        "recency": recency,
        "ais": ais,
        "sar_count": sar_count,
        "encounter": encounter,
        "grid": grid,
    }
