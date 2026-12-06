from pathlib import Path

import numpy as np
import pandas as pd

from .config import SpatialConfig
from .data_validation import validate_phase1
from .graph_builder import export_graph
from .temporal_persistence import compute_temporal_persistence
from .uncertainty_model import build_monthly_uncertainty


def run() -> dict:
    config = SpatialConfig()
    report = validate_phase1(config)
    (config.workspace / "spatial_intelligence" / "outputs").mkdir(parents=True, exist_ok=True)

    uncertainty = build_monthly_uncertainty(config)
    grid = uncertainty["grid"]
    grid = grid.copy()
    grid["spi"] = pd.read_csv(
        config.data_root / "spi_outputs" / "arabian_spi_grid_2022.csv"
    ).loc[
        pd.read_csv(config.data_root / "spi_outputs" / "arabian_spi_grid_2022.csv")["marine_cell"].astype(str).str.lower().isin({"true", "1", "1.0"}),
        "spi",
    ].to_numpy()

    spi = np.vstack([grid["spi"].to_numpy(dtype=float)] * 12)
    persistence, seasonal, hotspot_class = compute_temporal_persistence(
        uncertainty["sar_count"] + uncertainty["ais"] + uncertainty["encounter"]
    )

    features = np.column_stack([
        uncertainty["uncertainty"].mean(axis=0),
        persistence.mean(axis=0),
        spi.mean(axis=0),
        uncertainty["availability_missing"].mean(axis=0),
        uncertainty["sar_detection_uncertainty"].mean(axis=0),
        uncertainty["matching_uncertainty"].mean(axis=0),
        uncertainty["disagreement"].mean(axis=0),
        uncertainty["recency"].mean(axis=0),
    ])

    output_dir = config.workspace / "spatial_intelligence" / "outputs"
    graph_metadata = export_graph(output_dir, grid, features, config, mode="8")
    pd.DataFrame(
        uncertainty["uncertainty"],
        columns=[f"c{i}" for i in range(len(grid))],
    ).assign(month=config.months).to_csv(output_dir / "monthly_uncertainty.csv", index=False)
    pd.DataFrame(
        persistence,
        columns=[f"c{i}" for i in range(len(grid))],
    ).assign(month=config.months).to_csv(output_dir / "temporal_persistence.csv", index=False)
    pd.DataFrame(
        hotspot_class,
        columns=[f"c{i}" for i in range(len(grid))],
    ).assign(month=config.months).to_csv(output_dir / "hotspot_classes.csv", index=False)
    pd.DataFrame({
        "month": config.months,
        "availability_missing": uncertainty["availability_missing"].mean(axis=1),
        "sar_detection_uncertainty": uncertainty["sar_detection_uncertainty"].mean(axis=1),
        "matching_uncertainty": uncertainty["matching_uncertainty"].mean(axis=1),
        "disagreement": uncertainty["disagreement"].mean(axis=1),
        "recency": uncertainty["recency"].mean(axis=1),
    }).to_csv(output_dir / "uncertainty_components.csv", index=False)

    validation_path = output_dir / "phase1_validation.json"
    import json
    validation_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return {"validation": report.to_dict(), "graph": graph_metadata}


if __name__ == "__main__":
    print(run())
