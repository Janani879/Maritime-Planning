from pathlib import Path

import pandas as pd

from .config import SpatialConfig


def export_grid_aliases(output_dir: Path | None = None) -> dict[str, Path]:
    config = SpatialConfig()
    output_dir = output_dir or config.workspace / "spatial_intelligence" / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    uncertainty = pd.read_csv(output_dir / "monthly_uncertainty.csv")
    persistence = pd.read_csv(output_dir / "temporal_persistence.csv")
    uncertainty.to_csv(output_dir / "uncertainty_grid.csv", index=False)
    persistence.to_csv(output_dir / "persistence_grid.csv", index=False)
    return {
        "uncertainty_grid": output_dir / "uncertainty_grid.csv",
        "persistence_grid": output_dir / "persistence_grid.csv",
    }


if __name__ == "__main__":
    print(export_grid_aliases())
