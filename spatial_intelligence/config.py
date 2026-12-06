from dataclasses import dataclass
from pathlib import Path
import os


@dataclass(frozen=True)
class SpatialConfig:
    lat_min: float = 8.0
    lat_max: float = 22.0
    lon_min: float = 65.0
    lon_max: float = 76.0
    cell_size: float = 0.5
    year: int = 2022
    months: tuple[int, ...] = tuple(range(1, 13))
    neighbor_mode: str = "8"

    @property
    def n_rows(self) -> int:
        return int(round((self.lat_max - self.lat_min) / self.cell_size))

    @property
    def n_cols(self) -> int:
        return int(round((self.lon_max - self.lon_min) / self.cell_size))

    @property
    def workspace(self) -> Path:
        return Path(__file__).resolve().parents[1]

    @property
    def data_root(self) -> Path:
        if override := os.environ.get("MARITIME_RAW_ROOT"):
            return Path(override).expanduser().resolve()
        candidates = [
            self.workspace / "Arabian_Sea_SPI",
            self.workspace / "maritime project" / "Arabian_Sea_SPI",
        ]
        return next((path for path in candidates if path.exists()), candidates[-1])
