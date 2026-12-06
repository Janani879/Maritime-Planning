from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RegionConfig:
    name: str
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    cell_size: float = 0.5
    year: int = 2022
    base_lat: float = 8.25
    base_lon: float = 65.25

    @property
    def n_rows(self) -> int:
        return int(round((self.lat_max - self.lat_min) / self.cell_size))

    @property
    def n_cols(self) -> int:
        return int(round((self.lon_max - self.lon_min) / self.cell_size))


REGION_CONFIGS = {
    "arabian_sea": RegionConfig(
        name="Arabian Sea",
        lat_min=8.0,
        lat_max=22.0,
        lon_min=65.0,
        lon_max=76.0,
        base_lat=8.25,
        base_lon=65.25,
    ),
    "western_pacific": RegionConfig(
        name="Western Pacific",
        lat_min=0.0,
        lat_max=20.0,
        lon_min=140.0,
        lon_max=160.0,
        base_lat=1.0,
        base_lon=141.0,
    ),
}
