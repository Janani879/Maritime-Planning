
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "spi_outputs"

df = pd.read_csv(OUT / "arabian_spi_grid_2022.csv")

fig, ax = plt.subplots(figsize=(8, 10))

for _, row in df.iterrows():
    if not row["marine_cell"]:
        continue

    lat = row["latitude"]
    lon = row["longitude"]
    spi = row["spi"]

    color = plt.cm.YlOrRd(
        np.clip(spi, 0, 1)
    )

    ax.add_patch(Rectangle(
        (lon - 0.25, lat - 0.25),
        0.5, 0.5,
        facecolor=color,
        edgecolor="gray",
        linewidth=0.3
    ))

    if pd.notna(spi):
     ax.text(
        lon, lat,
        f"{spi:.2f}",
        ha="center",
        va="center",
        fontsize=4,
        color="black"
    )
ax.set_xlim(65, 76)
ax.set_ylim(8, 22)
ax.set_aspect("equal")
ax.set_xlabel("Longitude (°E)")
ax.set_ylabel("Latitude (°N)")
ax.set_title("Aggregated Grid Values — Annual SPI (2022)")

sm = plt.cm.ScalarMappable(
    cmap="YlOrRd",
    norm=plt.Normalize(0, 1)
)
fig.colorbar(sm, ax=ax, label="SPI")

plt.savefig(
    OUT / "Aggregated_SPI_Grid.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
