
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "spi_outputs"

# Study region
LAT_MIN, LAT_MAX = 8, 22
LON_MIN, LON_MAX = 65, 76
CELL = 0.5
BANDWIDTH_KM = 50

lat_edges = np.arange(LAT_MIN, LAT_MAX + CELL, CELL)
lon_edges = np.arange(LON_MIN, LON_MAX + CELL, CELL)

# Load already processed unmatched SAR detections
df = pd.read_csv(
    OUT / "sar_unmatched_detections_2022.csv"
)

# Handle common latitude/longitude column names
df.columns = df.columns.str.strip().str.lower()
lat_col = "lat" if "lat" in df.columns else "latitude"
lon_col = "lon" if "lon" in df.columns else "longitude"

df = df.dropna(subset=[lat_col, lon_col])
df = df[
    df[lat_col].between(LAT_MIN, LAT_MAX)
    & df[lon_col].between(LON_MIN, LON_MAX)
]

lat = df[lat_col].to_numpy()
lon = df[lon_col].to_numpy()

# Bin detections into 0.5-degree cells
counts, _, _ = np.histogram2d(
    lat, lon,
    bins=[lat_edges, lon_edges]
)

# Approximate 50 km bandwidth in latitude and longitude
mean_lat = (LAT_MIN + LAT_MAX) / 2
sigma_lat = BANDWIDTH_KM / (111.32 * CELL)
sigma_lon = BANDWIDTH_KM / (
    111.32 * np.cos(np.radians(mean_lat)) * CELL
)

density = gaussian_filter(
    counts.astype(float),
    sigma=(sigma_lat, sigma_lon),
    mode="constant"
)

# Normalize for visualization
density_norm = (
    density / density.max()
    if density.max() > 0
    else density
)

# Read saved grid mask
grid = pd.read_csv(
    OUT / "arabian_spi_grid_2022.csv"
)
grid["marine_cell"] = (
    grid["marine_cell"].astype(str).str.lower() == "true"
)

marine = np.zeros(counts.shape, dtype=bool)

for _, r in grid.iterrows():
    marine[int(r["grid_row"]), int(r["grid_col"])] = (
        r["marine_cell"]
    )

# Use mask for visualization
counts_plot = np.ma.masked_where(~marine, counts)
density_plot = np.ma.masked_where(~marine, density_norm)

# Plot
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "savefig.dpi": 300
})

fig, axes = plt.subplots(
    1, 3, figsize=(18, 8),
    constrained_layout=True
)

fig.suptitle(
    "Spatial Density Estimation of Unmatched SAR Vessel Detections",
    fontsize=18,
    fontweight="bold"
)

def format_map(ax):
    ax.set_xlim(LON_MIN, LON_MAX)
    ax.set_ylim(LAT_MIN, LAT_MAX)
    ax.set_aspect("equal")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_facecolor("#e9edf0")
    ax.grid(
        color="#9ba9b5",
        linestyle=":",
        linewidth=0.5,
        alpha=0.6
    )

# Panel A: raw SAR detections
axes[0].scatter(
    lon, lat,
    s=1.2,
    c="#1565a8",
    alpha=0.18,
    linewidths=0,
    rasterized=True
)
format_map(axes[0])
axes[0].set_title(
    "A  |  Raw SAR Detections",
    pad=14
)

# Panel B: detection counts per grid cell
im1 = axes[1].pcolormesh(
    lon_edges,
    lat_edges,
    counts_plot,
    cmap="YlOrRd",
    shading="flat",
    edgecolors="#ffffff",
    linewidth=0.15
)
format_map(axes[1])
axes[1].set_title(
    "B  |  Grid-Based Detection Counts",
    pad=14
)
fig.colorbar(
    im1, ax=axes[1],
    shrink=0.65,
    label="Detection count"
)

# Panel C: Gaussian KDE approximation
im2 = axes[2].pcolormesh(
    lon_edges,
    lat_edges,
    density_plot,
    cmap="inferno",
    shading="flat",
    vmin=0,
    vmax=1
)
format_map(axes[2])
axes[2].set_title(
    "C  |  Gaussian-Smoothed SAR Density",
    pad=14
)
fig.colorbar(
    im2, ax=axes[2],
    shrink=0.65,
    label="Normalized density"
)

fig.text(
    0.5, 0.025,
    "2022  |  Arabian Sea (8°–22°N, 65°–76°E)"
    "  |  Grid: 0.5° × 0.5°"
    "  |  Approximate bandwidth: 50 km",
    ha="center",
    fontsize=11,
    color="#475569"
)

png = OUT / "Figure_3_SAR_KDE_Process.png"
pdf = OUT / "Figure_3_SAR_KDE_Process.pdf"

fig.savefig(png, dpi=300, bbox_inches="tight")
fig.savefig(pdf, bbox_inches="tight")

print(f"Unmatched SAR detections: {len(df):,}")
print(f"Saved: {png}")
print(f"Saved: {pdf}")

plt.show()
