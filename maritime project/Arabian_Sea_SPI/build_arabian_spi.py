
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle, Patch
from scipy.ndimage import gaussian_filter
from shapely.geometry import Point
from shapely.ops import unary_union
from cartopy.io import shapereader
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(
    r"C:\Users\janan\OneDrive\Desktop\maritime project\Arabian_Sea_SPI"
)

SAR_DIR = ROOT / "SAR"
AIS_DIR = ROOT / "AIS"
ENC_DIR = ROOT / "Encounters"

OUT = ROOT / "spi_outputs"
OUT.mkdir(parents=True, exist_ok=True)

LAT0, LAT1 = 8.0, 22.0
LON0, LON1 = 65.0, 76.0
CELL = 0.5

NR = int(round((LAT1 - LAT0) / CELL))
NC = int(round((LON1 - LON0) / CELL))

LAT_EDGES = LAT0 + np.arange(NR + 1) * CELL
LON_EDGES = LON0 + np.arange(NC + 1) * CELL

# Provisional research parameters.
# Verify KDE bandwidth and normalization with the
# reference paper before claiming exact replication.
KDE_BANDWIDTH_KM = 50.0

SPI_WEIGHTS = (0.4, 0.4, 0.2)
PRIORITY_THRESHOLD = 0.30

PROJ = ccrs.PlateCarree()

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "savefig.dpi": 600,
    "figure.facecolor": "white",
})


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def discover(folder, patterns):
    files = []

    for pattern in patterns:
        files.extend(folder.rglob(pattern))

    return sorted(set(
        f for f in files
        if f.is_file() and not f.name.startswith("~$")
    ))


def blank():
    return np.zeros((NR, NC), dtype=np.float64)


def bin_locations(lat, lon, weights=None):
    lat = pd.to_numeric(
        pd.Series(lat), errors="coerce"
    ).to_numpy(dtype=float)

    lon = pd.to_numeric(
        pd.Series(lon), errors="coerce"
    ).to_numpy(dtype=float)

    if weights is None:
        weights = np.ones(len(lat), dtype=float)
    else:
        weights = pd.to_numeric(
            pd.Series(weights), errors="coerce"
        ).to_numpy(dtype=float)

    valid = (
        np.isfinite(lat)
        & np.isfinite(lon)
        & np.isfinite(weights)
        & (lat >= LAT0)
        & (lat < LAT1)
        & (lon >= LON0)
        & (lon < LON1)
    )

    rows = np.floor(
        (lat[valid] - LAT0) / CELL
    ).astype(int)

    cols = np.floor(
        (lon[valid] - LON0) / CELL
    ).astype(int)

    result = blank()

    np.add.at(
        result,
        (rows, cols),
        weights[valid]
    )

    return result


# ============================================================
# 1. PREPARE ARABIAN SEA GRID
# ============================================================

print("\n[1/7] Preparing Arabian Sea grid...")

land_file = shapereader.natural_earth(
    resolution="10m",
    category="physical",
    name="land"
)

land = unary_union(
    list(shapereader.Reader(land_file).geometries())
)

sea_mask = np.zeros((NR, NC), dtype=bool)

for r in range(NR):
    for c in range(NC):

        lat = LAT0 + (r + 0.5) * CELL
        lon = LON0 + (c + 0.5) * CELL

        sea_mask[r, c] = not land.covers(
            Point(lon, lat)
        )

print(f"Grid dimensions: {NR} rows x {NC} columns")
print(f"Total cells: {NR * NC}")
print(f"Marine cells: {sea_mask.sum()}")


# ============================================================
# 2. PROCESS AIS MONTHLY FISHING EFFORT
# ============================================================

print("\n[2/7] Reading AIS monthly files...")

ais_files = discover(
    AIS_DIR,
    ["fleet-monthly-csvs-10-v3-2022-*.csv"]
)

if len(ais_files) != 12:
    raise RuntimeError(
        f"Expected 12 AIS files, found {len(ais_files)} "
        f"in {AIS_DIR}"
    )

ais_monthly = {
    m: blank() for m in range(1, 13)
}

for file in ais_files:

    print(" AIS:", file.name)

    for chunk in pd.read_csv(
        file,
        chunksize=100000,
        low_memory=False
    ):

        chunk.columns = (
            chunk.columns.str.strip().str.lower()
        )

        chunk = chunk.rename(columns={
            "cell_ll_lat": "lat",
            "cell_ll_lon": "lon"
        })

        needed = {
            "lat",
            "lon",
            "month",
            "fishing_hours"
        }

        if not needed.issubset(chunk.columns):
            raise ValueError(
                f"Missing AIS columns in {file.name}: "
                f"{needed - set(chunk.columns)}"
            )

        for col in needed:
            chunk[col] = pd.to_numeric(
                chunk[col],
                errors="coerce"
            )

        if "year" in chunk.columns:
            chunk = chunk[
                pd.to_numeric(
                    chunk["year"],
                    errors="coerce"
                ) == 2022
            ]

        for m, group in chunk.groupby("month"):

            if pd.isna(m):
                continue

            m = int(m)

            if m not in ais_monthly:
                continue

            ais_monthly[m] += bin_locations(
                group["lat"],
                group["lon"],
                group["fishing_hours"]
            )


# ============================================================
# 3. PROCESS SAR DETECTIONS
# ============================================================

print("\n[3/7] Reading original SAR detections...")

sar_files = discover(
    SAR_DIR,
    ["sar_vessel_detections_pipev*.xlsx"]
)

if len(sar_files) != 12:
    raise RuntimeError(
        f"Expected 12 SAR Excel files, found "
        f"{len(sar_files)} in {SAR_DIR}"
    )

sar_monthly = {
    m: blank() for m in range(1, 13)
}

sar_report = []
all_unmatched = []

for file in sar_files:

    print(" SAR:", file.name)

    df = pd.read_excel(file)

    df.columns = (
        df.columns.str.strip().str.lower()
    )

    needed = {"timestamp", "lat", "lon"}

    if not needed.issubset(df.columns):
        raise ValueError(
            f"Missing SAR columns in {file.name}: "
            f"{needed - set(df.columns)}"
        )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True,
        errors="coerce"
    )

    df["lat"] = pd.to_numeric(
        df["lat"],
        errors="coerce"
    )

    df["lon"] = pd.to_numeric(
        df["lon"],
        errors="coerce"
    )

    df = df[
        (df["timestamp"].dt.year == 2022)
        & (df["lat"] >= LAT0)
        & (df["lat"] < LAT1)
        & (df["lon"] >= LON0)
        & (df["lon"] < LON1)
    ].copy()

    if "matched_category" in df.columns:

        category = (
            df["matched_category"]
            .astype("string")
            .str.strip()
            .str.lower()
        )

        unmatched_mask = (
            category.eq("unmatched")
            .fillna(False)
        )

        method = "GFW matched_category=unmatched"

    elif "mmsi" in df.columns:

        mmsi = (
            df["mmsi"]
            .astype("string")
            .str.strip()
            .str.lower()
        )

        unmatched_mask = (
            mmsi.isna()
            | mmsi.isin([
                "",
                "nan",
                "none",
                "null"
            ])
        ).fillna(False)

        method = "missing MMSI proxy"

    else:

        raise ValueError(
            f"{file.name} has neither matched_category "
            "nor mmsi."
        )

    unmatched = df.loc[
        unmatched_mask
    ].copy()

    unmatched["source_file"] = file.name
    unmatched["matching_method"] = method

    all_unmatched.append(unmatched)

    sar_report.append({
        "file": file.name,
        "regional_detections": len(df),
        "unmatched_detections": len(unmatched),
        "matching_method": method
    })

    for m, group in unmatched.groupby(
        unmatched["timestamp"].dt.month
    ):

        sar_monthly[int(m)] += bin_locations(
            group["lat"],
            group["lon"]
        )

pd.DataFrame(sar_report).to_csv(
    OUT / "sar_matching_summary.csv",
    index=False
)

unmatched_df = pd.concat(
    all_unmatched,
    ignore_index=True
)

unmatched_df.to_csv(
    OUT / "sar_unmatched_detections_2022.csv",
    index=False
)

print(
    "Unmatched SAR detections:",
    len(unmatched_df)
)


# ============================================================
# 4. PROCESS ENCOUNTERS — XLSX / CSV / MARKDOWN
# ============================================================

print("\n[4/7] Reading encounters...")

enc_files = discover(
    ENC_DIR,
    ["*.xlsx", "*.csv", "*.md"]
)

if not enc_files:
    raise RuntimeError(
        "No encounter XLSX, CSV or Markdown file "
        f"found in {ENC_DIR}"
    )


def read_encounters(file):

    suffix = file.suffix.lower()

    if suffix == ".xlsx":
        return pd.read_excel(file)

    if suffix == ".csv":
        return pd.read_csv(file)

    # Markdown table support
    lines = file.read_text(
        encoding="utf-8-sig"
    ).splitlines()

    header = None
    rows = []

    for line in lines:

        if not line.strip().startswith("|"):
            continue

        parts = [
            x.strip()
            for x in line.strip().strip("|").split("|")
        ]

        lower = [x.lower() for x in parts]

        if (
            "event_id" in lower
            and "lat" in lower
            and "lon" in lower
        ):
            header = lower
            continue

        if header is None:
            continue

        if len(parts) != len(header):
            continue

        if all(
            re.fullmatch(r"[-:\s]+", x or "-")
            for x in parts
        ):
            continue

        rows.append(parts)

    if header is None:
        raise ValueError(
            f"Could not locate encounter table "
            f"in {file.name}"
        )

    return pd.DataFrame(
        rows,
        columns=header
    )


# Prefer XLSX, then CSV, then Markdown.
priority = {
    ".xlsx": 0,
    ".csv": 1,
    ".md": 2
}

enc_files.sort(
    key=lambda p: (
        priority.get(p.suffix.lower(), 99),
        p.name
    )
)

enc_file = enc_files[0]

print(" Encounter file:", enc_file.name)

enc = read_encounters(enc_file)

enc.columns = (
    enc.columns.str.strip().str.lower()
)

required = {
    "event_id",
    "timestamp",
    "lat",
    "lon"
}

if not required.issubset(enc.columns):
    raise ValueError(
        f"Encounter file columns: {list(enc.columns)}\n"
        f"Required: {sorted(required)}"
    )

# Deduplicate participant-level rows of the same event.
enc["base_event_id"] = (
    enc["event_id"]
    .astype(str)
    .str.replace(
        r"\.[12]$",
        "",
        regex=True
    )
)

enc = enc.drop_duplicates(
    subset=["base_event_id"]
).copy()

enc["timestamp"] = pd.to_datetime(
    enc["timestamp"],
    utc=True,
    errors="coerce"
)

for col in ["lat", "lon"]:
    enc[col] = pd.to_numeric(
        enc[col],
        errors="coerce"
    )

enc = enc[
    (enc["timestamp"].dt.year == 2022)
    & (enc["lat"] >= LAT0)
    & (enc["lat"] < LAT1)
    & (enc["lon"] >= LON0)
    & (enc["lon"] < LON1)
].copy()

enc_monthly = {
    m: blank() for m in range(1, 13)
}

for m, group in enc.groupby(
    enc["timestamp"].dt.month
):

    enc_monthly[int(m)] += bin_locations(
        group["lat"],
        group["lon"]
    )

print(
    "Unique regional encounters:",
    len(enc)
)


# ============================================================
# 5. SAR KDE AND MONTHLY SPI
# ============================================================

print("\n[5/7] Computing SAR KDE and SPI...")

mean_lat = (LAT0 + LAT1) / 2

km_per_lat_degree = 111.2

km_per_lon_degree = (
    111.2 * np.cos(
        np.deg2rad(mean_lat)
    )
)

sigma_rows = (
    KDE_BANDWIDTH_KM
    / (CELL * km_per_lat_degree)
)

sigma_cols = (
    KDE_BANDWIDTH_KM
    / (CELL * km_per_lon_degree)
)


def kde_surface(point_counts):

    return gaussian_filter(
        point_counts,
        sigma=(
            sigma_rows,
            sigma_cols
        ),
        mode="constant",
        cval=0.0
    )


def normalize(grid):

    result = np.zeros_like(grid)

    maximum = np.max(
        grid[sea_mask]
    )

    if maximum > 0:
        result = grid / maximum

    result[~sea_mask] = np.nan

    return result


monthly_spi = []
monthly_kde = []
monthly_report = []

for m in range(1, 13):

    ais = ais_monthly[m]
    sar = sar_monthly[m]
    encounters = enc_monthly[m]

    sar_kde = kde_surface(sar)

    ais_norm = normalize(ais)
    sar_norm = normalize(sar_kde)
    enc_norm = normalize(encounters)

    spi = (
        SPI_WEIGHTS[0] * ais_norm
        + SPI_WEIGHTS[1] * sar_norm
        + SPI_WEIGHTS[2] * enc_norm
    )

    spi[~sea_mask] = np.nan

    monthly_spi.append(spi)
    monthly_kde.append(sar_kde)

    monthly_report.append({
        "month": m,
        "ais_fishing_hours": float(ais.sum()),
        "unmatched_sar_count": float(sar.sum()),
        "encounter_count": float(encounters.sum()),
        "maximum_monthly_spi": float(
            np.nanmax(spi)
        )
    })

annual_spi = np.nanmean(
    np.stack(monthly_spi),
    axis=0
)

annual_spi[~sea_mask] = np.nan

pd.DataFrame(monthly_report).to_csv(
    OUT / "monthly_spi_summary.csv",
    index=False
)

grid_rows = []

for r in range(NR):
    for c in range(NC):

        grid_rows.append({
            "grid_row": r,
            "grid_col": c,
            "latitude": LAT0 + (r + 0.5) * CELL,
            "longitude": LON0 + (c + 0.5) * CELL,
            "marine_cell": bool(
                sea_mask[r, c]
            ),
            "spi": annual_spi[r, c],
            "high_priority": bool(
                sea_mask[r, c]
                and annual_spi[r, c]
                >= PRIORITY_THRESHOLD
            )
        })

pd.DataFrame(grid_rows).to_csv(
    OUT / "arabian_spi_grid_2022.csv",
    index=False
)


# ============================================================
# 6. CARTOGRAPHIC FUNCTIONS
# ============================================================

print("\n[6/7] Generating figures...")


def base_map(ax):

    ax.set_extent(
        [LON0, LON1, LAT0, LAT1],
        crs=PROJ
    )

    ax.add_feature(
        cfeature.OCEAN.with_scale("10m"),
        facecolor="#E5F1F7",
        zorder=0
    )

    ax.add_feature(
        cfeature.LAND.with_scale("10m"),
        facecolor="#E8E5DD",
        zorder=5
    )

    ax.coastlines(
        resolution="10m",
        color="#505B63",
        linewidth=0.9,
        zorder=7
    )

    xticks = np.arange(
        LON0,
        LON1 + 0.01,
        1
    )

    yticks = np.arange(
        LAT0,
        LAT1 + 0.01,
        2
    )

    ax.set_xticks(
        xticks,
        crs=PROJ
    )

    ax.set_yticks(
        yticks,
        crs=PROJ
    )

    ax.set_xticklabels([
        f"{int(x)}°E"
        for x in xticks
    ])

    ax.set_yticklabels([
        f"{int(y)}°N"
        for y in yticks
    ])

    ax.tick_params(
        labelsize=9,
        length=4,
        color="#667783"
    )

    ax.set_xlabel(
        "Longitude",
        labelpad=9
    )

    ax.set_ylabel(
        "Latitude",
        labelpad=9
    )


def save_figure(fig, stem):

    for ext in ["png", "pdf"]:

        fig.savefig(
            OUT / f"{stem}.{ext}",
            dpi=600,
            bbox_inches="tight",
            facecolor="white"
        )

    plt.close(fig)


# ============================================================
# FIGURE 1 — ARABIAN SEA STUDY GRID
# ============================================================

print(" Drawing Figure 1: geographic grid...")

fig = plt.figure(
    figsize=(9, 11)
)

ax = fig.add_subplot(
    111,
    projection=PROJ
)

base_map(ax)

# Draw 0.5-degree longitude lines.
for lon in LON_EDGES:

    ax.plot(
        [lon, lon],
        [LAT0, LAT1],
        color="#7399AB",
        linewidth=0.40,
        alpha=0.80,
        transform=PROJ,
        zorder=3
    )

# Draw 0.5-degree latitude lines.
for lat in LAT_EDGES:

    ax.plot(
        [LON0, LON1],
        [lat, lat],
        color="#7399AB",
        linewidth=0.40,
        alpha=0.80,
        transform=PROJ,
        zorder=3
    )

# Land overlay conceals grid lines on land.
ax.add_feature(
    cfeature.LAND.with_scale("10m"),
    facecolor="#E8E5DD",
    edgecolor="#505B63",
    linewidth=0.8,
    zorder=8
)

ax.set_title(
    "Arabian Sea Study Area and Spatial Grid\n"
    "0.5° × 0.5° Surveillance Cells",
    pad=20
)

ax.text(
    0.03,
    0.025,
    "Study extent: 8–22°N, 65–76°E\n"
    f"Total cells: {NR * NC}\n"
    f"Marine cells: {sea_mask.sum()}",
    transform=ax.transAxes,
    va="bottom",
    fontsize=9,
    bbox={
        "boxstyle": "round,pad=0.55",
        "facecolor": "white",
        "edgecolor": "#A9B8C1",
        "alpha": 0.95
    },
    zorder=10
)

ax.text(
    0.96,
    0.96,
    "N ↑",
    transform=ax.transAxes,
    ha="right",
    va="top",
    fontsize=13,
    fontweight="bold",
    zorder=10
)

save_figure(
    fig,
    "Figure_1_Arabian_Sea_Grid"
)


# ============================================================
# FIGURE 2 — ANNUAL SPI HEATMAP
# ============================================================

print(" Drawing Figure 2: SPI heatmap...")

fig = plt.figure(
    figsize=(10, 11)
)

ax = fig.add_subplot(
    111,
    projection=PROJ
)

base_map(ax)

masked = np.ma.masked_invalid(
    annual_spi
)

mesh = ax.pcolormesh(
    LON_EDGES,
    LAT_EDGES,
    masked,
    cmap="inferno",
    norm=Normalize(
        vmin=0,
        vmax=1
    ),
    shading="flat",
    transform=PROJ,
    zorder=2
)

ax.add_feature(
    cfeature.LAND.with_scale("10m"),
    facecolor="#E8E5DD",
    edgecolor="#505B63",
    linewidth=0.8,
    zorder=6
)

high_cells = np.argwhere(
    sea_mask
    & (annual_spi >= PRIORITY_THRESHOLD)
)

for r, c in high_cells:

    ax.add_patch(
        Rectangle(
            (
                LON0 + c * CELL,
                LAT0 + r * CELL
            ),
            CELL,
            CELL,
            fill=False,
            edgecolor="#00E5FF",
            linewidth=1.2,
            transform=PROJ,
            zorder=9
        )
    )

cb = fig.colorbar(
    mesh,
    ax=ax,
    shrink=0.75,
    pad=0.045,
    aspect=30
)

cb.set_label(
    "Annual Mean Surveillance Priority Index",
    fontsize=10
)

ax.set_title(
    "Surveillance Priority Index — Arabian Sea\n"
    "AIS + Unmatched SAR KDE + Encounters | 2022",
    pad=20
)

ax.legend(
    handles=[
        Patch(
            facecolor="none",
            edgecolor="#00E5FF",
            linewidth=1.5,
            label=(
                "High priority "
                f"(SPI ≥ {PRIORITY_THRESHOLD})"
            )
        )
    ],
    loc="lower left",
    fontsize=8,
    framealpha=0.95
)

fig.text(
    0.5,
    0.035,
    "SPI = 0.4 × AIS + 0.4 × SAR KDE "
    "+ 0.2 × Encounters\n"
    "Monthly normalized surfaces averaged across 2022",
    ha="center",
    fontsize=9
)

save_figure(
    fig,
    "Figure_2_Arabian_Sea_SPI_Heatmap"
)


# ============================================================
# 7. FINAL SUMMARY
# ============================================================

print("\n[7/7] Finished!")

print("\n" + "=" * 55)
print("2022 ARABIAN SEA SPI SUMMARY")
print("=" * 55)

print(
    "SAR workbooks processed:",
    len(sar_files)
)

print(
    "AIS monthly files processed:",
    len(ais_files)
)

print(
    "Regional unmatched SAR detections:",
    len(unmatched_df)
)

print(
    "Regional unique encounters:",
    len(enc)
)

print(
    "Maximum annual SPI:",
    round(
        float(np.nanmax(annual_spi)),
        5
    )
)

print(
    "High-priority cells:",
    len(high_cells)
)

print("\nGenerated files:")

for p in sorted(OUT.iterdir()):
    print(" ", p.name)

print(
    "\nOutput directory:",
    OUT
)
