
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path(
    r"C:\Users\janan\OneDrive\Desktop\maritime project\Arabian_Sea_SPI"
)

AIS_DIR = ROOT / "AIS"
SAR_DIR = ROOT / "SAR"
ENC_FILE = ROOT / "Encounters" / "arabian_sea_encounters_2022.xlsx"

PROCESSED_SAR = (
    ROOT / "spi_outputs" / "sar_unmatched_detections_2022.csv"
)
SPI_FILE = ROOT / "spi_outputs" / "arabian_spi_grid_2022.csv"

OUT = ROOT / "eda_outputs"
OUT.mkdir(parents=True, exist_ok=True)

YEAR = 2022

LAT_MIN, LAT_MAX = 8, 22
LON_MIN, LON_MAX = 65, 76
CELL = 0.5

NR = int((LAT_MAX - LAT_MIN) / CELL)
NC = int((LON_MAX - LON_MIN) / CELL)

MONTHS = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
]

NAVY = "#244761"
BLUE = "#5083A4"
TEAL = "#4B9394"
ORANGE = "#BB8057"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300
})


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def find_col(df, names, required=True):
    lookup = {
        str(c).strip().lower(): c
        for c in df.columns
    }

    for name in names:
        if name.lower() in lookup:
            return lookup[name.lower()]

    if required:
        raise ValueError(
            f"Missing column from {names}. "
            f"Available: {list(df.columns)}"
        )
    return None


def numeric(series):
    return pd.to_numeric(series, errors="coerce")


def parse_dates(series):
    return pd.to_datetime(
        series, errors="coerce", utc=True
    )


def inside_region(lat, lon):
    return (
        lat.ge(LAT_MIN) & lat.lt(LAT_MAX) &
        lon.ge(LON_MIN) & lon.lt(LON_MAX)
    )


def aggregate_grid(lat, lon, weights=None):
    lat = numeric(lat)
    lon = numeric(lon)

    if weights is None:
        weights = pd.Series(1.0, index=lat.index)
    else:
        weights = numeric(weights)

    valid = (
        inside_region(lat, lon) &
        weights.notna() &
        np.isfinite(weights)
    )

    rows = np.floor(
        (lat.loc[valid].to_numpy() - LAT_MIN) / CELL
    ).astype(int)

    cols = np.floor(
        (lon.loc[valid].to_numpy() - LON_MIN) / CELL
    ).astype(int)

    grid = np.zeros((NR, NC))

    np.add.at(
        grid,
        (rows, cols),
        weights.loc[valid].to_numpy()
    )

    return grid


def save(name):
    plt.savefig(
        OUT / f"{name}.png",
        bbox_inches="tight"
    )
    plt.savefig(
        OUT / f"{name}.pdf",
        bbox_inches="tight"
    )
    plt.close()
    print("Saved:", name)


def draw_map(ax, data, title, marine, normalize=False):
    values = data.astype(float).copy()
    values[~marine] = np.nan

    if normalize:
        maximum = np.nanmax(values)
        if maximum > 0:
            values /= maximum

    im = ax.imshow(
        values,
        origin="lower",
        extent=[LON_MIN, LON_MAX, LAT_MIN, LAT_MAX],
        cmap="YlOrRd",
        interpolation="nearest",
        aspect="equal",
        vmin=0,
        vmax=1 if normalize else None
    )

    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")

    return im


# ==================================================
# STEP 1: LOAD MARINE MASK AND SPI
# ==================================================

print("\nLoading SPI grid...")

spi_df = pd.read_csv(SPI_FILE)

marine = np.zeros((NR, NC), dtype=bool)
spi_grid = np.full((NR, NC), np.nan)

for _, row in spi_df.iterrows():
    r = int(row["grid_row"])
    c = int(row["grid_col"])

    is_marine = (
        str(row["marine_cell"]).strip().lower()
        in ["true", "1", "1.0"]
    )

    marine[r, c] = is_marine

    if is_marine:
        spi_grid[r, c] = float(row["spi"])

print("Marine cells:", marine.sum())


# ==================================================
# STEP 2: LOAD 12 AIS CSV FILES
# ==================================================

print("\nLoading AIS files...")

ais_files = sorted(
    AIS_DIR.glob("fleet-monthly-csvs-10-v3-2022-*.csv")
)

if len(ais_files) != 12:
    raise RuntimeError(
        f"Expected 12 AIS CSV files, found {len(ais_files)}"
    )

ais_grid = np.zeros((NR, NC))
ais_monthly = np.zeros(12)

ais_rows = 0
ais_valid = 0
ais_missing_coords = 0

for file in ais_files:
    print("Reading:", file.name)

    for df in pd.read_csv(
        file,
        chunksize=150000,
        low_memory=False
    ):
        ais_rows += len(df)

        lat_col = find_col(
            df, ["cell_ll_lat", "lat", "latitude"]
        )
        lon_col = find_col(
            df, ["cell_ll_lon", "lon", "longitude"]
        )
        hours_col = find_col(df, ["fishing_hours"])

        lat = numeric(df[lat_col])
        lon = numeric(df[lon_col])
        hours = numeric(df[hours_col])

        ais_missing_coords += int(
            (lat.isna() | lon.isna()).sum()
        )

        if "year" in df.columns:
            years = numeric(df["year"])
        else:
            years = pd.Series(YEAR, index=df.index)

        if "month" in df.columns:
            months = numeric(df["month"])
        else:
            import re
            match = re.search(
                r"2022-(0[1-9]|1[0-2])",
                file.name
            )

            if not match:
                raise ValueError(
                    f"Cannot determine AIS month: {file.name}"
                )

            months = pd.Series(
                int(match.group(1)), index=df.index
            )

        valid = (
            (years == YEAR) &
            months.between(1, 12) &
            inside_region(lat, lon) &
            hours.notna() &
            hours.ge(0)
        )

        ais_valid += int(valid.sum())

        # cell_ll coordinates represent lower-left
        # corners of native GFW cells.
        # Aggregate directly into the 0.5-degree grid.
        ais_grid += aggregate_grid(
            lat.loc[valid],
            lon.loc[valid],
            hours.loc[valid]
        )

        grouped = pd.DataFrame({
            "month": months.loc[valid],
            "hours": hours.loc[valid]
        }).groupby("month")["hours"].sum()

        for month, value in grouped.items():
            ais_monthly[int(month) - 1] += value

print("AIS source rows:", ais_rows)
print("AIS valid region rows:", ais_valid)


# ==================================================
# STEP 3: INSPECT ALL 12 RAW SAR WORKBOOKS
# ==================================================

print("\nLoading 12 SAR workbooks...")

sar_files = sorted(SAR_DIR.glob("*.xlsx"))

if len(sar_files) != 12:
    raise RuntimeError(
        f"Expected 12 SAR workbooks, found {len(sar_files)}"
    )

raw_sar_rows = 0
sar_missing_coords = 0
sar_invalid_dates = 0

raw_unmatched_parts = []

for file in sar_files:
    print("Reading:", file.name)

    df = pd.read_excel(file, engine="openpyxl")
    raw_sar_rows += len(df)

    lat_col = find_col(df, ["lat", "latitude"])
    lon_col = find_col(df, ["lon", "longitude"])
    time_col = find_col(
        df, ["timestamp", "date", "detection_timestamp"]
    )

    lat = numeric(df[lat_col])
    lon = numeric(df[lon_col])
    timestamps = parse_dates(df[time_col])

    sar_missing_coords += int(
        (lat.isna() | lon.isna()).sum()
    )
    sar_invalid_dates += int(timestamps.isna().sum())

    category_col = find_col(
        df, ["matched_category"], required=False
    )

    if category_col is not None:
        unmatched = (
            df[category_col]
            .astype(str)
            .str.strip()
            .str.lower()
            .eq("unmatched")
        )

        valid = (
            (timestamps.dt.year == YEAR) &
            inside_region(lat, lon) &
            unmatched
        )

        raw_unmatched_parts.append(pd.DataFrame({
            "lat": lat.loc[valid],
            "lon": lon.loc[valid],
            "timestamp": timestamps.loc[valid]
        }))

print("Raw SAR source rows:", raw_sar_rows)


# ==================================================
# STEP 4: SELECT CANONICAL UNMATCHED SAR DATA
# ==================================================

# Prefer the processed Phase 1 file because it was
# already used for the final SPI calculation.

if PROCESSED_SAR.exists():
    print("\nUsing Phase 1 processed unmatched SAR file")

    sar = pd.read_csv(PROCESSED_SAR)

    sar["lat"] = numeric(sar["lat"])
    sar["lon"] = numeric(sar["lon"])
    sar["timestamp"] = parse_dates(sar["timestamp"])

    valid = (
        (sar["timestamp"].dt.year == YEAR) &
        inside_region(sar["lat"], sar["lon"])
    )

    if "matched_category" in sar.columns:
        categories = (
            sar["matched_category"]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        if categories.eq("unmatched").any():
            valid &= categories.eq("unmatched")

    sar = sar.loc[valid].copy()

else:
    if not raw_unmatched_parts:
        raise RuntimeError(
            "Cannot identify unmatched SAR detections "
            "from raw workbooks."
        )

    sar = pd.concat(
        raw_unmatched_parts, ignore_index=True
    )

sar["month_num"] = sar["timestamp"].dt.month

sar_grid = aggregate_grid(
    sar["lat"], sar["lon"]
)

sar_monthly = (
    sar.groupby("month_num")
    .size()
    .reindex(range(1, 13), fill_value=0)
    .to_numpy()
)

print("Unmatched SAR detections:", len(sar))


# ==================================================
# STEP 5: LOAD ENCOUNTER WORKBOOK
# ==================================================

print("\nLoading encounters...")

enc = pd.read_excel(ENC_FILE, engine="openpyxl")

enc_source_rows = len(enc)

id_col = find_col(enc, ["event_id", "id"])
lat_col = find_col(enc, ["lat", "latitude"])
lon_col = find_col(enc, ["lon", "longitude"])
time_col = find_col(
    enc, ["timestamp", "start", "start_time", "start_timestamp"]
)

enc_duplicates = int(
    enc.duplicated(subset=[id_col]).sum()
)

enc = enc.drop_duplicates(subset=[id_col]).copy()

enc["lat_num"] = numeric(enc[lat_col])
enc["lon_num"] = numeric(enc[lon_col])
enc["start_dt"] = parse_dates(enc[time_col])

enc_missing_coords = int(
    (
        enc["lat_num"].isna() |
        enc["lon_num"].isna()
    ).sum()
)

enc_invalid_dates = int(
    enc["start_dt"].isna().sum()
)

enc = enc[
    (enc["start_dt"].dt.year == YEAR) &
    inside_region(enc["lat_num"], enc["lon_num"])
].copy()

enc["month_num"] = enc["start_dt"].dt.month

enc_grid = aggregate_grid(
    enc["lat_num"], enc["lon_num"]
)

enc_monthly = (
    enc.groupby("month_num")
    .size()
    .reindex(range(1, 13), fill_value=0)
    .to_numpy()
)

print("Unique encounters:", len(enc))


# ==================================================
# STEP 6: SAVE VALIDATION STATISTICS
# ==================================================

validation = pd.DataFrame([
    {
        "dataset": "AIS",
        "source_rows": ais_rows,
        "valid_region_rows": ais_valid,
        "missing_coordinates": ais_missing_coords
    },
    {
        "dataset": "SAR",
        "source_rows": raw_sar_rows,
        "valid_region_rows": len(sar),
        "missing_coordinates": sar_missing_coords,
        "invalid_dates": sar_invalid_dates
    },
    {
        "dataset": "Encounters",
        "source_rows": enc_source_rows,
        "valid_region_rows": len(enc),
        "missing_coordinates": enc_missing_coords,
        "invalid_dates": enc_invalid_dates,
        "duplicate_event_ids": enc_duplicates
    }
])

validation.to_csv(
    OUT / "EDA_Data_Validation.csv",
    index=False
)

monthly_df = pd.DataFrame({
    "month": MONTHS,
    "ais_fishing_hours": ais_monthly,
    "unmatched_sar_detections": sar_monthly,
    "unique_encounters": enc_monthly
})

monthly_df.to_csv(
    OUT / "EDA_Monthly_Statistics.csv",
    index=False
)

print("\nVALIDATION")
print(validation.to_string(index=False))

if len(sar) != 28167:
    print("WARNING: SAR count differs from 28,167")

if len(enc) != 292:
    print("WARNING: Encounter count differs from 292")

if marine.sum() != 505:
    print("WARNING: Marine cell count differs from 505")


# ==================================================
# FIGURE 1: DATASET OVERVIEW
# ==================================================

fig, ax = plt.subplots(figsize=(12, 5))
ax.axis("off")

ax.text(
    0.5, 0.90,
    "Arabian Sea — Dataset Overview (2022)",
    ha="center", transform=ax.transAxes,
    fontsize=18, weight="bold", color=NAVY
)

ax.text(
    0.5, 0.79,
    "8°–22°N | 65°–76°E | 0.5° × 0.5° Grid",
    ha="center", transform=ax.transAxes,
    fontsize=11, color="#657788"
)

metrics = [
    (f"{len(sar):,}", "Unmatched SAR\nDetections"),
    (f"{len(enc):,}", "Unique Encounter\nEvents"),
    (f"{marine.sum():,}", "Marine Grid\nCells"),
    ("12", "Months of\nObservation")
]

for i, (number, label) in enumerate(metrics):
    x = 0.125 + i * 0.25

    ax.text(
        x, 0.53, number,
        ha="center", transform=ax.transAxes,
        fontsize=27, weight="bold", color=NAVY
    )

    ax.text(
        x, 0.34, label,
        ha="center", transform=ax.transAxes,
        fontsize=11, color="#596D7B"
    )

save("EDA_1_Dataset_Overview")


# ==================================================
# FIGURE 2: TEMPORAL DISTRIBUTION
# ==================================================

fig, axes = plt.subplots(
    3, 1, figsize=(11, 8.5), sharex=True
)

series = [
    ("AIS Fishing Effort", ais_monthly, NAVY, "Fishing hours"),
    ("Unmatched SAR Detections", sar_monthly, BLUE, "Detections"),
    ("Vessel Encounters", enc_monthly, TEAL, "Events")
]

for ax, (title, values, color, ylabel) in zip(axes, series):
    ax.bar(range(12), values, color=color, width=0.7)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.15)

axes[-1].set_xticks(range(12), MONTHS)

fig.suptitle(
    "Monthly Maritime Activity — 2022",
    fontsize=16, weight="bold"
)

fig.tight_layout()
save("EDA_2_Monthly_Activity")


# ==================================================
# FIGURE 3: RAW SAR SPATIAL DISTRIBUTION
# ==================================================

fig, ax = plt.subplots(figsize=(7, 8))

ax.scatter(
    sar["lon"], sar["lat"],
    s=1, alpha=0.17, color=NAVY,
    rasterized=True
)

ax.set_xlim(LON_MIN, LON_MAX)
ax.set_ylim(LAT_MIN, LAT_MAX)
ax.set_aspect("equal")
ax.set_xlabel("Longitude (°E)")
ax.set_ylabel("Latitude (°N)")
ax.set_title("Spatial Distribution of Unmatched SAR Detections")
ax.grid(alpha=0.12)

save("EDA_3_Raw_SAR_Distribution")


# ==================================================
# FIGURE 4: GRID-BASED ACTIVITY
# ==================================================

layers = [
    ("AIS Fishing Effort", ais_grid, "Fishing hours"),
    ("Unmatched SAR Detections", sar_grid, "Detections"),
    ("Vessel Encounters", enc_grid, "Events")
]

fig, axes = plt.subplots(1, 3, figsize=(16, 6))

for ax, (title, grid, unit) in zip(axes, layers):
    im = draw_map(ax, grid, title, marine)
    fig.colorbar(im, ax=ax, shrink=0.7, label=unit)

fig.suptitle(
    "Grid-Based Spatial Activity Distribution — 2022",
    fontsize=16, weight="bold"
)

fig.tight_layout()
save("EDA_4_Grid_Based_Activity")


# ==================================================
# FIGURE 5: GAUSSIAN SAR DENSITY
# ==================================================

# Approximate annual smoothing for EDA.
# Final SPI uses monthly density processing.

sigma_cells = 50.0 / 55.5

sar_smoothed = gaussian_filter(
    sar_grid.astype(float),
    sigma=sigma_cells
)

fig, axes = plt.subplots(1, 3, figsize=(16, 6))

axes[0].scatter(
    sar["lon"], sar["lat"],
    s=0.7, alpha=0.15,
    color=NAVY, rasterized=True
)

axes[0].set_xlim(LON_MIN, LON_MAX)
axes[0].set_ylim(LAT_MIN, LAT_MAX)
axes[0].set_aspect("equal")
axes[0].set_title("A. Raw SAR Detections")
axes[0].set_xlabel("Longitude (°E)")
axes[0].set_ylabel("Latitude (°N)")

im1 = draw_map(
    axes[1], sar_grid,
    "B. Grid-Based Detection Counts", marine
)

im2 = draw_map(
    axes[2], sar_smoothed,
    "C. Gaussian-Smoothed Density", marine
)

fig.colorbar(im1, ax=axes[1], shrink=0.7)
fig.colorbar(im2, ax=axes[2], shrink=0.7)

fig.suptitle(
    "SAR Spatial Density Estimation",
    fontsize=16, weight="bold"
)

fig.tight_layout()
save("EDA_5_SAR_Density_Process")


# ==================================================
# FIGURE 6: CROSS-DATASET COMPARISON
# ==================================================

fig, axes = plt.subplots(1, 3, figsize=(16, 6))

for ax, (title, grid, unit) in zip(axes, layers):
    draw_map(
        ax, grid, title,
        marine, normalize=True
    )

from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

sm = ScalarMappable(
    norm=Normalize(0, 1),
    cmap="YlOrRd"
)

fig.colorbar(
    sm,
    ax=axes.tolist(),
    shrink=0.7,
    label="Normalized annual intensity (0–1)"
)

fig.suptitle(
    "Cross-Dataset Spatial Activity Comparison",
    fontsize=16, weight="bold"
)

fig.subplots_adjust(
    top=0.84, bottom=0.12,
    right=0.88, wspace=0.3
)

save("EDA_6_Cross_Dataset_Comparison")


# ==================================================
# FIGURE 7: ANNUAL SPI DISTRIBUTION
# ==================================================

values = spi_grid[
    marine & np.isfinite(spi_grid)
]

fig, ax = plt.subplots(figsize=(9, 5.5))

ax.hist(
    values,
    bins=25,
    color=NAVY,
    edgecolor="white"
)

ax.axvline(
    0.30,
    color=ORANGE,
    linestyle="--",
    linewidth=2,
    label="High-priority threshold = 0.30"
)

ax.set_title(
    "Annual Surveillance Priority Index Distribution"
)
ax.set_xlabel("Annual SPI")
ax.set_ylabel("Number of Marine Grid Cells")
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.15)

save("EDA_7_SPI_Distribution")


print("\nEDA COMPLETE")
print("AIS monthly files:", len(ais_files))
print("SAR monthly workbooks:", len(sar_files))
print("AIS valid region rows:", ais_valid)
print("Unmatched SAR detections:", len(sar))
print("Unique encounters:", len(enc))
print("Marine grid cells:", marine.sum())
print("Output:", OUT)
