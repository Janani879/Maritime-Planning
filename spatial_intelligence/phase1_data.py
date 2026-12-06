"""Raw-data audit, legacy SPI reconciliation, and cached monthly source grids."""
import hashlib
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from .config import SpatialConfig

SOURCES = ("fishing", "sar", "encounters")
SPI_WEIGHTS = np.array([0.4, 0.4, 0.2])
EARTH_KM = 6371.0088
BANDWIDTH_KM = 50.0
MATCHED_CATEGORIES = {
    "other", "cargo", "fishing", "seismic_vessel", "gear", "passenger", "bunker", "carrier",
}


def grid_index(lat, lon, config=SpatialConfig()):
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    valid = (lat >= config.lat_min) & (lat < config.lat_max)
    valid &= (lon >= config.lon_min) & (lon < config.lon_max)
    idx = np.full(lat.shape, -1, dtype=int)
    idx[valid] = (
        np.floor((lat[valid] - config.lat_min) / config.cell_size).astype(int) * config.n_cols
        + np.floor((lon[valid] - config.lon_min) / config.cell_size).astype(int)
    )
    return idx


def marine_grid(config):
    grid = pd.read_csv(config.data_root / "spi_outputs" / "arabian_spi_grid_2022.csv")
    grid = grid.sort_values(["grid_row", "grid_col"]).reset_index(drop=True)
    expected = np.arange(config.n_rows * config.n_cols)
    index = grid["grid_row"] * config.n_cols + grid["grid_col"]
    lat = config.lat_min + (grid["grid_row"] + 0.5) * config.cell_size
    lon = config.lon_min + (grid["grid_col"] + 0.5) * config.cell_size
    if not (np.array_equal(index, expected) and np.allclose(lat, grid.latitude)
            and np.allclose(lon, grid.longitude)):
        raise ValueError("Archived grid indexing or coordinates do not match the study lattice.")
    grid["marine_cell"] = grid.marine_cell.astype(str).str.lower().isin({"true", "1", "1.0"})
    grid["cell_id"] = [f"r{r:02d}c{c:02d}" for r, c in zip(grid.grid_row, grid.grid_col)]
    delta = np.deg2rad(config.cell_size)
    edge = np.deg2rad(grid.latitude)
    grid["area_km2"] = EARTH_KM**2 * delta * (np.sin(edge + delta/2) - np.sin(edge - delta/2))
    return grid


def _regional(df, config, time, file_month=None):
    df = df.copy()
    for field in ("lat", "lon"):
        df[field] = pd.to_numeric(df[field], errors="coerce")
    date = pd.to_datetime(df[time], errors="coerce", utc=True)
    df["month_index"] = date.dt.month - 1
    df["grid_index"] = grid_index(df.lat, df.lon, config)
    in_region = df.grid_index.ge(0)
    valid = in_region & date.dt.year.eq(config.year)
    stats = {"rows": len(df), "missing_coordinates": int(df[["lat", "lon"]].isna().any(axis=1).sum()),
             "unparsed_time": int(date.isna().sum()), "regional_records_in_year": int(valid.sum()),
             "regional_records_outside_year": int((in_region & date.notna() & ~valid).sum())}
    if file_month is not None:
        stats["regional_filename_month_disagreements"] = int((valid & date.dt.month.ne(file_month)).sum())
    return df.loc[valid].copy(), stats


def _bin(df, size, weights=None):
    index = df.month_index.to_numpy(int) * size + df.grid_index.to_numpy(int)
    return np.bincount(index, weights=weights, minlength=12 * size).reshape(12, size)


def _audit_ais(path, month, config, size):
    pieces = []
    stats = {}
    for chunk in pd.read_csv(path, chunksize=150_000):
        chunk = chunk.rename(columns={"cell_ll_lat": "lat", "cell_ll_lon": "lon"})
        region, counts = _regional(chunk, config, "date", month)
        counts["regional_explicit_month_or_year_disagreements"] = int(
            ((region["month"] != region.month_index + 1) | (region["year"] != config.year)).sum()
        )
        for key, value in counts.items():
            stats[key] = stats.get(key, 0) + value
        pieces.append(region)
    records = pd.concat(pieces, ignore_index=True)
    records["fishing_hours"] = pd.to_numeric(records.fishing_hours, errors="coerce")
    stats["regional_exact_duplicates"] = int(records.duplicated().sum())
    stats["regional_missing_fishing_hours"] = int(records.fishing_hours.isna().sum())
    stats["regional_negative_fishing_hours"] = int(records.fishing_hours.lt(0).sum())
    finite = np.isfinite(records.fishing_hours)
    legacy = records.loc[finite]
    clean = legacy.loc[legacy.fishing_hours.ge(0)].drop_duplicates()
    return (_bin(legacy, size, legacy.fishing_hours), _bin(clean, size, clean.fishing_hours),
            _bin(clean, size), stats)


def _audit_sar(path, month, config):
    records = pd.read_excel(path)
    df, stats = _regional(records, config, "timestamp", month)
    stats["regional_exact_duplicates_in_file"] = int(df.duplicated().sum())
    df["matched_category"] = df.matched_category.astype("string").str.strip().str.lower()
    stats["scene_ids_in_region"] = int(df.scene_id.nunique())
    return df, stats


def _cached_sar(job):
    path, month, config, cache, refresh = job
    fingerprint = f"1-{path.stat().st_size}-{path.stat().st_mtime_ns}"
    prefix = cache / f"sar-{month:02d}-{fingerprint}"
    frame, report = prefix.with_suffix(".parquet"), prefix.with_suffix(".json")
    if not refresh and frame.exists() and report.exists():
        return pd.read_parquet(frame), json.loads(report.read_text(encoding="utf-8"))
    df, stats = _audit_sar(path, month, config)
    df.to_parquet(frame, index=False)
    write_json(report, stats)
    return df, stats


def reconstruct_spi(raw, marine, config, *, legacy=False):
    """Historical Gaussian bandwidth, with optional marine boundary correction."""
    shape = (12, config.n_rows, config.n_cols)
    mask = marine.reshape(shape[1:])
    lat_km = config.cell_size * 111.2
    lon_km = lat_km * np.cos(np.deg2rad((config.lat_min + config.lat_max) / 2))
    sigma = (0, BANDWIDTH_KM / lat_km, BANDWIDTH_KM / lon_km)
    sar = raw[..., 1].reshape(shape)
    if not legacy:
        sar = sar * mask
    smooth = gaussian_filter(sar.astype(float), sigma, mode="constant")
    if not legacy:
        support = gaussian_filter(mask[None].astype(float), sigma, mode="constant")
        smooth = np.divide(smooth, support, out=np.zeros_like(smooth), where=support > 0)
    result = raw[:, marine].copy()
    result[..., 1] = smooth.reshape(12, -1)[:, marine]
    return result


def normalize(values, scales):
    result = np.divide(values, scales, out=np.zeros_like(values, dtype=float), where=scales > 0)
    return np.clip(result, 0, 1)


def fit_scales(values):
    return np.max(values, axis=(0, 1), initial=0)


def past_scales(values):
    maxima = np.max(values, axis=1, keepdims=True)
    return np.concatenate((np.zeros_like(maxima[:1]), np.maximum.accumulate(maxima, axis=0)[:-1]))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def preprocess(cache, config=SpatialConfig(), refresh=False, workers=1):
    """Cache monthly aggregates and the audit keyed to source file revisions."""
    start = perf_counter()
    cache.mkdir(parents=True, exist_ok=True)
    root = config.data_root
    ais_paths = sorted((root / "AIS").glob("*.csv"))
    sar_paths = sorted((root / "SAR").glob("*.xlsx"))
    events_path = root / "Encounters" / "arabian_sea_encounters_2022.xlsx"
    archived = root / "spi_outputs" / "arabian_spi_grid_2022.csv"
    sources = ais_paths + sar_paths + [events_path, archived]
    manifest = {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in sources}
    key = hashlib.sha256(json.dumps([2, manifest], sort_keys=True).encode()).hexdigest()
    arrays_path, report_path = cache / "source_grids.npz", cache / "data_audit.json"
    grid = marine_grid(config)
    marine = grid.marine_cell.to_numpy(bool)
    if not refresh and report_path.is_file() and arrays_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report["cache_key"] == key:
            with np.load(arrays_path) as arrays:
                return grid, dict(arrays), report

    size = len(grid)
    if len(ais_paths) != 12 or len(sar_paths) != 12:
        raise ValueError(f"Expected twelve files per source. Found AIS={len(ais_paths)}, SAR={len(sar_paths)}.")
    legacy = np.zeros((12, size, 3))
    raw, records = np.zeros_like(legacy), np.zeros_like(legacy)
    audit = {"AIS": {}, "SAR": {}}
    for path in ais_paths:
        month = int(re.search(r"-(\d{2})-01\.csv$", path.name)[1])
        print(f"Reading AIS {month:02d}", flush=True)
        old, activity, support, stats = _audit_ais(path, month, config, size)
        legacy[..., 0] += old
        raw[..., 0] += activity
        records[..., 0] += support
        audit["AIS"][path.name] = stats

    jobs = [(path, int(re.search(r"2022(\d{2})", path.name)[1]), config, cache, refresh) for path in sar_paths]
    sar_frames = []
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        for path, (df, stats) in zip(sar_paths, pool.map(_cached_sar, jobs)):
            print(f"Processed SAR {path.name}", flush=True)
            audit["SAR"][path.name] = stats
            sar_frames.append(df)
    all_sar = pd.concat(sar_frames, ignore_index=True)
    legacy[..., 1] = _bin(all_sar.loc[all_sar.matched_category.eq("unmatched").fillna(False)], size)
    sar = all_sar.drop_duplicates()
    known = sar.matched_category.isin(MATCHED_CATEGORIES | {"matched", "unmatched"})
    unmatched = sar.loc[sar.matched_category.eq("unmatched").fillna(False)]
    raw[..., 1] = _bin(unmatched, size)
    records[..., 1] = _bin(sar.loc[known], size)
    presence = pd.to_numeric(sar.loc[known, "presence_score"], errors="coerce")
    quality_rows = sar.loc[presence.index[presence.between(0, 1)]]
    qcount = _bin(quality_rows, size)
    qsum = _bin(quality_rows, size, presence.loc[quality_rows.index])
    quality = np.divide(qsum, qcount, out=np.full_like(qsum, np.nan), where=qcount > 0)

    encounter = pd.read_excel(events_path)
    encounter["base_event_id"] = encounter.event_id.astype("string").str.replace(r"\.[12]$", "", regex=True)
    first = encounter.dropna(subset=["base_event_id"]).drop_duplicates("base_event_id")
    historic, _ = _regional(first, config, "timestamp")
    legacy[..., 2] = _bin(historic, size)
    event_rows, event_stats = _regional(encounter, config, "timestamp")
    events = event_rows.dropna(subset=["base_event_id"]).drop_duplicates("base_event_id")
    raw[..., 2] = _bin(events, size)
    records[..., 2] = raw[..., 2]
    event_stats.update(participants=len(encounter), unique_event_ids=len(first),
                       regional_unique_events=len(events),
                       participant_exact_duplicates=int(encounter.duplicated().sum()),
                       missing_event_ids=int(encounter.base_event_id.isna().sum()),
                       event_ids_spanning_grid_or_month=int(
                           (event_rows.groupby("base_event_id")[["grid_index", "month_index"]]
                            .nunique().gt(1).any(axis=1)).sum()))

    baseline = reconstruct_spi(legacy, marine, config, legacy=True)
    baseline_monthly = normalize(baseline, baseline.max(axis=1, keepdims=True)) @ SPI_WEIGHTS
    archived_spi = grid.loc[marine, "spi"].to_numpy()
    reconstructed = baseline_monthly.mean(axis=0)
    categories = {str(k): int(v) for k, v in all_sar.matched_category.value_counts(dropna=False).items()}
    match_detail = sar.assign(mmsi_available=sar.mmsi.notna()).groupby("matched_category", dropna=False)
    from cartopy.io import shapereader
    from shapely import covers, points, union_all
    land_path = shapereader.natural_earth(resolution="10m", category="physical", name="land")
    reader = shapereader.Reader(land_path)
    try:
        land = union_all(list(reader.geometries()))
    finally:
        reader.close()
    recomputed_marine = ~covers(land, points(grid.longitude, grid.latitude))
    audit.update({
        "cache_key": key, "source_files": manifest,
        "grid_cells": size, "marine_cells": int(marine.sum()), "area_km2_min_max": [
            float(grid.area_km2.min()), float(grid.area_km2.max())],
        "archived_annual_threshold_0_30": int((archived_spi >= .30).sum()),
        "reproduced_annual_threshold_0_30": int((reconstructed >= .30).sum()),
        "annual_spi_max": float(reconstructed.max()),
        "annual_spi_max_absolute_difference": float(np.max(np.abs(reconstructed - archived_spi))),
        "unmatched_sar_original": int(legacy[..., 1].sum()),
        "unmatched_sar_deduplicated": len(unmatched),
        "regional_sar_match_categories": categories,
        "sar_category_mmsi_record_counts": {str(k): int(v) for k, v in match_detail.mmsi_available.sum().items()},
        "sar_classified_matched_records": int((known & ~sar.matched_category.eq("unmatched")).sum()),
        "sar_unresolved_match_records": int((~known).sum()),
        "regional_sar_exact_duplicates": len(all_sar) - len(sar),
        "marine_mask_center_disagreements": int(np.count_nonzero(recomputed_marine != marine)),
        "sar_score_statistics": {
            name: {"missing": int(scores.isna().sum()), "minimum": float(scores.min()),
                   "maximum": float(scores.max()),
                   "outside_zero_one": int((scores.notna() & ~scores.between(0, 1)).sum()),
                   "missing_unmatched": int(scores.loc[unmatched.index].isna().sum())}
            for name in ("presence_score", "matching_score", "fishing_score")
            for scores in [pd.to_numeric(all_sar[name], errors="coerce")]
        },
        "encounters": event_stats,
        "marine_totals": dict(zip(SOURCES, raw[:, marine].sum(axis=(0, 1)).tolist())),
        "nonmarine_totals": dict(zip(SOURCES, raw[:, ~marine].sum(axis=(0, 1)).tolist())),
        "available_marine_cell_months": dict(zip(SOURCES, (records[:, marine] > 0).sum(axis=(0, 1)).tolist())),
        "coverage": "unknown; detection scene identifiers and dates do not delineate footprints",
        "preprocessing_seconds": perf_counter() - start,
    })
    arrays = {"raw": raw, "records": records, "quality": quality, "legacy_monthly": baseline_monthly}
    tmp = cache / "source_grids.tmp.npz"
    np.savez_compressed(tmp, **arrays)
    tmp.replace(arrays_path)
    write_json(report_path, audit)
    return grid, arrays, audit

