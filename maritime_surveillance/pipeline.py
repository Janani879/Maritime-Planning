from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

from .config import RegionConfig
from .routing import MaritimeACO


def minmax(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    low = float(np.nanmin(values))
    high = float(np.nanmax(values))
    if high <= low:
        return np.zeros_like(values)
    return (values - low) / (high - low)


def load_arabian_spi_grid(project_root: Path) -> pd.DataFrame:
    candidates = [
        project_root / "Arabian_Sea_SPI",
        project_root / "maritime project" / "Arabian_Sea_SPI",
    ]
    arabian_root = next(
        (candidate for candidate in candidates if candidate.exists()),
        None,
    )
    if arabian_root is None:
        raise FileNotFoundError(
            "Could not locate Arabian_Sea_SPI under the project workspace"
        )
    grid_file = arabian_root / "spi_outputs" / "arabian_spi_grid_2022.csv"
    if not grid_file.exists():
        raise FileNotFoundError(
            f"Arabian Sea SPI grid not found: {grid_file}"
        )
    frame = pd.read_csv(grid_file)
    required = {
        "grid_row",
        "grid_col",
        "latitude",
        "longitude",
        "marine_cell",
        "spi",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"SPI grid is missing required columns: {sorted(missing)}")
    marine = frame["marine_cell"].astype(str).str.lower().isin(
        {"true", "1", "1.0"}
    )
    frame = frame.loc[marine].copy()
    frame = _enrich_arabian_grid(frame, project_root)
    return frame


def _grid_key(frame: pd.DataFrame, lat: pd.Series, lon: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    lat0 = float(frame["latitude"].min()) - 0.25
    lon0 = float(frame["longitude"].min()) - 0.25
    rows = np.floor((lat.to_numpy(dtype=float) - lat0) / 0.5).astype(int)
    cols = np.floor((lon.to_numpy(dtype=float) - lon0) / 0.5).astype(int)
    valid = (
        np.isfinite(rows)
        & np.isfinite(cols)
        & (rows >= 0)
        & (cols >= 0)
        & (rows < frame["grid_row"].max() + 1)
        & (cols < frame["grid_col"].max() + 1)
    )
    return rows, cols


def _enrich_arabian_grid(frame: pd.DataFrame, project_root: Path) -> pd.DataFrame:
    frame = frame.copy()
    frame["ais_fishing_hours"] = 0.0
    frame["unmatched_sar_count"] = 0.0
    frame["encounter_count"] = 0.0
    frame["months_since_observation"] = 12.0

    candidates = [
        project_root / "Arabian_Sea_SPI",
        project_root / "maritime project" / "Arabian_Sea_SPI",
    ]
    arabian = next(
        (candidate for candidate in candidates if candidate.exists()),
        project_root / "Arabian_Sea_SPI",
    )
    ais_dir = arabian / "AIS"
    sar_file = arabian / "spi_outputs" / "sar_unmatched_detections_2022.csv"
    encounter_file = arabian / "Encounters" / "arabian_sea_encounters_2022.xlsx"

    if ais_dir.exists():
        ais_files = sorted(ais_dir.glob("fleet-monthly-csvs-10-v3-2022-*.csv"))
        ais_map: dict[tuple[int, int], float] = {}
        month_map: dict[tuple[int, int], int] = {}
        for file in ais_files:
            month = int(file.name.split("2022-")[-1].split("-")[0])
            data = pd.read_csv(file, usecols=lambda name: name.lower() in {
                "cell_ll_lat", "cell_ll_lon", "fishing_hours", "month"
            }, low_memory=False)
            data.columns = data.columns.str.strip().str.lower()
            lat = pd.to_numeric(data.get("cell_ll_lat"), errors="coerce")
            lon = pd.to_numeric(data.get("cell_ll_lon"), errors="coerce")
            hours = pd.to_numeric(data.get("fishing_hours"), errors="coerce").fillna(0.0)
            rows = np.floor((lat - 8.0) / 0.5).astype("Int64")
            cols = np.floor((lon - 65.0) / 0.5).astype("Int64")
            for r, c, value in zip(rows, cols, hours):
                if pd.isna(r) or pd.isna(c):
                    continue
                key = (int(r), int(c))
                ais_map[key] = ais_map.get(key, 0.0) + float(value)
                month_map[key] = max(month_map.get(key, 0), month)
        for index, row in frame.iterrows():
            key = (int(row["grid_row"]), int(row["grid_col"]))
            frame.at[index, "ais_fishing_hours"] = ais_map.get(key, 0.0)
            if key in month_map:
                frame.at[index, "months_since_observation"] = min(
                    frame.at[index, "months_since_observation"],
                    max(0, 12 - month_map[key]),
                )

    if sar_file.exists():
        sar = pd.read_csv(sar_file)
        sar.columns = sar.columns.str.strip().str.lower()
        lat = pd.to_numeric(sar.get("lat"), errors="coerce")
        lon = pd.to_numeric(sar.get("lon"), errors="coerce")
        timestamp = pd.to_datetime(sar.get("timestamp"), utc=True, errors="coerce")
        rows = np.floor((lat - 8.0) / 0.5).astype("Int64")
        cols = np.floor((lon - 65.0) / 0.5).astype("Int64")
        for r, c in zip(rows, cols):
            if pd.isna(r) or pd.isna(c):
                continue
            matches = (frame["grid_row"] == int(r)) & (frame["grid_col"] == int(c))
            if matches.any():
                indices = frame.index[matches]
                frame.loc[indices, "unmatched_sar_count"] += 1.0

    if encounter_file.exists():
        encounters = pd.read_excel(encounter_file)
        encounters.columns = encounters.columns.str.strip().str.lower()
        lat = pd.to_numeric(encounters.get("lat"), errors="coerce")
        lon = pd.to_numeric(encounters.get("lon"), errors="coerce")
        rows = np.floor((lat - 8.0) / 0.5).astype("Int64")
        cols = np.floor((lon - 65.0) / 0.5).astype("Int64")
        for r, c in zip(rows, cols):
            if pd.isna(r) or pd.isna(c):
                continue
            matches = (frame["grid_row"] == int(r)) & (frame["grid_col"] == int(c))
            if matches.any():
                frame.loc[frame.index[matches], "encounter_count"] += 1.0
    return frame


def build_features(
    frame: pd.DataFrame,
    config: RegionConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build bounded uncertainty-aware priority and information-gain proxies."""
    priority = minmax(frame["spi"].to_numpy(dtype=float))
    ais = np.asarray(frame.get("ais_fishing_hours", np.zeros(len(frame))), dtype=float)
    sar = np.asarray(frame.get("unmatched_sar_count", np.zeros(len(frame))), dtype=float)
    enc = np.asarray(frame.get("encounter_count", np.zeros(len(frame))), dtype=float)

    source_matrix = np.vstack([minmax(ais), minmax(sar), minmax(enc)])
    disagreement = np.nanstd(source_matrix, axis=0)
    disagreement = minmax(disagreement)

    observation_availability = (
        (minmax(ais) > 0).astype(float)
        + (minmax(sar) > 0).astype(float)
        + (minmax(enc) > 0).astype(float)
    ) / 3.0
    recency = 1.0 - minmax(np.asarray(frame.get("months_since_observation", np.ones(len(frame))), dtype=float))
    temporal_persistence = minmax(priority * (0.7 + 0.3 * recency))

    uncertainty = (
        0.35 * disagreement
        + 0.25 * (1.0 - observation_availability)
        + 0.20 * (1.0 - temporal_persistence)
        + 0.20 * (1.0 - recency)
    )
    uncertainty = np.clip(uncertainty, 0.0, 1.0)

    information_gain = (
        0.55 * uncertainty
        + 0.25 * (1.0 - observation_availability)
        + 0.20 * priority
    )
    information_gain = np.clip(information_gain, 0.0, 1.0)
    spatial_coordinates = frame[["latitude", "longitude"]].to_numpy(dtype=float)
    return priority, uncertainty, information_gain, spatial_coordinates


def graph_attention_embedding(
    coordinates: np.ndarray,
    features: np.ndarray,
    k: int = 8,
) -> np.ndarray:
    """Deterministic spatial attention embedding when PyTorch GAT is not trained."""
    n = len(coordinates)
    if n == 0:
        return features.copy()
    embedding = features.copy()
    for i in range(n):
        delta = coordinates - coordinates[i]
        distance = np.sqrt(delta[:, 0] ** 2 + delta[:, 1] ** 2)
        neighbours = np.argsort(distance)[1:k + 1]
        if len(neighbours) == 0:
            continue
        weights = np.exp(-distance[neighbours] / 1.5)
        weights /= weights.sum()
        embedding[i] = 0.6 * features[i] + 0.4 * np.sum(
            features[neighbours] * weights[:, None],
            axis=0,
        )
    return embedding


def generate_tasks(
    priority: np.ndarray,
    information_gain: np.ndarray,
    uncertainty: np.ndarray,
    coordinates: np.ndarray,
    priority_threshold: float = 0.30,
) -> tuple[list[int], list[int], np.ndarray]:
    priority_mask = priority >= priority_threshold
    priority_indices = np.flatnonzero(priority_mask).tolist()
    gap_indices = np.flatnonzero(
        (information_gain >= 0.30) | ((uncertainty >= 0.45) & (priority >= 0.15))
    ).tolist()

    if priority_indices:
        coords = coordinates[priority_indices]
        labels = DBSCAN(eps=1.5, min_samples=1).fit_predict(coords)
        unique_labels = np.unique(labels)
        priority_cluster_centres: list[int] = []
        for label in unique_labels:
            cluster = np.asarray(priority_indices)[labels == label]
            cluster_priority = priority[cluster]
            priority_cluster_centres.append(int(cluster[np.argmax(cluster_priority)]))
        priority_indices = priority_cluster_centres

    combined = np.unique(priority_indices + gap_indices).tolist()
    return priority_indices, gap_indices, np.asarray(combined, dtype=int)


def run_region_pipeline(
    project_root: Path,
    config: RegionConfig,
    seed: int = 42,
    aco_iterations: int = 30,
) -> dict[str, Any]:
    if config.name == "Arabian Sea":
        frame = load_arabian_spi_grid(project_root)
    else:
        raise ValueError(
            "Western Pacific data is not bundled. "
            "Provide a regional grid with grid_row, grid_col, latitude, "
            "longitude, marine_cell, and spi columns."
        )

    priority, uncertainty, information_gain, coordinates = build_features(frame, config)
    features = np.column_stack([priority, uncertainty, information_gain])
    embeddings = graph_attention_embedding(coordinates, features)
    priority_indices, gap_indices, task_indices = generate_tasks(
        priority,
        information_gain,
        uncertainty,
        coordinates,
    )

    task_priority = priority[task_indices]
    task_information = information_gain[task_indices]
    task_coordinates = coordinates[task_indices]

    aco = MaritimeACO(
        points=task_coordinates,
        priority=task_priority,
        information=task_information,
        base=(config.base_lat, config.base_lon),
        n_vessels=3,
        max_route_km=1800.0,
        seed=seed,
    )

    fixed_dual = aco.solve(
        iterations=aco_iterations,
        algorithm="dual",
        lambda_priority=0.65,
    )
    greedy = MaritimeACO(
        points=task_coordinates,
        priority=task_priority,
        information=task_information,
        base=(config.base_lat, config.base_lon),
        n_vessels=3,
        seed=seed,
    ).solve(iterations=1, algorithm="greedy")
    conventional = MaritimeACO(
        points=task_coordinates,
        priority=task_priority,
        information=task_information,
        base=(config.base_lat, config.base_lon),
        n_vessels=3,
        seed=seed,
    ).solve(iterations=aco_iterations, algorithm="aco")

    return {
        "region": config.name,
        "grid_cells": len(frame),
        "priority_tasks": len(priority_indices),
        "information_gap_tasks": len(gap_indices),
        "combined_tasks": len(task_indices),
        "mean_uncertainty": float(np.mean(uncertainty)),
        "mean_information_gain": float(np.mean(information_gain)),
        "embedding_mean": float(np.mean(embeddings)),
        "fixed_dual": fixed_dual,
        "greedy": greedy,
        "conventional_aco": conventional,
    }
