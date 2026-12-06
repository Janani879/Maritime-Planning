from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

from .config import SpatialConfig
from .temporal_persistence import compute_temporal_persistence
from .uncertainty_model import build_monthly_uncertainty


def expected_information_gain(
    uncertainty: np.ndarray,
    observation_availability: np.ndarray,
    persistence: np.ndarray,
    priority: np.ndarray,
    coverage_weight: float = 0.35,
    uncertainty_weight: float = 0.30,
    persistence_weight: float = 0.20,
    priority_weight: float = 0.15,
) -> np.ndarray:
    """Defensible benefit proxy: information value, not raw uncertainty."""
    gain = (
        coverage_weight * (1.0 - observation_availability)
        + uncertainty_weight * uncertainty
        + persistence_weight * persistence
        + priority_weight * priority
    )
    novelty_penalty = np.clip(persistence * 0.25, 0.0, 0.25)
    return np.clip(gain - novelty_penalty, 0.0, 1.0)


def generate_patrol_tasks(
    dbscan_eps: float = 1.0,
    dbscan_min_samples: int = 3,
    priority_threshold: float = 0.30,
    gain_threshold: float = 0.35,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    config = SpatialConfig()
    result = build_monthly_uncertainty(config)
    grid = result["grid"].copy()
    root = config.data_root
    original = pd.read_csv(root / "spi_outputs" / "arabian_spi_grid_2022.csv")
    marine = original["marine_cell"].astype(str).str.lower().isin({"true", "1", "1.0"})
    spi_by_key = {
        (int(r), int(c)): float(spi)
        for r, c, spi in zip(original.loc[marine, "grid_row"], original.loc[marine, "grid_col"], original.loc[marine, "spi"])
    }
    grid["priority_score"] = [
        spi_by_key[(int(r), int(c))] for r, c in zip(grid["grid_row"], grid["grid_col"])
    ]
    observation = result["sar_count"] + result["ais"] + result["encounter"]
    persistence, _, _ = compute_temporal_persistence(observation)
    availability = 1.0 - result["availability_missing"]

    embedding_path = config.workspace / "spatial_intelligence" / "outputs" / "graph_embeddings.pt"
    import torch
    embeddings = torch.load(embedding_path, weights_only=False).numpy()

    task_rows = []
    mapping_rows = []
    for month in range(1, 13):
        m = month - 1
        uncertainty = result["uncertainty"][m]
        persistence_score = persistence[m]
        gain = expected_information_gain(
            uncertainty,
            availability[m],
            persistence_score,
            np.clip(grid["priority_score"].to_numpy(), 0.0, 1.0),
        )
        priority_mask = grid["priority_score"].to_numpy() >= priority_threshold
        gain_mask = gain >= gain_threshold

        priority_cells = np.flatnonzero(priority_mask)
        gain_cells = np.flatnonzero(gain_mask)
        priority_clusters = np.full(len(grid), -1, dtype=int)
        gain_clusters = np.full(len(grid), -1, dtype=int)
        if len(priority_cells):
            priority_clusters[priority_cells] = DBSCAN(
                eps=dbscan_eps, min_samples=dbscan_min_samples
            ).fit_predict(grid.loc[priority_cells, ["latitude", "longitude"]].to_numpy())
        if len(gain_cells):
            gain_clusters[gain_cells] = DBSCAN(
                eps=dbscan_eps, min_samples=dbscan_min_samples
            ).fit_predict(grid.loc[gain_cells, ["latitude", "longitude"]].to_numpy())

        embedding_month = embeddings[m]
        embedding_norm = np.linalg.norm(embedding_month, axis=1)
        embedding_norm = (embedding_norm - embedding_norm.min()) / max(
            float(embedding_norm.max() - embedding_norm.min()), 1e-12
        )

        type_priority = priority_mask
        type_gain = gain_mask & ~priority_mask
        type_mixed = priority_mask & gain_mask
        for i in np.flatnonzero(type_priority | type_gain):
            task_type = "mixed" if type_mixed[i] else ("priority" if type_priority[i] else "information")
            cluster_id = int(priority_clusters[i] if task_type != "information" else gain_clusters[i])
            cluster_id = cluster_id if cluster_id >= 0 else -1
            cluster_index = np.flatnonzero(
                (priority_clusters == cluster_id) if task_type != "information" else (gain_clusters == cluster_id)
            )
            cluster_index = np.asarray([i]) if len(cluster_index) == 0 else cluster_index
            cluster_members = len(cluster_index)

            context_gain = 0.85 * gain[i] + 0.15 * float(embedding_norm[i])
            task_rows.append({
                "task_id": f"{month:02d}-T{i:03d}-{task_type[:3].upper()}",
                "month": month,
                "latitude": float(grid.iloc[i]["latitude"]),
                "longitude": float(grid.iloc[i]["longitude"]),
                "priority_score": float(grid.iloc[i]["priority_score"]),
                "uncertainty_score": float(uncertainty[i]),
                "persistence_score": float(persistence_score[i]),
                "expected_information_gain": float(np.clip(context_gain, 0.0, 1.0)),
                "task_type": task_type,
                "cluster_id": cluster_id,
                "cell_count": int(cluster_members),
                "gat_embedding_norm": float(embedding_norm[i]),
            })
            mapping_rows.append({
                "task_id": f"{month:02d}-T{i:03d}-{task_type[:3].upper()}",
                "month": month,
                "grid_row": int(grid.iloc[i]["grid_row"]),
                "grid_col": int(grid.iloc[i]["grid_col"]),
                "cell_id": f"r{int(grid.iloc[i]['grid_row']):02d}c{int(grid.iloc[i]['grid_col']):02d}",
                "is_dbscan_noise": bool(cluster_id == -1),
            })

    task_df = pd.DataFrame(task_rows)
    mapping_df = pd.DataFrame(mapping_rows)
    output_dir = config.workspace / "spatial_intelligence" / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    task_df.to_csv(output_dir / "patrol_tasks.csv", index=False)
    mapping_df.to_csv(output_dir / "task_cell_mapping.csv", index=False)
    return task_df, mapping_df


if __name__ == "__main__":
    tasks, mappings = generate_patrol_tasks()
    print({"tasks": len(tasks), "mappings": len(mappings)})
