from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics.pairwise import haversine_distances

from .config import SpatialConfig


def build_spatial_graph(
    grid: pd.DataFrame,
    features: np.ndarray,
    config: SpatialConfig,
    mode: str = "8",
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    n = len(grid)
    if mode not in {"4", "8"}:
        raise ValueError("Spatial connectivity must be 4 or 8.")
    if grid.duplicated(["grid_row", "grid_col"]).any():
        raise ValueError("Grid nodes must have unique row and column coordinates.")
    if "marine_cell" in grid and not grid["marine_cell"].all():
        raise ValueError("The spatial graph accepts marine nodes only.")
    row_lookup = {
        (int(r), int(c)): i
        for i, (r, c) in enumerate(zip(grid["grid_row"], grid["grid_col"]))
    }
    directed_edges: set[tuple[int, int]] = set()
    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if mode == "8":
        offsets += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    for i, (_, row) in enumerate(grid.iterrows()):
        r, c = int(row["grid_row"]), int(row["grid_col"])
        for dr, dc in offsets:
            neighbor = row_lookup.get((r + dr, c + dc))
            if neighbor is not None:
                directed_edges.add((i, neighbor))
    edge_index = torch.tensor(sorted(directed_edges), dtype=torch.long).reshape(-1, 2).t().contiguous()
    node_features = torch.tensor(features, dtype=torch.float32)
    metadata = {
        "connectivity": "8-neighbor" if mode == "8" else "4-neighbor",
        "node_count": n,
        "edge_count": edge_index.shape[1],
        "rationale": (
            "Eight-neighbor connectivity captures diagonal spatial context but is not "
            "claimable as vessel navigability."
        ),
    }
    return edge_index, node_features, metadata


def geographic_graph(grid, config, mode):
    edges, _, metadata = build_spatial_graph(grid, np.empty((len(grid), 0)), config, mode)
    source, target = edges.numpy()
    coordinates = np.deg2rad(grid[["latitude", "longitude"]].to_numpy())
    distances = 6371.0088 * haversine_distances(coordinates)
    kilometers = distances[source, target]
    adjacency = csr_matrix((np.ones(len(source)), (source, target)), shape=(len(grid), len(grid)))
    count, labels = connected_components(adjacency, directed=False)
    metadata.update(component_count=int(count), component_sizes=np.bincount(labels).tolist(),
                    distance_scale_km=float(kilometers.max(initial=1)))
    edge_features = torch.tensor(kilometers[:, None] / metadata["distance_scale_km"], dtype=torch.float32)
    return edges, edge_features, distances, labels, metadata


def export_graph(
    output_dir: Path,
    grid: pd.DataFrame,
    features: np.ndarray,
    config: SpatialConfig,
    mode: str = "8",
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    edge_index, node_features, metadata = build_spatial_graph(grid, features, config, mode)
    torch.save(
        {
            "edge_index": edge_index,
            "node_features": node_features,
            "node_ids": torch.tensor(grid.index.to_numpy(), dtype=torch.long),
            "grid_row": torch.tensor(grid["grid_row"].to_numpy(), dtype=torch.long),
            "grid_col": torch.tensor(grid["grid_col"].to_numpy(), dtype=torch.long),
            "latitude": torch.tensor(grid["latitude"].to_numpy(), dtype=torch.float32),
            "longitude": torch.tensor(grid["longitude"].to_numpy(), dtype=torch.float32),
            "metadata": metadata,
        },
        output_dir / "spatial_graph.pt",
    )
    node_csv = grid[["grid_row", "grid_col", "latitude", "longitude"]].copy()
    for i in range(features.shape[1]):
        node_csv[f"feature_{i}"] = features[:, i]
    node_csv.insert(0, "cell_id", [f"r{r:02d}c{c:02d}" for r, c in zip(node_csv["grid_row"], node_csv["grid_col"])])
    node_csv.to_csv(output_dir / "node_features.csv", index=False)
    return metadata
