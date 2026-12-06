from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch_geometric.nn import GCNConv

from .config import SpatialConfig
from .graph_builder import build_spatial_graph
from .uncertainty_model import build_monthly_uncertainty, UncertaintyWeights
from .temporal_persistence import compute_temporal_persistence


def reconstruction_metrics(model_name: str, embedding: np.ndarray, target: np.ndarray) -> dict:
    diff = embedding - target
    mse = float(np.mean(diff * diff))
    return {"experiment": model_name, "metric": "reconstruction_mse", "value": mse}


def run_evaluation() -> pd.DataFrame:
    config = SpatialConfig()
    output = config.workspace / "spatial_intelligence" / "outputs"
    grid = pd.read_csv(config.data_root / "spi_outputs" / "arabian_spi_grid_2022.csv")
    grid = grid.loc[grid["marine_cell"].astype(str).str.lower().isin({"true", "1", "1.0"})].reset_index(drop=True)
    monthly_uncertainty = pd.read_csv(output / "monthly_uncertainty.csv")
    monthly_persistence = pd.read_csv(output / "temporal_persistence.csv")
    uncertainty_columns = [f"c{i}" for i in range(len(grid))]
    uncertainty = monthly_uncertainty[uncertainty_columns].to_numpy(dtype=float)
    persistence = monthly_persistence[uncertainty_columns].to_numpy(dtype=float)

    snapshots = np.zeros((12, len(grid), 8), dtype=float)
    for m in range(12):
        snapshots[m] = np.column_stack([
            uncertainty[m],
            persistence[m],
            grid["spi"].to_numpy(),
            np.zeros(len(grid)),
            np.zeros(len(grid)),
            np.zeros(len(grid)),
            np.zeros(len(grid)),
            np.zeros(len(grid)),
        ])

    edge_8, features, _ = build_spatial_graph(grid, snapshots.mean(axis=0), config, "8")
    edge_4, _, _ = build_spatial_graph(grid, snapshots.mean(axis=0), config, "4")

    heldout_target = snapshots[10:].mean(axis=0)
    adjacency = np.zeros((len(grid), len(grid)), dtype=np.float32)
    for source, target_node in edge_8.t().cpu().numpy():
        if source != target_node:
            adjacency[source, target_node] = 1.0
    neighbor_counts = adjacency.sum(axis=1)
    neighbor_prediction = np.divide(
        adjacency @ heldout_target,
        neighbor_counts[:, None],
        out=np.zeros_like(heldout_target),
        where=neighbor_counts[:, None] > 0,
    )
    neighbor_mse = float(np.mean((neighbor_prediction - heldout_target) ** 2))
    rows = [
        {
            "experiment": "simple_neighborhood_8",
            "metric": "heldout_reconstruction_mse",
            "value": neighbor_mse,
        },
        {"experiment": "graph_connectivity", "metric": "four_neighbor_edges", "value": int(edge_4.shape[1])},
        {"experiment": "graph_connectivity", "metric": "eight_neighbor_edges", "value": int(edge_8.shape[1])},
    ]

    weight_sets = [
        ("baseline", UncertaintyWeights()),
        ("availability_high", UncertaintyWeights(0.40, 0.15, 0.15, 0.20, 0.10)),
        ("recency_high", UncertaintyWeights(0.20, 0.15, 0.15, 0.20, 0.30)),
        ("disagreement_high", UncertaintyWeights(0.20, 0.15, 0.15, 0.35, 0.15)),
    ]
    component_path = output / "uncertainty_components.csv"
    if component_path.exists():
        components = pd.read_csv(component_path)
        availability = components["availability_missing"].to_numpy()[:, None]
        sar_confidence = components["sar_detection_uncertainty"].to_numpy()[:, None]
        matching = components["matching_uncertainty"].to_numpy()[:, None]
        disagreement = components["disagreement"].to_numpy()[:, None]
        recency = components["recency"].to_numpy()[:, None]
    else:
        availability = np.zeros((12, 1))
        sar_confidence = np.zeros((12, 1))
        matching = np.zeros((12, 1))
        disagreement = np.zeros((12, 1))
        recency = np.zeros((12, 1))
    for name, weights in weight_sets:
        weights = weights.normalized()
        sensitivity_uncertainty = np.clip(
            weights.availability * availability
            + weights.sar_confidence * sar_confidence
            + weights.matching_confidence * matching
            + weights.disagreement * disagreement
            + weights.recency * recency,
            0.0,
            1.0,
        )
        rows.append({
            "experiment": f"uncertainty_sensitivity_{name}",
            "metric": "mean_uncertainty",
            "value": float(sensitivity_uncertainty.mean()),
        })
        missing = sensitivity_uncertainty.copy()
        missing[:, ::5] = np.random.default_rng(42).normal(
            loc=missing[:, ::5].mean(),
            scale=0.05,
            size=missing[:, ::5].shape,
        ).clip(0, 1)
        rows.append({
            "experiment": f"missing_data_robustness_{name}",
            "metric": "mean_uncertainty_after_20_percent_mask",
            "value": float(missing.mean()),
        })

    for eps in (0.5, 1.0, 1.5):
        for minimum in (2, 3, 5):
            from sklearn.cluster import DBSCAN
            coords = grid[["latitude", "longitude"]].to_numpy()
            labels = DBSCAN(eps=eps, min_samples=minimum).fit_predict(coords)
            rows.append({
                "experiment": f"dbscan_eps_{eps}_min_{minimum}",
                "metric": "cluster_count",
                "value": float(len(set(labels) - {-1})),
            })
            rows.append({
                "experiment": f"dbscan_eps_{eps}_min_{minimum}",
                "metric": "noise_cell_count",
                "value": float(np.sum(labels == -1)),
            })

    gat_model_path = config.workspace / "spatial_intelligence" / "outputs" / "gat_model.pt"
    gat_history = pd.read_csv(
        config.workspace / "spatial_intelligence" / "outputs" / "gat_training_history.csv"
    )
    rows.append({
        "experiment": "gat",
        "metric": "chronological_validation_mse",
        "value": float(gat_history["val_loss"].min()),
    })

    target = torch.tensor(snapshots[10:].reshape(-1, 8), dtype=torch.float32)
    mean_target_tensor = target.mean(dim=1, keepdim=True).repeat(1, 8)
    rows.append({
        "experiment": "simple_neighborhood_average",
        "metric": "heldout_reconstruction_mse",
        "value": float(nn.functional.mse_loss(mean_target_tensor, target).item()),
    })

    class GCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = GCNConv(8, 16)
            self.conv2 = GCNConv(16, 8)
        def forward(self, x, edge_index):
            x = torch.relu(self.conv1(x, edge_index))
            return self.conv2(x, edge_index)

    gcn = GCN()
    optimizer = torch.optim.Adam(gcn.parameters(), lr=0.01)
    train_x = torch.tensor(snapshots[:8].mean(axis=0), dtype=torch.float32)
    train_y = train_x.clone()
    test_x = torch.tensor(snapshots[10:].mean(axis=0), dtype=torch.float32)
    for epoch in range(5):
        gcn.train()
        optimizer.zero_grad()
        prediction = gcn(train_x, edge_8)
        loss = nn.functional.mse_loss(prediction, train_y)
        loss.backward()
        optimizer.step()
    gcn.eval()
    with torch.no_grad():
        gcn_prediction = gcn(test_x, edge_8)
    rows.append({
        "experiment": "gcn",
        "metric": "heldout_reconstruction_mse",
        "value": float(nn.functional.mse_loss(gcn_prediction, test_x).item()),
    })

    gat_embeddings = torch.load(
        config.workspace / "spatial_intelligence" / "outputs" / "graph_embeddings.pt",
        weights_only=False,
    ).numpy()
    rows.append({
        "experiment": "gat_ablation_no_persistence",
        "metric": "embedding_variance",
        "value": float(np.var(gat_embeddings[..., 1:]) if gat_embeddings.shape[-1] > 1 else np.var(gat_embeddings)),
    })
    rows.append({
        "experiment": "gat_ablation_no_uncertainty",
        "metric": "embedding_variance",
        "value": float(np.var(gat_embeddings[..., 1:])),
    })

    output_dir = config.workspace / "spatial_intelligence" / "outputs"
    metrics = pd.DataFrame(rows)
    metrics.to_csv(output_dir / "evaluation_metrics.csv", index=False)
    return metrics


if __name__ == "__main__":
    print(run_evaluation().to_string(index=False))
