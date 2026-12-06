from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .config import SpatialConfig
from .gat_model import SpatialGAT
from .uncertainty_model import build_monthly_uncertainty
from .temporal_persistence import compute_temporal_persistence


def load_graph(config: SpatialConfig) -> tuple[torch.Tensor, pd.DataFrame]:
    graph = torch.load(config.workspace / "spatial_intelligence" / "outputs" / "spatial_graph.pt", weights_only=False)
    grid = pd.read_csv(config.data_root / "spi_outputs" / "arabian_spi_grid_2022.csv")
    marine = grid["marine_cell"].astype(str).str.lower().isin({"true", "1", "1.0"})
    return graph["edge_index"], grid.loc[marine].reset_index(drop=True)


def train_gat(seed: int = 42) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    config = SpatialConfig()
    edge_index, grid = load_graph(config)
    result = build_monthly_uncertainty(config)
    persistence, _, _ = compute_temporal_persistence(result["sar_count"] + result["ais"] + result["encounter"])

    spi = grid["spi"].to_numpy(dtype=float)
    snapshots = np.stack([
        np.column_stack([
            result["uncertainty"][m],
            persistence[m],
            spi,
            result["availability_missing"][m],
            result["sar_detection_uncertainty"][m],
            result["matching_uncertainty"][m],
            result["disagreement"][m],
            result["recency"][m],
        ])
        for m in range(12)
    ])
    means = snapshots[:8].reshape(-1, snapshots.shape[-1]).mean(axis=0)
    stds = snapshots[:8].reshape(-1, snapshots.shape[-1]).std(axis=0)
    stds = np.where(stds > 1e-8, stds, 1.0)
    snapshots = (snapshots - means) / stds
    snapshots = torch.tensor(snapshots, dtype=torch.float32)

    model = SpatialGAT(in_channels=8, hidden_channels=16, heads=2, dropout=0.1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    train_indices = range(0, 8)
    val_indices = range(8, 10)
    test_indices = range(10, 12)
    best_state = None
    best_val = float("inf")
    history = []
    for epoch in range(80):
        model.train()
        train_loss = 0.0
        for m in train_indices:
            x = snapshots[m].clone()
            mask = torch.tensor(rng.random(len(x)) < 0.20)
            target = x[mask]
            x[mask] = 0.0
            _, reconstruction = model(x, edge_index)
            loss = nn.functional.mse_loss(reconstruction[mask], target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item())
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for m in val_indices:
                _, reconstruction = model(snapshots[m], edge_index)
                val_loss += float(nn.functional.mse_loss(reconstruction, snapshots[m]).item())
        val_loss /= len(val_indices)
        history.append({"epoch": epoch + 1, "train_loss": train_loss / len(train_indices), "val_loss": val_loss})
        if val_loss < best_val:
            best_val = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    embeddings = []
    test_loss = 0.0
    with torch.no_grad():
        for m in range(12):
            embedding, reconstruction = model(snapshots[m], edge_index)
            embeddings.append(embedding.cpu())
            if m in test_indices:
                test_loss += float(nn.functional.mse_loss(reconstruction, snapshots[m]).item())
    test_loss /= len(test_indices)
    embeddings = torch.stack(embeddings)

    output = config.workspace / "spatial_intelligence" / "outputs"
    output.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output / "gat_model.pt")
    torch.save(embeddings, output / "graph_embeddings.pt")
    pd.DataFrame(history).to_csv(output / "gat_training_history.csv", index=False)

    embedding_df = pd.DataFrame(
        embeddings.reshape(12 * len(grid), embeddings.shape[-1]).numpy(),
        columns=[f"embedding_{i}" for i in range(embeddings.shape[-1])],
    )
    embedding_df.insert(0, "month", np.repeat(np.arange(1, 13), len(grid)))
    embedding_df.insert(1, "grid_row", np.tile(grid["grid_row"].to_numpy(), 12))
    embedding_df.insert(2, "grid_col", np.tile(grid["grid_col"].to_numpy(), 12))
    embedding_df.to_csv(output / "gat_embeddings.csv", index=False)

    return {
        "best_validation_mse": best_val,
        "heldout_test_mse": test_loss,
        "train_months": [1, 2, 3, 4, 5, 6, 7, 8],
        "validation_months": [9, 10],
        "test_months": [11, 12],
        "epochs": len(history),
    }


if __name__ == "__main__":
    print(train_gat())
