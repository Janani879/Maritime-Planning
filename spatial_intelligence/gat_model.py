import torch
from torch import nn
from torch_geometric.nn import GATv2Conv


class SpatialGAT(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int = 16, heads: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = GATv2Conv(in_channels, hidden_channels, heads=heads, dropout=dropout, add_self_loops=True)
        self.reconstruction = nn.Sequential(
            nn.Linear(hidden_channels * heads, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, in_channels),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = torch.relu(self.encoder(x, edge_index))
        reconstruction = self.reconstruction(embedding)
        return embedding, reconstruction
