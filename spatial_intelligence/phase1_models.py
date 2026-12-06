"""Comparable masked reconstruction and predictive uncertainty."""
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch_geometric.nn import GATv2Conv, GCNConv

from .phase1_features import ABLATIONS, FEATURES


class ReconstructionModel(nn.Module):
    def __init__(self, kind, hidden=16, heads=2, dropout=.15):
        super().__init__()
        self.kind = kind
        self.dropout = nn.Dropout(dropout)
        width = hidden * heads
        if kind == "gat":
            self.encoder = GATv2Conv(len(FEATURES), hidden, heads=heads, edge_dim=1,
                                     dropout=0, add_self_loops=True, fill_value=0.)
        elif kind == "gcn":
            self.encoder = GCNConv(len(FEATURES), width)
        elif kind == "mlp":
            self.encoder = nn.Linear(len(FEATURES), width)
        else:
            raise ValueError(f"Unknown model {kind}")
        self.decoder = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), self.dropout,
                                     nn.Linear(hidden, 3), nn.Sigmoid())

    def forward(self, values, edges, edge_features, attention=False):
        coefficients = None
        if self.kind == "gat":
            if attention:
                values, coefficients = self.encoder(values, edges, edge_features, return_attention_weights=True)
            else:
                values = self.encoder(values, edges, edge_features)
        elif self.kind == "gcn":
            values = self.encoder(values, edges)
        else:
            values = self.encoder(values)
        embedding = torch.relu(values)
        return embedding, self.decoder(self.dropout(embedding)), coefficients


def observation_mask(valid, rate, rng, distances, pattern="random"):
    hidden = np.zeros_like(valid)
    for t, available in enumerate(valid):
        nodes, channels = np.where(available)
        count = min(len(nodes), max(1, round(len(nodes) * rate))) if rate > 0 else 0
        order = rng.permutation(len(nodes))
        if pattern == "contiguous" and count:
            anchor = rng.choice(nodes)
            order = order[np.argsort(distances[anchor, nodes[order]], kind="stable")]
        elif pattern == "source" and count:
            order = order[np.argsort(rng.permutation(3)[channels[order]], kind="stable")]
        elif pattern != "random" and pattern not in {"contiguous", "source"}:
            raise ValueError(f"Unknown missingness pattern {pattern}")
        chosen = order[:count]
        hidden[t, nodes[chosen], channels[chosen]] = True
    return hidden


def masked_loss(predict, target, mask):
    if not bool(mask.any()):
        raise ValueError("Masked loss requires at least one originally observed target.")
    return (predict[mask] - target[mask]).square().mean()


def batch_graph(edges, edge_features, nodes, batch_size):
    offsets = torch.arange(batch_size, device=edges.device) * nodes
    return (edges[None] + offsets[:, None, None]).permute(1, 0, 2).reshape(2, -1), edge_features.repeat(batch_size, 1)


class MaskedProtocol:
    def __init__(self, study, scales, local_scales, distances, edges, edge_features, params, device):
        self.study = study
        self.scales = scales
        self.local_scales = local_scales
        self.distances = distances
        self.edges = edges.to(device)
        self.edge_features = edge_features.to(device)
        self.device = device
        self.params = params
        self.full = self.make(None)
        self.target = self.full.tensor[..., :3].copy()

    def make(self, hidden, ablation="full"):
        options = {"weights": self.params["uncertainty_weights"], "tau": self.params["recency_tau_months"],
                   "gamma": self.params["persistence_decay"], "threshold": self.params["priority_threshold"],
                   "local_scales": self.local_scales}
        if hidden is not None:
            options["history"] = (self.full.spi, self.study.available.any(axis=-1))
        result = self.study.make(self.scales, hidden, **options)
        result.tensor[..., list(ABLATIONS[ablation])] = 0
        return result

    def masks(self, seed, rate=.20, pattern="random"):
        rng = np.random.default_rng(seed)
        return observation_mask(self.study.available, rate, rng, self.distances, pattern)

    def forward(self, model, x):
        months, nodes, features = x.shape
        edges, edge_features = batch_graph(self.edges, self.edge_features, nodes, months)
        embedding, prediction, _ = model(x.reshape(-1, features), edges, edge_features)
        return embedding.reshape(months, nodes, -1), prediction.reshape(months, nodes, -1)

    def fit(self, seed, train, validation, profile, kind="gat", ablation="full"):
        started = perf_counter()
        torch.manual_seed(seed)
        architecture = self.params["model"]
        model = ReconstructionModel(kind, **architecture).to(self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.006, weight_decay=.0001)
        val_masks = self.masks(seed + 10000)
        target = torch.as_tensor(self.target, device=self.device)
        val_x = torch.as_tensor(self.make(val_masks, ablation).tensor[validation], device=self.device)
        val_hidden = torch.as_tensor(val_masks[validation], device=self.device)
        best_loss, best_state, wait = float("inf"), None, 0
        history = []
        for epoch in range(profile["epochs"]):
            model.train()
            hidden = self.masks(seed * 1009 + epoch + 100)
            x = torch.as_tensor(self.make(hidden, ablation).tensor[train], device=self.device)
            _, y = self.forward(model, x)
            masked = torch.as_tensor(hidden[train], device=self.device)
            loss = masked_loss(y, target[train], masked)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            metric = None
            if len(validation):
                model.eval()
                with torch.no_grad():
                    _, val_y = self.forward(model, val_x)
                    metric = float(masked_loss(val_y, target[validation], val_hidden))
                if metric < best_loss - 1e-7:
                    best_loss, wait = metric, 0
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                else:
                    wait += 1
            row = {"epoch": epoch + 1, "train_mse": float(loss.detach()), "validation_mse": metric}
            history.append(row)
            if wait >= profile["patience"]:
                break
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        return model, history, perf_counter() - started

    @torch.no_grad()
    def predict(self, model, x):
        model.eval()
        return self.forward(model, torch.as_tensor(x, device=self.device))[1].cpu().numpy()

    @torch.no_grad()
    def mc(self, model, x, passes, seed):
        if passes < 2:
            raise ValueError("MC dropout requires at least two draws.")
        torch.manual_seed(seed)
        model.eval()
        model.dropout.train()
        values = torch.as_tensor(x, device=self.device)
        # Concatenate samples as disconnected blocks to bound Python and kernel overhead.
        chunks = []
        for count in [min(4, passes - start) for start in range(0, passes, 4)]:
            prediction = self.forward(model, values.repeat(count, 1, 1))[1]
            chunks.append(prediction.reshape(count, *values.shape[:2], 3).cpu().numpy())
        model.eval()
        return np.concatenate(chunks)


def error_metrics(target, prediction):
    target, prediction = np.asarray(target, float), np.asarray(prediction, float)
    difference = prediction - target
    sse = np.square(difference).sum()
    total = np.square(target - target.mean()).sum()
    return {"mae": float(np.abs(difference).mean()), "rmse": float(np.sqrt(sse / len(target))),
            "r2": float(1 - sse / total) if total > 1e-15 else None, "n": len(target)}


def baseline_prediction(method, protocol, features, month_indices, train):
    known = protocol.study.available[train]
    truth = protocol.target[train]
    mean = np.divide((truth * known).sum(axis=(0, 1)), known.sum(axis=(0, 1)),
                     out=np.zeros(3), where=known.sum(axis=(0, 1)) > 0)
    values = features.tensor[month_indices, :, :3]
    visible = features.visible[month_indices]
    if method == "mean":
        return np.broadcast_to(mean, values.shape)
    if method == "neighbors":
        edges = protocol.edges.cpu().numpy()
        weights = np.zeros_like(protocol.distances)
        weights[edges[1], edges[0]] = 1
    elif method == "idw":
        d = protocol.distances
        weights = np.divide(1, d**2, out=np.zeros_like(d), where=(d > 0) & (d <= 200))
    else:
        raise ValueError(f"Unknown baseline {method}")
    numerator = weights @ (visible * values)
    denominator = weights @ visible.astype(float)
    return np.divide(numerator, denominator, out=np.broadcast_to(mean, values.shape).copy(), where=denominator > 0)


def residual_variance(truth, draws, mask, floor, fallback):
    """Validation residual variance beyond the mean MC variance, by channel."""
    center, dispersion = draws.mean(axis=0), draws.var(axis=0, ddof=1)
    excess = np.square(truth - center) - dispersion
    return np.array([
        max(floor, float(excess[..., f][mask[..., f]].mean())) if mask[..., f].any() else fallback
        for f in range(truth.shape[-1])
    ])

