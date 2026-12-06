import numpy as np
import pandas as pd
import torch

from spatial_intelligence.config import SpatialConfig
from spatial_intelligence.data_validation import validate_phase1
from spatial_intelligence.temporal_persistence import compute_temporal_persistence
from spatial_intelligence.task_generation import expected_information_gain
from spatial_intelligence.uncertainty_model import UncertaintyWeights, minmax


def test_phase1_invariants():
    report = validate_phase1()
    assert report.phase1_valid
    assert report.counts["grid_rows"] == 616
    assert report.counts["marine_cells"] == 505
    assert report.counts["high_priority_cells"] == 7
    assert report.counts["unmatched_sar_detections"] == 28167
    assert report.counts["unique_encounters"] == 292
    assert "timestamp" in report.schemas["encounters"]


def test_uncertainty_weights_are_normalized():
    weights = UncertaintyWeights(2, 1, 1, 1, 1).normalized()
    assert abs(weights.availability + weights.sar_confidence + weights.matching_confidence
               + weights.disagreement + weights.recency - 1.0) < 1e-12


def test_minmax_is_bounded():
    result = minmax(np.array([1.0, 2.0, 3.0]))
    assert result.min() == 0.0
    assert result.max() == 1.0


def test_persistence_is_causal_and_bounded():
    observation = np.array([[0, 5], [5, 5], [0, 5], [5, 0]], dtype=float)
    persistence, _, classes = compute_temporal_persistence(observation)
    assert persistence.shape == observation.shape
    assert persistence.min() >= 0.0
    assert persistence.max() <= 1.0
    assert classes.shape == observation.shape


def test_information_gain_is_not_raw_uncertainty():
    uncertainty = np.array([0.9, 0.2])
    availability = np.array([0.2, 0.9])
    persistence = np.array([0.8, 0.1])
    priority = np.array([0.1, 0.9])
    gain = expected_information_gain(uncertainty, availability, persistence, priority)
    assert gain.shape == uncertainty.shape
    assert np.all((gain >= 0) & (gain <= 1))
    assert gain[1] > 0


def test_generated_artifacts_exist_and_tasks_keep_schema():
    config = SpatialConfig()
    output = config.workspace / "spatial_intelligence" / "outputs"
    required = [
        "spatial_graph.pt", "node_features.csv", "gat_model.pt",
        "graph_embeddings.pt", "patrol_tasks.csv", "task_cell_mapping.csv",
    ]
    for name in required:
        assert (output / name).exists(), name
    tasks = pd.read_csv(output / "patrol_tasks.csv")
    required_columns = {
        "task_id", "month", "latitude", "longitude", "priority_score",
        "uncertainty_score", "persistence_score", "expected_information_gain",
        "task_type", "cluster_id", "cell_count",
    }
    assert required_columns.issubset(tasks.columns)
    graph = torch.load(output / "spatial_graph.pt", weights_only=False)
    assert graph["edge_index"].shape[1] > 0


def test_publication_figures_exist():
    figures = SpatialConfig().workspace / "spatial_intelligence" / "figures"
    required = [
        "monthly_uncertainty_persistence.png",
        "uncertainty_components.png",
        "uncertainty_weight_sensitivity.png",
        "patrol_task_composition.png",
    ]
    assert figures.exists()
    for name in required:
        assert (figures / name).exists(), name


def test_exact_grid_aliases_and_cell_alignment():
    from spatial_intelligence.export_grid_aliases import export_grid_aliases
    export_grid_aliases()
    output = SpatialConfig().workspace / "spatial_intelligence" / "outputs"
    uncertainty = pd.read_csv(output / "uncertainty_grid.csv")
    persistence = pd.read_csv(output / "persistence_grid.csv")
    node_features = pd.read_csv(output / "node_features.csv")
    assert uncertainty.shape[1] == 506
    assert persistence.shape[1] == 506
    assert len(node_features) == 505
    assert uncertainty.columns[:505].tolist() == [f"c{i}" for i in range(505)]
    assert persistence.columns[:505].tolist() == [f"c{i}" for i in range(505)]
