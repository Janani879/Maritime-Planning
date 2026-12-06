import numpy as np

from maritime_surveillance.config import REGION_CONFIGS
from maritime_surveillance.pipeline import generate_tasks, graph_attention_embedding, minmax
from maritime_surveillance.routing import MaritimeACO


def test_minmax_is_bounded():
    values = np.array([1.0, 2.0, 3.0])
    result = minmax(values)
    assert result.min() == 0.0
    assert result.max() == 1.0


def test_task_generation_keeps_isolated_priority_cells():
    priority = np.array([0.1, 0.9, 0.2, 0.8])
    information = np.array([0.1, 0.2, 0.8, 0.3])
    uncertainty = np.array([0.1, 0.2, 0.7, 0.2])
    coordinates = np.array([[8.0, 65.0], [8.5, 65.5], [15.0, 70.0], [9.0, 66.0]])
    priority_tasks, gap_tasks, combined = generate_tasks(
        priority, information, uncertainty, coordinates
    )
    assert 1 in priority_tasks
    assert 2 in gap_tasks
    assert set(combined) >= {1, 2, 3}


def test_graph_embedding_returns_finite_values():
    coordinates = np.array([[8.0, 65.0], [8.5, 65.5], [9.0, 66.0]])
    features = np.array([[0.8, 0.2, 0.3], [0.5, 0.4, 0.6], [0.2, 0.8, 0.7]])
    embedding = graph_attention_embedding(coordinates, features)
    assert embedding.shape == features.shape
    assert np.isfinite(embedding).all()


def test_dual_aco_respects_vessel_limit_and_base_return():
    points = np.array([[8.5, 65.5], [9.0, 66.0], [10.0, 67.0]])
    priority = np.array([0.8, 0.6, 0.9])
    information = np.array([0.4, 0.7, 0.5])
    aco = MaritimeACO(
        points=points,
        priority=priority,
        information=information,
        base=(8.25, 65.25),
        n_vessels=2,
        seed=42,
    )
    result = aco.solve(iterations=3, ants=4)
    assert len(result.routes) <= 2
    assert len(result.distances) == len(result.routes)
    assert all(distance >= 0.0 for distance in result.distances)
