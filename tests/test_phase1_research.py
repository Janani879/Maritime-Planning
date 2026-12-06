import numpy as np
import pandas as pd
import pytest
import torch

from spatial_intelligence.config import SpatialConfig
from spatial_intelligence.graph_builder import geographic_graph
from spatial_intelligence.phase1_data import grid_index, normalize, past_scales, reconstruct_spi
from spatial_intelligence.phase1_features import StudyFeatures, temporal_features
from spatial_intelligence.phase1_models import masked_loss, observation_mask
from spatial_intelligence.phase1_tasks import (
    TaskSettings, generate_month_tasks, gaussian_information, information_candidates, load_monthly_tasks,
)


def study_fixture():
    config = SpatialConfig(lat_max=9, lon_max=66)
    grid = pd.DataFrame({
        "grid_row": [0, 0, 1, 1], "grid_col": [0, 1, 0, 1],
        "latitude": [8.25, 8.25, 8.75, 8.75], "longitude": [65.25, 65.75] * 2,
        "marine_cell": [True] * 4, "cell_id": ["r00c00", "r00c01", "r01c00", "r01c01"],
    })
    values = np.zeros((12, 4, 3))
    records = np.zeros_like(values)
    values[:, 0, :] = [1, 2, 1]
    records[:, :2] = 1
    quality = np.full((12, 4), np.nan)
    quality[:, 0] = .9
    return grid, values, records, quality, config


def test_half_open_grid_and_marine_alignment():
    config = SpatialConfig()
    np.testing.assert_array_equal(
        grid_index([8, 8.5, 21.9999, 22, 8, np.nan], [65, 65.5, 75.999, 70, 76, 70], config),
        [0, 23, 615, -1, -1, -1],
    )
    grid, values, _, _, config = study_fixture()
    grid.loc[0, "marine_cell"] = False
    baseline = reconstruct_spi(values, grid.marine_cell.to_numpy(), config, legacy=True)
    corrected = reconstruct_spi(values, grid.marine_cell.to_numpy(), config)
    assert baseline.shape == (12, 3, 3)
    assert baseline[..., 1].max() > 0
    assert corrected[..., 1].max() == 0


def test_spi_missing_zero_and_masked_dependencies():
    grid, raw, records, quality, config = study_fixture()
    study = StudyFeatures(grid, {"raw": raw, "records": records, "quality": quality}, config)
    scales = np.ones(3)
    original = study.make(scales)
    assert original.visible[0, 1, 0] and original.tensor[0, 1, 0] == 0
    assert not original.visible[0, 2, 0]
    assert np.isnan(original.components[0, 1, 1])
    assert np.isnan(original.components[0, 2, 2])
    assert np.all((0 <= original.uncertainty) & (original.uncertainty <= 1))
    assert np.all((0 <= original.spi) & (original.spi <= 1))
    hidden = np.zeros_like(study.available)
    hidden[0, 0] = True
    alternate_raw = raw.copy()
    alternate_raw[0, 0] *= 100
    alternate_quality = quality.copy()
    alternate_quality[0, 0] = .1
    alternate = StudyFeatures(grid, {"raw": alternate_raw, "records": records,
                                     "quality": alternate_quality}, config)
    np.testing.assert_allclose(study.make(scales, hidden).tensor[0], alternate.make(scales, hidden).tensor[0])
    assert original.spi[0, 2] > study.make(scales, hidden).spi[0, 2]


def test_past_only_scales_and_persistence_with_unavailable_observations():
    x = np.array([[0., .8], [.9, .5], [.2, .4], [.1, .9]])
    valid = np.array([[True, True], [True, False], [True, True], [True, True]])
    active, persistence, trend, support, classes = temporal_features(x, valid, 0., .2)
    assert not active[0, 0]
    assert not support[0].any()
    assert classes[0, 1] == "insufficient_evidence"
    assert persistence[1, 0] == 0
    assert persistence[2, 1] == 1
    assert np.isnan(trend[1, 1])
    changed = x.copy()
    changed[3] *= 100
    np.testing.assert_array_equal(past_scales(x[..., None])[:4], past_scales(changed[..., None])[:4])
    np.testing.assert_array_equal(temporal_features(changed, valid, 0., .2)[1][:3], persistence[:3])
    assert normalize(np.array([2.]), np.array([1.])).item() == 1


@pytest.mark.parametrize("mode,edge_count", [("4", 8), ("8", 12)])
def test_geographic_graph_and_mask_consistency(mode, edge_count):
    grid, _, _, _, config = study_fixture()
    edges, attrs, distances, labels, meta = geographic_graph(grid.set_index(pd.Index([4, 5, 6, 7])), config, mode)
    assert len(set(map(tuple, edges.T.tolist()))) == edge_count
    assert not torch.any(edges[0] == edges[1])
    assert int(edges.min()) == 0 and int(edges.max()) == len(grid) - 1
    assert float(attrs.min()) > 0 and float(attrs.max()) == 1
    assert meta["component_sizes"] == [4] and set(labels) == {0}
    assert np.allclose(distances, distances.T)
    valid = np.ones((2, 4, 3), dtype=bool)
    valid[0, 0] = False
    for pattern in ("random", "contiguous", "source"):
        hidden = observation_mask(valid, .5, np.random.default_rng(20), distances, pattern)
        assert not (hidden & ~valid).any()
        assert hidden.sum() == 10


def test_masked_loss_and_gaussian_monotonicity():
    prediction = torch.tensor([0., 0., 20.], requires_grad=True)
    target = torch.tensor([1., 4., 0.])
    mask = torch.tensor([True, True, False])
    loss = masked_loss(prediction, target, mask)
    loss.backward()
    assert loss.item() == 8.5 and prediction.grad[-1].item() == 0
    prior = np.array([.01, .1, 1.])
    posterior, gain = gaussian_information(prior, .05)
    _, noisy = gaussian_information(prior, .10)
    assert np.all(posterior <= prior) and np.all(gain >= 0) and np.all(noisy < gain)
    assert np.allclose(gain, .5 * np.log(prior/posterior))


def test_task_isolates_medoids_and_unique_export_rewards(tmp_path):
    grid, _, _, _, config = study_fixture()
    _, _, distances, _, _ = geographic_graph(grid, config, "8")
    settings = TaskSettings(eps_km=1, min_samples=3, priority_threshold=.2,
                            gain_threshold=.01, observation_radius_km=100)
    tasks, mapping = generate_month_tasks(
        grid, distances, 12, np.array([.4, .3, 0, 0]), np.ones(4), np.zeros(4),
        np.array([.01, .01, .01, .01]), np.full(4, .001), .03, settings
    )
    assert len(tasks) == 4 and tasks.isolated.all() and tasks.cell_count.eq(1).all()
    assert tasks.task_id.is_unique
    assert tasks.representative_cell_id.isin(grid.cell_id).all()
    assert mapping.loc[mapping.reward_eligible, "cell_id"].is_unique
    assert mapping.loc[~mapping.reward_eligible, "information_contribution_nats"].sum() == 0
    tasks.to_csv(tmp_path / "patrol_tasks.csv", index=False)
    mapping.to_csv(tmp_path / "task_cell_mapping.csv", index=False)
    exported, _ = load_monthly_tasks(tmp_path, 12)
    assert exported.task_id.tolist() == tasks.task_id.tolist()


def test_information_candidate_budget_preserves_threshold_and_deterministic_ties():
    gain = np.array([.01, .20, .20, .25, np.nan])
    assert information_candidates(gain, .10, 2).tolist() == [False, True, False, True, False]
    assert information_candidates(gain, .10, None).tolist() == [False, True, True, True, False]

