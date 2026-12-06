"""Gaussian information model, task aggregation, and the Phase 2 handoff."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import DBSCAN


def gaussian_information(variance, noise, floor=1e-8):
    """Return posterior variance and expected entropy reduction in nats."""
    variance, noise = np.asarray(variance, float), np.asarray(noise, float)
    if not np.isfinite(floor) or floor <= 0:
        raise ValueError("Variance floor must be positive and finite.")
    if np.any(np.isinf(variance) | (variance < 0)) or np.any(~np.isfinite(noise) | (noise <= 0)):
        raise ValueError("Prior variance must be nonnegative and observation noise positive.")
    v, r = np.maximum(variance, floor), np.maximum(noise, floor)
    return v / (1 + v/r), .5 * np.log1p(v/r)


def gaussian_update(mean, variance, observation, noise, floor):
    v, r = np.maximum(variance, floor), np.maximum(noise, floor)
    return mean + v / (v + r) * (observation - mean)


@dataclass(frozen=True)
class TaskSettings:
    priority_threshold: float = .30
    gain_threshold: float = .10
    information_candidate_limit: int | None = 30
    eps_km: float = 80.
    min_samples: int = 3
    observation_radius_km: float = 75.
    service_hours: float = 2.
    deadline_hours: float = 168.


TASK_FIELDS = [
    "task_id", "month", "latitude", "longitude", "priority_score", "uncertainty_score",
    "persistence_score", "expected_information_gain", "task_type", "cluster_id", "cell_count",
    "priority_mass", "service_priority_mass", "cluster_information_gain_nats", "information_gain_nats",
    "geometric_footprint_gain_nats", "representative_cell_id", "observation_radius_km",
    "estimated_service_time_hours", "deadline_hours", "predictive_variance", "prior_variance",
    "assumed_observation_noise", "isolated",
]
MAPPING_FIELDS = [
    "task_id", "month", "cell_id", "grid_row", "grid_col", "distance_km", "cluster_member",
    "priority_candidate", "information_candidate", "inside_footprint", "reward_eligible",
    "is_dbscan_noise", "priority_score",
    "cell_information_gain_nats", "priority_contribution", "information_contribution_nats",
]


def candidate_groups(mask, distances, settings):
    index = np.flatnonzero(mask)
    if not len(index):
        return []
    labels = DBSCAN(eps=settings.eps_km, min_samples=settings.min_samples, metric="precomputed").fit_predict(
        distances[np.ix_(index, index)]
    )
    groups = [index[labels == label] for label in np.unique(labels[labels >= 0])]
    groups.extend(np.array([i]) for i in index[labels == -1])
    return groups


def information_candidates(gain, threshold, limit):
    """Screen by gain first, then use a deterministic candidate budget."""
    eligible = np.isfinite(gain) & (gain >= threshold)
    if limit is None or eligible.sum() <= limit:
        return eligible
    if limit < 0:
        raise ValueError("Information candidate limit must be nonnegative.")
    nodes = np.flatnonzero(eligible)
    ranked = nodes[np.argsort(-gain[nodes], kind="stable")]
    selected = np.zeros_like(eligible)
    selected[ranked[:limit]] = True
    return selected


def generate_month_tasks(grid, distances, month, priority, uncertainty, persistence, variance,
                         model_variance, noise, settings=TaskSettings(), floor=1e-8):
    if settings.observation_radius_km < 0 or settings.service_hours < 0 or settings.deadline_hours <= 0:
        raise ValueError("Service radius and duration must be nonnegative, with a positive deadline.")
    _, gain = gaussian_information(variance, noise, floor)
    priority_mask = (priority >= settings.priority_threshold) & (priority > 0)
    information_mask = information_candidates(gain, settings.gain_threshold, settings.information_candidate_limit)
    groups = candidate_groups(priority_mask, distances, settings) + candidate_groups(information_mask, distances, settings)
    if not groups:
        return pd.DataFrame(columns=TASK_FIELDS), pd.DataFrame(columns=MAPPING_FIELDS)
    isolated_candidate = np.ones(len(grid), dtype=bool)
    links = []
    for members in groups:
        links.extend((int(members[0]), int(n)) for n in members)
        if len(members) > 1:
            isolated_candidate[members] = False
    source, destination = np.asarray(links).T
    adjacency = csr_matrix((np.ones(len(source)), (source, destination)), shape=(len(grid), len(grid)))
    _, labels = connected_components(adjacency, directed=False)
    candidates = np.flatnonzero(priority_mask | information_mask)
    regions = [candidates[labels[candidates] == label] for label in np.unique(labels[candidates])]
    regions.sort(key=lambda members: members[0])

    finite_gain = np.nan_to_num(gain, nan=0)
    relative_gain = finite_gain / max(float(finite_gain.max()), 1e-12)
    representative = []
    for members in regions:
        weight = priority[members] * priority_mask[members] + relative_gain[members] * information_mask[members]
        medoid = np.argmin(distances[np.ix_(members, members)] @ weight)
        representative.append(members[medoid])

    all_distances = distances[representative]
    foot = all_distances <= settings.observation_radius_km + 1e-9
    owner = np.argmin(np.where(foot, all_distances, np.inf), axis=0)
    task_rows, mapping_rows = [], []
    for cluster, (representative_index, members) in enumerate(zip(representative, regions)):
        cluster_member = np.isin(np.arange(len(grid)), members)
        credited = foot[cluster] & (owner == cluster)
        rep = grid.iloc[representative_index]
        p, i = priority_mask[members].any(), information_mask[members].any()
        task_type = "mixed" if p and i else "priority" if p else "information"
        task_id = f"{month:02d}-{rep.cell_id}"
        cluster_mass = float(priority[members].sum())
        task_rows.append({
            "task_id": task_id, "month": month, "latitude": rep.latitude, "longitude": rep.longitude,
            "priority_score": float(priority[members].mean()), "uncertainty_score": float(uncertainty[members].mean()),
            "persistence_score": float(persistence[members].mean()),
            "expected_information_gain": float(finite_gain[credited].sum()), "task_type": task_type,
            "cluster_id": cluster, "cell_count": len(members), "priority_mass": cluster_mass,
            "service_priority_mass": float(priority[credited].sum()),
            "cluster_information_gain_nats": float(finite_gain[members].sum()),
            "information_gain_nats": float(finite_gain[credited].sum()),
            "geometric_footprint_gain_nats": float(finite_gain[foot[cluster]].sum()),
            "representative_cell_id": rep.cell_id, "observation_radius_km": settings.observation_radius_km,
            "estimated_service_time_hours": settings.service_hours, "deadline_hours": settings.deadline_hours,
            "predictive_variance": float(model_variance[representative_index]),
            "prior_variance": float(variance[representative_index]), "assumed_observation_noise": noise,
            "isolated": bool(len(members) == 1 and isolated_candidate[representative_index]),
        })
        for n in np.flatnonzero(cluster_member | foot[cluster]):
            cell = grid.iloc[n]
            mapping_rows.append({
                "task_id": task_id, "month": month, "cell_id": cell.cell_id,
                "grid_row": cell.grid_row, "grid_col": cell.grid_col,
                "distance_km": float(all_distances[cluster, n]), "cluster_member": bool(cluster_member[n]),
                "priority_candidate": bool(cluster_member[n] and priority_mask[n]),
                "information_candidate": bool(cluster_member[n] and information_mask[n]),
                "inside_footprint": bool(foot[cluster, n]), "reward_eligible": bool(credited[n]),
                "is_dbscan_noise": bool(cluster_member[n] and isolated_candidate[n]),
                "priority_score": float(priority[n]), "cell_information_gain_nats": float(gain[n]),
                "priority_contribution": float(priority[n]) if credited[n] else 0.,
                "information_contribution_nats": float(finite_gain[n]) if credited[n] else 0.,
            })

    return pd.DataFrame(task_rows, columns=TASK_FIELDS), pd.DataFrame(mapping_rows, columns=MAPPING_FIELDS)


def load_monthly_tasks(directory: Path | str, month: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the Phase 1 task and service tables for one month."""
    if month not in range(1, 13):
        raise ValueError("Month must be between 1 and 12.")
    directory = Path(directory)
    tasks = pd.read_csv(directory / "patrol_tasks.csv").query("month == @month").reset_index(drop=True)
    mapping = pd.read_csv(directory / "task_cell_mapping.csv").query("month == @month").reset_index(drop=True)
    if tasks.task_id.duplicated().any() or not mapping.task_id.isin(tasks.task_id).all():
        raise ValueError("Invalid task identifiers or mapping references.")
    if mapping.loc[mapping.reward_eligible, "cell_id"].duplicated().any():
        raise ValueError("A reward-eligible cell appears in multiple tasks.")
    return tasks, mapping

