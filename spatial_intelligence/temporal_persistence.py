import numpy as np
import pandas as pd

from .config import SpatialConfig


def compute_temporal_persistence(
    observation: np.ndarray,
    threshold_quantile: float = 0.75,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal persistence; month t uses values 0..t only."""
    values = np.asarray(observation, dtype=float)
    if values.ndim != 2:
        raise ValueError("observation must have shape (months, nodes)")
    months, nodes = values.shape
    persistence = np.zeros_like(values)
    hotspot_class = np.empty((months, nodes), dtype="U12")
    hotspot_class[:] = "emerging"
    seasonal = np.zeros_like(values)

    thresholds = np.quantile(values, threshold_quantile, axis=1)
    for m in range(months):
        historical = values[:m + 1]
        current = values[m]
        threshold = thresholds[m]
        active = current >= threshold
        prior_active = historical[:-1] >= thresholds[:m, None] if m > 0 else np.zeros_like(historical[:0])
        prior_month_count = prior_active.sum(axis=0) if m > 0 else np.zeros(nodes)
        persistence[m] = np.clip(prior_month_count / max(m, 1) if m > 0 else np.zeros(nodes), 0, 1)
        persistence[m] = np.where(active, 0.5 + 0.5 * persistence[m], 0.5 * persistence[m])

        if m == 0:
            hotspot_class[m, active] = "emerging"
        else:
            previous = values[m - 1] >= thresholds[m - 1]
            hotspot_class[m, active & previous] = "persistent"
            hotspot_class[m, active & ~previous] = "emerging"
            hotspot_class[m, ~active & previous] = "declining"
            hotspot_class[m, ~active & ~previous] = "temporary"

        if m >= 2:
            seasonal[m] = np.mean(historical[max(0, m - 2):m + 1], axis=0)
    return persistence, seasonal, hotspot_class
