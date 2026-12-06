"""Causal observation, priority and feature construction."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

from .config import SpatialConfig
from .phase1_data import BANDWIDTH_KM, SPI_WEIGHTS, normalize

UNCERTAINTY_NAMES = ("availability", "quality", "disagreement", "recency")
FEATURES = (
    "fishing", "sar", "encounters", "fishing_available", "sar_available", "encounters_available",
    "spi", "availability", "quality", "quality_available", "disagreement",
    "disagreement_available", "recency", "fishing_recency", "sar_recency", "encounter_recency",
    "uncertainty", "persistence", "trend", "history_available",
)
ABLATIONS = {
    "full": (),
    "without_uncertainty": tuple(range(7, 17)),
    "without_persistence": (17, 18, 19),
    "without_attention": (),
    # Drop direct masks and source-specific features that encode current availability.
    "without_source_masks": (3, 4, 5, 8, 9, 13, 14, 15),
}


@dataclass
class Features:
    tensor: np.ndarray
    components: np.ndarray
    uncertainty: np.ndarray
    staleness: np.ndarray
    prior_seen: np.ndarray
    visible: np.ndarray
    quality: np.ndarray
    spi: np.ndarray
    persistence: np.ndarray
    trend: np.ndarray
    history_available: np.ndarray
    active: np.ndarray
    classes: np.ndarray


class StudyFeatures:
    def __init__(self, grid, arrays, config=SpatialConfig()):
        self.marine = grid.marine_cell.to_numpy(bool)
        self.grid = grid.loc[self.marine].reset_index(drop=True)
        self.raw = arrays["raw"][:, self.marine]
        self.available = arrays["records"][:, self.marine] > 0
        self.quality = arrays["quality"][:, self.marine]
        self.shape = (config.n_rows, config.n_cols)
        row_km = 111.2 * config.cell_size
        col_km = row_km * np.cos(np.deg2rad((config.lat_min + config.lat_max) / 2))
        self.sigma = (0, BANDWIDTH_KM / row_km, BANDWIDTH_KM / col_km)
        support = self.marine.reshape((1,) + self.shape)
        self.kernel_support = gaussian_filter(support.astype(float), self.sigma, mode="constant")
        self.activity = self.smoothed(self.raw)

    def smoothed(self, raw):
        land_grid = np.zeros((len(raw), self.marine.size))
        land_grid[:, self.marine] = raw[..., 1]
        smooth = gaussian_filter(land_grid.reshape((-1,) + self.shape), self.sigma, mode="constant")
        smooth = smooth / np.maximum(self.kernel_support, 1e-12)
        activity = raw.copy()
        activity[..., 1] = smooth.reshape(len(raw), -1)[:, self.marine]
        return activity

    def make(self, scales, hidden=None, *, weights=(.40, .15, .15, .30), tau=2.0,
             threshold=.30, gamma=.35, history=None, local_scales=None):
        """Hide cell-source entries before calculating any current derived features."""
        visible = self.available.copy()
        if hidden is not None:
            visible &= ~hidden
        raw = np.where(visible, self.raw, 0)
        local_scales = scales if local_scales is None else local_scales
        local = normalize(raw, local_scales)
        priority = normalize(self.smoothed(raw), scales) @ SPI_WEIGHTS
        quality = np.where(visible[..., 1], self.quality, np.nan)
        local_count = visible.sum(axis=-1)
        comparable = visible & (local_scales > 0)
        maximum = np.where(comparable, local, -np.inf).max(axis=-1)
        minimum = np.where(comparable, local, np.inf).min(axis=-1)
        disagreement = np.where(comparable.sum(axis=-1) >= 2, maximum - minimum, np.nan)
        staleness, prior_seen = source_recency(visible, tau)
        components = np.stack((1 - local_count/3, 1 - quality,
                               disagreement, staleness.mean(axis=-1)), axis=-1)
        uncertainty = aggregate_uncertainty(components, weights)
        priority_valid = (visible & (scales > 0)).any(axis=-1)
        active, persistence, trend, has_history, classes = temporal_features(
            priority, priority_valid, threshold, gamma, history=history
        )
        features = np.concatenate((
            local, visible, priority[..., None], components[..., :2],
            np.isfinite(quality)[..., None], disagreement[..., None],
            np.isfinite(disagreement)[..., None], components[..., 3:], staleness,
            uncertainty[..., None], persistence[..., None], trend[..., None], has_history[..., None],
        ), axis=-1)
        return Features(np.nan_to_num(features, nan=0).astype(np.float32), components, uncertainty,
                        staleness, prior_seen, visible, quality, priority, persistence, trend, has_history,
                        active, classes)


def source_recency(visible, tau):
    if tau <= 0:
        raise ValueError("Recency decay must be positive.")
    result = np.empty(visible.shape, dtype=float)
    prior_seen = np.empty_like(visible)
    last = np.full(visible.shape[1:], -1, dtype=int)
    for month, mask in enumerate(visible):
        last[mask] = month
        known = last >= 0
        result[month] = np.where(known, -np.expm1(-(month - last) / tau), 1)
        prior_seen[month] = known
    return result, prior_seen


def aggregate_uncertainty(components, weights):
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (4,) or not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("Supply four nonnegative uncertainty weights with positive sum.")
    active = np.isfinite(components)
    numerator = (np.where(active, components, 0) * weights).sum(axis=-1)
    denominator = (active * weights).sum(axis=-1)
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)


def temporal_features(priority, valid, threshold, gamma, *, history=None):
    """Report t using only strictly earlier valid months as historical evidence."""
    if not np.isfinite(gamma) or gamma < 0:
        raise ValueError("Persistence decay must be finite and nonnegative.")
    threshold = np.broadcast_to(np.asarray(threshold, dtype=float), (len(priority),))
    active = valid & (priority > 0) & (priority >= threshold[:, None])
    historical_priority, historical_valid = history if history is not None else (priority, valid)
    historical_active = (historical_valid & (historical_priority > 0)
                         & (historical_priority >= threshold[:, None]))
    numerator, priority_mass, denominator = [np.zeros(priority.shape[1]) for _ in range(3)]
    persistence = np.zeros_like(priority)
    trend = np.full_like(priority, np.nan)
    has_history = np.zeros_like(valid)
    classes = np.full(valid.shape, "insufficient_evidence", dtype="U24")
    decay = np.exp(-gamma)
    for t in range(len(priority)):
        supported = denominator > 0
        has_history[t] = supported
        persistence[t] = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=supported)
        mean = np.divide(priority_mass, denominator, out=np.zeros_like(priority_mass), where=supported)
        usable = supported & valid[t]
        trend[t, usable] = priority[t, usable] - mean[usable]
        classes[t, usable] = "inactive"
        classes[t, usable & active[t]] = "intermittent"
        classes[t, usable & active[t] & (persistence[t] >= .5)] = "persistent"
        classes[t, usable & active[t] & (persistence[t] < .5) & (trend[t] >= .05)] = "emerging"
        classes[t, usable & ~active[t] & (persistence[t] > 0) & (trend[t] <= -.05)] = "declining"
        numerator = decay * (numerator + historical_active[t])
        denominator = decay * (denominator + historical_valid[t])
        priority_mass = decay * (priority_mass + np.where(historical_valid[t], historical_priority[t], 0))
    return active, persistence, trend, has_history, classes


def percentile_threshold(priority, valid, percentile=.90):
    values = priority[valid]
    return float(np.quantile(values, percentile)) if len(values) else .30

