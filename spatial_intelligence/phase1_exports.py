"""Causal snapshots, model-based cell information, tasks and sensitivity exports."""
from dataclasses import replace
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from .phase1_data import SOURCES, SPI_WEIGHTS, fit_scales, normalize, past_scales, write_json
from .phase1_features import UNCERTAINTY_NAMES, aggregate_uncertainty, percentile_threshold
from .phase1_tasks import TaskSettings, generate_month_tasks, gaussian_information

TRAIN = np.arange(8)


def monthly_table(study, fields):
    columns = ["cell_id", "grid_row", "grid_col", "latitude", "longitude", "area_km2"]
    table = pd.concat([study.grid[columns]] * 12, ignore_index=True)
    table.insert(1, "month", np.repeat(np.arange(1, 13), len(study.grid)))
    return table.assign(**{key: values.reshape(-1) for key, values in fields.items()})


def export_spatial(study, grid, arrays, audit, params, out):
    scales, local_scales = past_scales(study.activity), past_scales(study.raw)
    features = study.make(scales, weights=params["uncertainty_weights"], tau=params["recency_tau_months"],
                          threshold=params["priority_threshold"], gamma=params["persistence_decay"],
                          local_scales=local_scales)
    valid = (study.available & (scales > 0)).any(axis=-1)
    cutoffs = np.array([
        percentile_threshold(features.spi[:t], valid[:t], params["persistence_percentile"])
        for t in range(12)
    ])
    percentile = study.make(scales, threshold=cutoffs, gamma=params["persistence_decay"], local_scales=local_scales)
    normalized = normalize(study.activity, scales)
    retro = normalize(study.activity, study.activity.max(axis=1, keepdims=True))
    monthly_table(study, {
        "fishing_hours": study.raw[..., 0], "unmatched_sar_count": study.raw[..., 1],
        "encounter_count": study.raw[..., 2], "sar_smoothed_count": study.activity[..., 1],
        "normalized_fishing": normalized[..., 0], "normalized_sar": normalized[..., 1],
        "normalized_encounters": normalized[..., 2], "spi": features.spi,
        "legacy_descriptive_spi": arrays["legacy_monthly"], "corrected_descriptive_spi": retro @ SPI_WEIGHTS,
        "causal_scale_available": np.broadcast_to((scales > 0).any(axis=-1), features.spi.shape),
    }).to_csv(out / "monthly_spi.csv", index=False)

    grid = grid.copy()
    grid["reproduced_annual_spi"] = np.nan
    grid.loc[grid.marine_cell, "reproduced_annual_spi"] = arrays["legacy_monthly"].mean(axis=0)
    grid.to_csv(out / "annual_spi_baseline.csv", index=False)
    monthly_table(study, {
        "uncertainty": features.uncertainty, "sar_presence_quality": features.quality,
        **{f"u_{k}": features.components[..., i] for i, k in enumerate(UNCERTAINTY_NAMES)},
        **{f"{s}_{name}": matrix[..., i] for i, s in enumerate(SOURCES) for name, matrix in (
            ("record_available", features.visible), ("recency", features.staleness),
            ("ever_observed", features.prior_seen),
            ("recorded_zero", features.visible & (study.raw == 0)),
            ("physical_coverage", np.full(study.raw.shape, "unknown")),
        )},
    }).to_csv(out / "monthly_uncertainty.csv", index=False)
    monthly_table(study, {
        "persistence": features.persistence, "priority_trend": features.trend,
        "historical_evidence": features.history_available, "priority_supported": valid,
        "hotspot_fixed": features.active, "class_fixed": features.classes,
        "hotspot_percentile": percentile.active, "class_percentile": percentile.classes,
        "persistence_percentile": percentile.persistence, "trend_percentile": percentile.trend,
        "threshold_percentile": np.broadcast_to(cutoffs[:, None], valid.shape),
    }).to_csv(out / "temporal_persistence.csv", index=False)
    fixed_scale = fit_scales(study.activity[TRAIN])
    training_priority = (normalize(study.activity[TRAIN], fixed_scale) @ SPI_WEIGHTS)
    training_cutoff = percentile_threshold(training_priority, study.available[TRAIN].any(axis=-1),
                                           params["persistence_percentile"])
    retrospective_fixed = study.make(fixed_scale, threshold=params["priority_threshold"],
                                     gamma=params["persistence_decay"])
    retrospective_percentile = study.make(fixed_scale, threshold=training_cutoff,
                                          gamma=params["persistence_decay"])
    threshold_rows = []
    for scheme, feature_set, thresholds, first in (
        ("past_scaled_fixed", features, np.full(12, params["priority_threshold"]), 0),
        ("past_scaled_percentile", percentile, cutoffs, 0),
        ("training_scaled_fixed", retrospective_fixed, np.full(12, params["priority_threshold"]), 8),
        ("training_scaled_percentile", retrospective_percentile, np.full(12, training_cutoff), 8),
    ):
        for t in range(first, 12):
            classes, counts = np.unique(feature_set.classes[t], return_counts=True)
            threshold_rows.append({"scheme": scheme, "month": t + 1, "threshold": thresholds[t],
                                   "active_cells": int(feature_set.active[t].sum()),
                                   "mean_persistence": float(feature_set.persistence[t].mean()),
                                   **dict(zip(classes, counts))})
    pd.DataFrame(threshold_rows).fillna(0).to_csv(out / "hotspot_threshold_comparison.csv", index=False)
    write_json(out / "data_audit.json", audit)
    write_json(out / "normalization.json", {
        "causal_smoothed_source_maxima": scales[:, 0].tolist(),
        "causal_raw_source_maxima": local_scales[:, 0].tolist(),
        "retrospective_monthly_maxima": study.activity.max(axis=1).tolist(),
        "experiment_smoothed_source_maxima": fit_scales(study.activity[TRAIN]).tolist(),
        "experiment_raw_source_maxima": fit_scales(study.raw[TRAIN]).tolist(),
        "experiment_training_priority_percentile": training_cutoff,
    })
    return features


def deploy(study, edges, edge_features, distances, params, profile, device, out, checkpoints, protocol, resume):
    """Train only on months completed before each decision and export contextual priors."""
    from .phase1_experiments import VAL, fit_or_resume
    from .phase1_features import FEATURES
    from .phase1_models import MaskedProtocol, residual_variance

    base_seed = profile["seeds"][0]
    width = params["model"]["hidden"] * params["model"]["heads"]
    n = len(study.grid)
    shape = (12, n)
    mean = np.full(shape + (3,), np.nan)
    variance = np.full_like(mean, np.nan)
    latent_mean = np.full(shape, np.nan)
    model_var, prior = np.full(shape, np.nan), np.full(shape, np.nan)
    embeddings = np.full(shape + (width,), np.nan, dtype=np.float32)
    attention = []
    manifest = []
    # Color based on row and column parity so immediate neighbors stay visible.
    folds = 2 * (study.grid.grid_row.to_numpy() % 2) + study.grid.grid_col.to_numpy() % 2
    for month in range(1, 12):
        start = perf_counter()
        if month >= 10:
            train, val = TRAIN, VAL
            model_protocol = protocol
            path = checkpoints / f"gat-{base_seed}.pt"
            schedule = profile
        else:
            train = np.arange(max(1, month - 1))
            val = np.arange(len(train), month)
            model_protocol = MaskedProtocol(study, fit_scales(study.activity[train]), fit_scales(study.raw[train]),
                                            distances, edges, edge_features, params, device)
            path = checkpoints / f"rolling-gat-m{month+1:02d}.pt"
            schedule = {**profile, "epochs": min(profile["epochs"], 15)} if not len(val) else profile
        model, _, fit_seconds = fit_or_resume(model_protocol, base_seed, train, val, schedule, "gat", "full",
                                               path, resume or month >= 10)
        floor, fallback = params["variance_floor"], params["early_residual_variance"]
        residual = np.full(3, fallback)
        if len(val):
            masks = model_protocol.masks(base_seed + 10000)
            x = model_protocol.make(masks).tensor[val]
            calibrated = model_protocol.mc(model, x, profile["mc_passes"], base_seed + 321)
            residual = residual_variance(model_protocol.target[val], calibrated, masks[val], floor, fallback)
        with torch.no_grad():
            x = torch.as_tensor(model_protocol.full.tensor[month], device=device)
            z, _, scores = model(x, model_protocol.edges, model_protocol.edge_features, attention=True)
            embeddings[month] = z.cpu().numpy()
            edge_index, alpha = scores
            for head in range(alpha.shape[1]):
                attention.append(pd.DataFrame({
                    "month": month + 1, "source_node": edge_index[0].cpu().numpy(),
                    "target_node": edge_index[1].cpu().numpy(), "head": head,
                    "attention": alpha[:, head].cpu().numpy(),
                }))
        masked_frames = []
        for fold in range(4):
            masks = np.zeros_like(study.available)
            masks[month, folds == fold] = study.available[month, folds == fold]
            masked_frames.append(model_protocol.make(masks).tensor[month])
        draws = model_protocol.mc(model, np.stack(masked_frames), profile["mc_passes"], base_seed + month + 800)
        draws = draws[:, folds, np.arange(n), :]
        mean[month], variance[month] = draws.mean(axis=0), draws.var(axis=0, ddof=1)
        latent = draws @ SPI_WEIGHTS
        latent_mean[month] = latent.mean(axis=0)
        model_var[month] = latent.var(axis=0, ddof=1)
        prior[month] = np.maximum(model_var[month] + (residual * SPI_WEIGHTS**2).sum(), floor)
        manifest.append({"month": month + 1, "fit_months": (train + 1).tolist(),
                         "validation_months": (val + 1).tolist(), "checkpoint": path.relative_to(out).as_posix(),
                         "source_residual_variances": residual.tolist(), "training_seconds": fit_seconds,
                         "elapsed_seconds": perf_counter() - start})
        print(f"Causal deployment month {month+1:02d}", flush=True)

    noise = params["observation_noise"]
    post, gain = gaussian_information(prior, noise, params["variance_floor"])
    monthly_table(study, {
        "latent_mean": latent_mean, "predictive_variance": model_var, "prior_variance": prior,
        "posterior_variance": post, "expected_information_gain_nats": gain,
        "assumed_observation_noise": np.full(shape, noise),
        **{f"{s}_reconstructed": mean[..., i] for i, s in enumerate(SOURCES)},
        **{f"{s}_predictive_variance": variance[..., i] for i, s in enumerate(SOURCES)},
    }).to_csv(out / "predictive_information.csv", index=False)
    monthly_table(study, {f"embedding_{i}": embeddings[..., i] for i in range(width)}).to_csv(
        out / "gat_embeddings.csv", index=False
    )
    torch.save(torch.tensor(embeddings), out / "graph_embeddings.pt")
    pd.concat(attention, ignore_index=True).to_csv(out / "attention_coefficients.csv", index=False)
    write_json(out / "deployment_models.json", {"feature_names": FEATURES, "months": manifest,
                                                "january": "No preceding training data or variance estimate."})
    return prior, model_var


def _tasks(study, distances, features, prior, variance, params, settings, weights, noise):
    uncertainty = aggregate_uncertainty(features.components, weights)
    outputs = [
        generate_month_tasks(study.grid, distances, month + 1, features.spi[month], uncertainty[month],
                             features.persistence[month], prior[month], variance[month], noise,
                             settings, params["variance_floor"])
        for month in range(12)
    ]
    return tuple(pd.concat([item for item in group if not item.empty], ignore_index=True)
                 if any(not item.empty for item in group) else group[0] for group in zip(*outputs))


def export_tasks(study, distances, features, prior, variance, params, profile_name, out):
    settings = TaskSettings(**params["tasks"])
    weights = params["uncertainty_weights"]
    noise = params["observation_noise"]
    tasks, mapping = _tasks(study, distances, features, prior, variance, params, settings, weights, noise)
    tasks.to_csv(out / "patrol_tasks.csv", index=False)
    mapping.to_csv(out / "task_cell_mapping.csv", index=False)
    grid_area = study.grid.set_index("cell_id").area_km2
    configurations = [
        ("baseline", "setting", "default", settings, weights, noise),
        *[(f"priority_{x}", "priority_threshold", x, replace(settings, priority_threshold=x), weights, noise)
          for x in (.20, .40)],
        *[(f"gain_{x}", "gain_threshold", x, replace(settings, gain_threshold=x), weights, noise)
          for x in (.02, .10, .20)],
        *[(f"screening_{x}", "information_candidate_limit", x if x is not None else "unlimited",
           replace(settings, information_candidate_limit=x), weights, noise)
          for x in (15, 60, None)],
        *[(f"epsilon_{x}", "eps_km", x, replace(settings, eps_km=x), weights, noise)
          for x in (55., 105.)],
        *[(f"min_samples_{x}", "min_samples", x, replace(settings, min_samples=x), weights, noise)
          for x in (2, 5)],
        *[(f"uncertainty_{name}", "uncertainty_weights", name, settings, w, noise)
          for name, w in (("equal", (.25, .25, .25, .25)), ("availability", (.65, .1, .1, .15)))],
        *[(f"noise_{x}", "noise", x, settings, weights, x)
          for x in params["observation_noise_sensitivity"] if x != noise],
    ]
    if profile_name == "extended":
        configurations.extend(
            (f"radius_{x}", "observation_radius_km", x, replace(settings, observation_radius_km=x), weights, noise)
            for x in (25., 50., 100.)
        )
    sensitivity = []
    for name, parameter, value, config, w, r in configurations:
        table, cells = (tasks, mapping) if name == "baseline" else _tasks(
            study, distances, features, prior, variance, params, config, w, r
        )
        alternative = aggregate_uncertainty(features.components, w)
        _, ig = gaussian_information(prior, r, params["variance_floor"])
        for month in range(1, 13):
            monthly = table.loc[table.month.eq(month)]
            monthly_cells = cells.loc[cells.month.eq(month)]
            covered = monthly_cells.loc[monthly_cells.reward_eligible.eq(True)]
            sensitivity.append({
                "scenario": name, "parameter": parameter, "value": value, "month": month,
                "eps_km": config.eps_km, "observation_noise": r,
                "task_count": len(monthly), "isolated_count": int(monthly.isolated.sum()),
                "mean_cluster_size": float(monthly.cell_count.mean()) if len(monthly) else 0.,
                "maximum_cluster_size": int(monthly.cell_count.max()) if len(monthly) else 0,
                "priority_tasks": int(monthly.task_type.eq("priority").sum()),
                "information_tasks": int(monthly.task_type.eq("information").sum()),
                "mixed_tasks": int(monthly.task_type.eq("mixed").sum()),
                "information_cells_above_threshold": int((ig[month - 1] >= config.gain_threshold).sum()),
                "information_candidates_screened_in": int(monthly_cells.information_candidate.sum()),
                "priority_candidates": int(monthly_cells.priority_candidate.sum()),
                "cluster_priority_mass": float(monthly.priority_mass.sum()),
                "service_priority_mass": float(monthly.service_priority_mass.sum()),
                "available_grid_priority_mass": float(features.spi[month - 1].sum()),
                "cluster_information_nats": float(monthly.cluster_information_gain_nats.sum()),
                "service_information_nats": float(monthly.information_gain_nats.sum()),
                "available_grid_information_nats": float(np.nansum(ig[month - 1])),
                "expected_information_per_cell_nats": float(np.nanmean(ig[month - 1])) if month > 1 else np.nan,
                "cells_observable": len(covered),
                "marine_area_fraction": float(grid_area.reindex(covered.cell_id).sum() / grid_area.sum()),
                "mean_uncertainty": float(np.nanmean(alternative[month - 1])),
                "mean_abs_uncertainty_change": float(np.nanmean(np.abs(alternative[month - 1] - features.uncertainty[month - 1]))),
            })
    pd.DataFrame(sensitivity).to_csv(out / "task_sensitivity.csv", index=False)
    return tasks, mapping

