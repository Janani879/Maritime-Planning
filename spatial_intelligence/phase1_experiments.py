"""Chronological comparison, robustness, ablations, observation reveal and reliability."""
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from .phase1_data import SOURCES, SPI_WEIGHTS
from .phase1_features import ABLATIONS
from .phase1_models import baseline_prediction, error_metrics, residual_variance
from .phase1_tasks import gaussian_information, gaussian_update

TRAIN, VAL, TEST = np.arange(8), np.arange(8, 10), np.arange(10, 12)
BASELINES = ("mean", "neighbors", "idw")
MODELS = ("gcn", "gat")


def _save_model(path, model, history, seconds):
    temp = path.with_suffix(".tmp")
    torch.save({"weights": model.state_dict(), "history": history, "seconds": seconds}, temp)
    temp.replace(path)


def fit_or_resume(protocol, seed, train, val, profile, kind, ablation, path, resume):
    from .phase1_models import ReconstructionModel

    if resume and path.exists():
        state = torch.load(path, map_location=protocol.device, weights_only=True)
        model = ReconstructionModel(kind, **protocol.params["model"]).to(protocol.device)
        model.load_state_dict(state["weights"])
        return model.eval(), state["history"], state["seconds"]
    model, history, seconds = protocol.fit(seed, train, val, profile, kind, ablation)
    _save_model(path, model, history, seconds)
    return model, history, seconds


def score(protocol, index, hidden, prediction):
    details = []
    for name, channel in [("pooled", slice(None)), *[(s, f) for f, s in enumerate(SOURCES)]]:
        selected = hidden[index, :, channel]
        if selected.any():
            details.append({"target": name, **error_metrics(protocol.target[index, :, channel][selected],
                                                          prediction[..., channel][selected])})
    return details


def comparative(protocol, profile, root, checkpoints, resume):
    comparison, robustness, ablations, history, reliability, acquisition = [], [], [], [], [], []
    for seed in profile["seeds"]:
        print(f"Experiment seed {seed}", flush=True)
        hidden = protocol.masks(seed + 10000)
        inputs = protocol.make(hidden)
        neural = {}
        for method in (*BASELINES, *MODELS):
            train_seconds = 0.
            if method in MODELS:
                model, records, train_seconds = fit_or_resume(
                    protocol, seed, TRAIN, VAL, profile, method, "full",
                    checkpoints / f"{method}-{seed}.pt", resume
                )
                neural[method] = model
                history.extend({"method": method, "seed": seed, **r} for r in records)
            for label, months in (("validation", VAL), ("test", TEST)):
                start = perf_counter()
                prediction = (protocol.predict(neural[method], inputs.tensor[months]) if method in neural
                              else baseline_prediction(method, protocol, inputs, months, TRAIN))
                elapsed = perf_counter() - start
                rows = score(protocol, months, hidden, prediction)
                comparison.extend({"seed": seed, "method": method, "split": label, "train_seconds": train_seconds,
                                   "inference_seconds": elapsed, **r} for r in rows)
        for pattern in ("random", "contiguous", "source"):
            for rate in (.10, .20, .30, .40, .50):
                alternate = protocol.masks(seed + 17000, rate, pattern)
                features = protocol.make(alternate)
                for method in (*BASELINES, *MODELS):
                    prediction = (protocol.predict(neural[method], features.tensor[TEST]) if method in neural
                                  else baseline_prediction(method, protocol, features, TEST, TRAIN))
                    robustness.extend({"seed": seed, "method": method, "pattern": pattern, "rate": rate,
                                       "realized_rate": float(alternate[TEST].sum() / protocol.study.available[TEST].sum()),
                                       **r} for r in score(protocol, TEST, alternate, prediction))
        for variant in ABLATIONS:
            if variant == "full":
                model = neural["gat"]
                seconds = next(r["train_seconds"] for r in comparison if r["seed"] == seed and r["method"] == "gat")
            else:
                kind = "mlp" if variant == "without_attention" else "gat"
                model, records, seconds = fit_or_resume(
                    protocol, seed, TRAIN, VAL, profile, kind, variant,
                    checkpoints / f"{variant}-{seed}.pt", resume
                )
                history.extend({"method": variant, "seed": seed, **r} for r in records)
            features = protocol.make(hidden, variant)
            prediction = protocol.predict(model, features.tensor[TEST])
            ablations.extend({"seed": seed, "variant": variant, "train_seconds": seconds, **r}
                             for r in score(protocol, TEST, hidden, prediction))
        val_draws = protocol.mc(neural["gat"], inputs.tensor[VAL], profile["mc_passes"], seed + 321)
        floor = protocol.params["variance_floor"]
        fallback = protocol.params["early_residual_variance"]
        residual = residual_variance(protocol.target[VAL], val_draws, hidden[VAL], floor, fallback)
        draws = protocol.mc(neural["gat"], inputs.tensor[TEST], profile["mc_passes"], seed + 322)
        reliability.extend(reliability_rows(protocol, seed, inputs, hidden, draws, residual))
        acquisition.extend(observation_reveal(protocol, neural["gat"], residual, profile, seed))
        if seed == profile["seeds"][0]:
            save_heldout(root, protocol, inputs, hidden, draws, residual)
    for filename, rows in (
        ("comparison", comparison), ("robustness", robustness), ("ablation", ablations),
        ("training_history", history), ("uncertainty_reliability", reliability),
        ("observation_reveal", acquisition),
    ):
        pd.DataFrame(rows).to_csv(root / f"{filename}.csv", index=False)


def reliability_rows(protocol, seed, features, hidden, draws, residual):
    mean, model_var = draws.mean(axis=0), draws.var(axis=0, ddof=1)
    variance = model_var + residual
    result = []
    for f, target_name in enumerate(SOURCES):
        mask = hidden[TEST, :, f]
        if not mask.any():
            continue
        error = np.abs(protocol.target[TEST, :, f][mask] - mean[..., f][mask])
        supported = {
            "mc_standard_deviation": np.sqrt(model_var[..., f][mask]),
            "total_standard_deviation": np.sqrt(variance[..., f][mask]),
            "observational_uncertainty": features.uncertainty[TEST][mask],
        }
        covered = error <= (1.645 * supported["total_standard_deviation"])
        for uncertainty, values in supported.items():
            rho = (float(spearmanr(values, error).statistic)
                   if np.ptp(values) > 0 and np.ptp(error) > 0 else np.nan)
            # Identical uncertainty values stay in the same quantile bin.
            cutoffs = np.quantile(values, [.2, .4, .6, .8])
            bins = np.searchsorted(cutoffs, values, side="left")
            for quantile in np.unique(bins):
                b = bins == quantile
                result.append({"seed": seed, "target": target_name, "uncertainty": uncertainty,
                               "spearman": rho, "quantile": int(quantile + 1), "n": int(b.sum()),
                               "mean_uncertainty": float(values[b].mean()), "mae": float(error[b].mean()),
                               "interval90_coverage": float(covered[b].mean())})
    return result


def save_heldout(root, protocol, inputs, hidden, draws, residual):
    t, node, f = np.nonzero(hidden[TEST])
    means = draws.mean(axis=0)
    model_variance = draws.var(axis=0, ddof=1)
    pd.DataFrame({
        "month": TEST[t] + 1, "cell_id": protocol.study.grid.cell_id.to_numpy()[node],
        "source": np.array(SOURCES)[f], "observed": protocol.target[TEST[t], node, f],
        "reconstructed": means[t, node, f], "predictive_variance": model_variance[t, node, f],
        "total_variance": model_variance[t, node, f] + residual[f],
        "observational_uncertainty": inputs.uncertainty[TEST[t], node],
    }).to_csv(root / "heldout_predictions.csv", index=False)


def observation_reveal(protocol, model, residual, profile, seed):
    """Reveal noisy scalar observations from originally recorded test cells."""
    params = protocol.params
    rng = np.random.default_rng(seed + 401)
    noise, floor = params["observation_noise"], params["variance_floor"]
    masks = np.zeros_like(protocol.study.available)
    for month in TEST:
        candidates = np.flatnonzero(protocol.study.available[month].any(axis=-1))
        selected = rng.choice(candidates, max(1, round(.2 * len(candidates))), replace=False)
        masks[month, selected] = protocol.study.available[month, selected]
    features = protocol.make(masks)
    draws = protocol.mc(model, features.tensor[TEST], profile["mc_passes"], seed + 402)
    rows = []
    for j, month in enumerate(TEST):
        nodes = np.flatnonzero(masks[month].any(axis=-1))
        w = masks[month, nodes] * SPI_WEIGHTS
        w /= w.sum(axis=-1, keepdims=True)
        truth = (protocol.target[month, nodes] * w).sum(axis=-1)
        latent = (draws[:, j, nodes, :] * w).sum(axis=-1)
        center = latent.mean(axis=0)
        prior = latent.var(axis=0, ddof=1) + (w**2 * residual).sum(axis=-1)
        posterior, gain = gaussian_information(prior, noise, floor)
        observed = truth + rng.normal(0, np.sqrt(noise), size=len(truth))
        updated = gaussian_update(center, prior, observed, noise, floor)
        priority = features.spi[month, nodes]
        uncertainty = features.uncertainty[month, nodes]
        # Reuse the same simulated observation per cell for all strategies.
        ranking = {
            "random": rng.permutation(len(nodes)),
            "highest_spi": np.argsort(-priority, kind="stable"),
            "highest_uncertainty": np.argsort(-uncertainty, kind="stable"),
            "highest_information": np.argsort(-gain, kind="stable"),
        }
        initial = error_metrics(truth, center)["rmse"]
        budgets = [b for b in (0, 1, 3, 5, 10, 15, 20, 30) if b <= len(nodes)]
        for method, order in ranking.items():
            for budget in budgets:
                picked = order[:budget]
                estimate = center.copy()
                estimate[picked] = updated[picked]
                end = error_metrics(truth, estimate)["rmse"]
                mass = float(priority[picked].sum())
                rows.append({"seed": seed, "month": int(month + 1), "method": method, "budget": budget,
                             "candidate_cells": len(nodes), "initial_rmse": initial, "updated_rmse": end,
                             "rmse_improvement": initial - end, "prior_variance_reduction": float((prior - posterior)[picked].sum()),
                             "gain_nats": float(gain[picked].sum()), "priority_mass": mass,
                             "priority_fraction": mass / float(priority.sum()) if priority.sum() > 0 else 0.,
                             "nats_per_observation": float(gain[picked].sum()/budget) if budget else 0.})
    return rows

