"""Render publication figures using saved Phase 1 tables."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D

METHODS = {"mean": "Historical mean", "neighbors": "Neighbors", "idw": "IDW", "gcn": "GCN", "gat": "GATv2"}
STRATEGIES = {"random": "Random", "highest_spi": "Priority", "highest_uncertainty": "Uncertainty",
              "highest_information": "Information gain"}
COLORS = ("#377eb8", "#e66101", "#009e73", "#9e549e", "#666666")
TASK_COLORS = {"priority": "#e66101", "information": "#377eb8", "mixed": "#9e549e"}
LAT = np.arange(8, 22.01, .5)
LON = np.arange(65, 76.01, .5)
GEO = ccrs.PlateCarree()
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def _map(ax, data, values, title, units="", *, cmap="viridis", vmax=None, vmin=0, boundaries=False, norm=None):
    raster = np.full((len(LAT)-1, len(LON)-1), np.nan)
    raster[data.grid_row.to_numpy(int), data.grid_col.to_numpy(int)] = np.asarray(values, float)
    if norm is not None:
        vmin, vmax = None, None
    im = ax.pcolormesh(LON, LAT, raster, cmap=cmap, vmin=vmin, vmax=vmax, norm=norm,
                       edgecolors="#a2adba" if boundaries else "none", linewidth=.2, transform=GEO)
    ax.set_extent((65, 76, 8, 22), crs=GEO)
    ax.coastlines(resolution="10m", linewidth=.45, color="#242f3b")
    ax.set_xticks([66, 70, 74], crs=GEO)
    ax.set_yticks([8, 12, 16, 20], crs=GEO)
    ax.set_xticklabels(["66°E", "70°E", "74°E"])
    ax.set_yticklabels(["8°N", "12°N", "16°N", "20°N"])
    ax.set_title(title)
    if units:
        bar = ax.figure.colorbar(im, ax=ax, shrink=.73, pad=.025)
        bar.set_label(units)
    return im


def _layout(rows, cols, maps=False, size=None):
    kw = {"projection": GEO} if maps else {}
    fig, axes = plt.subplots(rows, cols, figsize=size or (3.15*cols, 3.1*rows), subplot_kw=kw,
                             squeeze=False, layout="constrained")
    return fig, axes.ravel()


def _sample(df, month=12):
    return df.loc[df.month.eq(month)].reset_index(drop=True)


def _curve(ax, frame, x, y, group, names):
    for color, (key, data) in zip(COLORS, frame.groupby(group, sort=False)):
        summary = data.groupby(x)[y].agg(["mean", "std"])
        label = names.get(key, key)
        ax.plot(summary.index, summary["mean"], marker="o", ms=2.4, color=color, label=label)
        spread = summary["std"].fillna(0)
        ax.fill_between(summary.index, summary["mean"] - spread, summary["mean"] + spread, alpha=.13, color=color)
    ax.grid(axis="y", alpha=.2)


def generate(out: Path):
    target = out / "figures"
    target.mkdir(exist_ok=True)
    paths = []
    config = json.loads((out / "model_config.json").read_text(encoding="utf-8"))["settings"]

    def csv(name):
        return pd.read_csv(out / f"{name}.csv")

    def save(fig, name):
        for ext in ("png", "pdf"):
            output = target / f"{name}.{ext}"
            fig.savefig(output, dpi=300, facecolor="white")
        paths.append(target / f"{name}.png")
        plt.close(fig)

    cells = csv("annual_spi_baseline")
    marine = cells.loc[cells.marine_cell]
    monthly, uncertain, temporal = csv("monthly_spi"), csv("monthly_uncertainty"), csv("temporal_persistence")
    prior, tasks, mapping = csv("predictive_information"), csv("patrol_tasks"), csv("task_cell_mapping")
    latest = _sample(monthly)
    u, h, p, t, m = map(_sample, (uncertain, temporal, prior, tasks, mapping))
    graph, edges, alpha = csv("graph_nodes"), csv("graph_edges"), csv("attention_coefficients")
    history, heldout = csv("training_history"), csv("heldout_predictions")
    comparison, robustness, ablation = csv("comparison"), csv("robustness"), csv("ablation")
    reveal, sensitivity, reliability = csv("observation_reveal"), csv("task_sensitivity"), csv("uncertainty_reliability")

    fig, ax = _layout(1, 1, maps=True, size=(4.1, 4))
    _map(ax[0], cells, cells.marine_cell, "Arabian Sea study grid", cmap=ListedColormap(["#dedad4", "#8bc4d7"]),
         vmax=1, boundaries=True)
    ax[0].legend(handles=[Line2D([], [], color=c, lw=5, label=l) for c, l in
                          [("#8bc4d7", "Marine center"), ("#dedad4", "Land center")]], loc="lower right")
    save(fig, "01_study_region")

    fig, ax = _layout(1, 3, maps=True, size=(10, 3.6))
    annual = monthly.groupby("cell_id", sort=False).agg(
        fishing_hours=("fishing_hours", "sum"), unmatched_sar_count=("unmatched_sar_count", "sum"),
        encounter_count=("encounter_count", "sum")
    ).reindex(marine.cell_id)
    for axis, key, title, unit in zip(ax, annual, ("AIS fishing effort", "Unmatched SAR", "Encounters"),
                                     ("Hours", "Detections per cell", "Events")):
        _map(axis, marine, annual[key], title, unit, vmax=annual[key].max(), cmap="cividis")
    save(fig, "02_source_activity")

    fig, ax = _layout(1, 3, maps=True, size=(10, 3.6))
    _map(ax[0], marine, marine.reproduced_annual_spi, "Archived annual SPI", "SPI", vmax=1)
    for axis, month, title in ((ax[1], 6, "June causal SPI"), (ax[2], 12, "December causal SPI")):
        month_data = _sample(monthly, month)
        _map(axis, month_data, month_data.spi, title, "SPI", vmax=1)
    save(fig, "03_surveillance_priority")

    fig, ax = _layout(1, 2, size=(8, 3.45))
    ax[0].remove()
    geo = fig.add_subplot(1, 2, 1, projection=GEO)
    _map(geo, u, u.uncertainty, "December observational uncertainty", "Index", vmax=1, cmap="magma")
    for name, color in zip(("availability", "quality", "disagreement", "recency"), COLORS):
        values = uncertain.groupby("month")[f"u_{name}"].mean()
        ax[1].plot(values.index, values, color=color, label=name.capitalize(), marker=".", ms=4)
    ax[1].set(xlabel="Month", ylabel="Mean among supported cells", ylim=(0, 1), title="Component trends")
    ax[1].legend(frameon=False)
    save(fig, "04_observational_uncertainty")

    fig, ax = _layout(2, 2, maps=True, size=(7.2, 6.1))
    class_names = ["insufficient_evidence", "inactive", "intermittent", "emerging", "persistent", "declining"]
    colors = ["#cbcbcb", "#eeeeee", "#329ca6", "#e66101", "#7b3294", "#3476a5"]
    palette = ListedColormap(colors)
    for left, right, month, label in [(ax[0], ax[1], 6, "June"), (ax[2], ax[3], 12, "December")]:
        snapshot = _sample(temporal, month)
        _map(left, snapshot, snapshot.persistence, f"{label} historical persistence", "Persistence", vmax=1)
        class_code = snapshot.class_fixed.map({name: i for i, name in enumerate(class_names)})
        _map(right, snapshot, class_code, f"{label} fixed-threshold classes", cmap=palette,
             norm=BoundaryNorm(np.arange(-.5, len(colors)+.5), len(colors)))
    ax[3].legend(handles=[Line2D([], [], color=c, marker="s", ls="", label=l.replace("_", " "))
                          for c, l in zip(colors, class_names)], loc="lower right", fontsize=6)
    save(fig, "05_hotspot_evolution")

    fig, ax = _layout(1, 1, size=(4.35, 3.25))
    axis = ax[0]
    cutoff = u.uncertainty.median()
    priority_cutoff = config["priority_threshold"]
    axis.scatter(latest.spi, u.uncertainty, c=np.where((latest.spi >= priority_cutoff) & (u.uncertainty >= cutoff),
                 "#e66101", "#377eb8"), alpha=.5, s=13, linewidth=0)
    axis.axvline(priority_cutoff, color=".3", ls="--", lw=.8, label="SPI threshold")
    axis.axhline(cutoff, color=".55", ls=":", lw=.8, label="Uncertainty median")
    axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Causal SPI", ylabel="Observational uncertainty", title="December marine cells")
    axis.legend(loc="lower right", frameon=False)
    save(fig, "06_priority_uncertainty")

    fig, ax = _layout(1, 2, maps=True, size=(7.4, 3.9))
    coords = graph[["longitude", "latitude"]].to_numpy()
    _map(ax[0], graph, graph.component, "Marine spatial graph", cmap="tab20", vmax=max(1, graph.component.max()))
    pairs = edges.loc[edges.source_node < edges.target_node, ["source_node", "target_node"]].to_numpy(int)
    ax[0].add_collection(LineCollection(coords[pairs], linewidths=.26, colors="#4e6474", alpha=.44, transform=GEO))
    _map(ax[1], graph, np.ones(len(graph)), "Strongest incoming December attention",
         cmap=ListedColormap(["#e2eff5"]), vmax=1)
    a = alpha.loc[(alpha.month == 12) & (alpha.source_node != alpha.target_node)]
    a = a.groupby(["source_node", "target_node"], as_index=False).attention.mean()
    a = a.nlargest(180, "attention").drop_duplicates("target_node").head(42)
    pairs = a[["source_node", "target_node"]].to_numpy(int)
    attention_edges = LineCollection(coords[pairs], cmap="plasma", array=a.attention.to_numpy(),
                                     linewidths=1.4, transform=GEO)
    ax[1].add_collection(attention_edges)
    fig.colorbar(attention_edges, ax=ax[1], shrink=.68, pad=.025, label="Attention")
    ax[1].scatter(*coords[pairs[:, 1]].T, s=4, color="#43223c", transform=GEO, label="Receiving nodes")
    ax[1].legend(loc="lower right", fontsize=7)
    save(fig, "07_graph_attention")

    fig, axes = _layout(1, 3, size=(10, 3.45))
    a = history.loc[history.method.eq("gat") & history.seed.eq(history.seed.min())]
    axes[0].plot(a.epoch, a.train_mse, label="Training", color=COLORS[0])
    axes[0].plot(a.epoch, a.validation_mse, label="Validation", color=COLORS[1])
    axes[0].set(xlabel="Epoch", ylabel="Masked MSE", title="GATv2 training")
    axes[0].legend(frameon=False)
    for color, (source, frame) in zip(COLORS, heldout.groupby("source")):
        axes[1].scatter(frame.observed, frame.reconstructed, s=9, alpha=.55, label=source.capitalize(),
                        color=color, linewidth=0)
    axes[1].plot([0, 1], [0, 1], color=".55", lw=.8, ls=":")
    axes[1].set(xlabel="Observed activity", ylabel="Reconstructed activity", title="Held-out source entries", xlim=(0, 1), ylim=(0, 1))
    axes[1].legend(frameon=False, fontsize=7)
    axes[2].remove()
    geo = fig.add_subplot(1, 3, 3, projection=GEO)
    error = heldout.assign(error=(heldout.observed - heldout.reconstructed).abs()).groupby("cell_id").error.mean()
    _map(geo, graph, graph.cell_id.map(error), "Test error by cell", "Mean absolute error", vmax=max(.15, error.max()), cmap="magma")
    save(fig, "08_gat_reconstruction")

    fig, ax = _layout(1, 2, size=(7.3, 2.9))
    pooled = comparison.query("split == 'test' and target == 'pooled'")
    for axis, metric in zip(ax, ("mae", "rmse")):
        summary = pooled.groupby("method")[metric].agg(["mean", "std"]).reindex(METHODS)
        axis.bar(list(METHODS.values()), summary["mean"], yerr=summary["std"].fillna(0),
                 color=COLORS, capsize=3, alpha=.85)
        for i, method in enumerate(METHODS):
            axis.scatter(np.full(pooled.method.eq(method).sum(), i), pooled.loc[pooled.method.eq(method), metric],
                         color="#273347", s=8, zorder=3)
        axis.tick_params(axis="x", rotation=30)
        axis.set(ylabel=metric.upper(), title=f"Test {metric.upper()}")
    save(fig, "09_model_comparison")

    fig, ax = _layout(1, 3, size=(10, 2.9))
    for axis, pattern in zip(ax, ("random", "contiguous", "source")):
        _curve(axis, robustness.query("target == 'pooled' and pattern == @pattern"), "rate", "rmse", "method", METHODS)
        axis.set(xlabel="Fraction hidden", ylabel="Test RMSE", title=pattern.capitalize())
    ax[-1].legend(frameon=False, fontsize=7)
    save(fig, "10_missingness_robustness")

    fig, ax = _layout(1, 1, size=(5.4, 3.05))
    a = ablation.query("target == 'pooled'").groupby("variant").rmse.agg(["mean", "std"])
    ax[0].barh(a.index.str.replace("_", " "), a["mean"], xerr=a["std"].fillna(0), color="#377eb8", capsize=3)
    ax[0].set(xlabel="Test RMSE", title="Retrained GAT variants")
    save(fig, "11_ablation_analysis")

    fig, ax = _layout(1, 3, size=(9.9, 3.25))
    ax[0].remove()
    geo = fig.add_subplot(1, 3, 1, projection=GEO)
    gain = p.expected_information_gain_nats
    _map(geo, p, gain, "December expected information", "Nats", vmax=gain.max(), cmap="magma")
    for axis, x, label in [(ax[1], u.uncertainty, "Observational uncertainty"), (ax[2], latest.spi, "Causal SPI")]:
        axis.scatter(x, gain, color="#377eb8", s=10, alpha=.5, linewidth=0)
        axis.set(xlabel=label, ylabel="Expected information (nats)")
    save(fig, "12_expected_information")

    fig, ax = _layout(1, 2, size=(7.4, 2.9))
    for axis, key, label in [(ax[0], "rmse_improvement", "Reconstruction RMSE improvement"),
                             (ax[1], "prior_variance_reduction", "Posterior variance reduction")]:
        _curve(axis, reveal, "budget", key, "method", STRATEGIES)
        axis.axhline(0, color=".5", lw=.7)
        axis.set(xlabel="Revealed observations", ylabel=label)
    ax[0].legend(frameon=False, fontsize=7)
    save(fig, "13_observation_reveal")

    fig, ax = _layout(1, 2, maps=True, size=(7.1, 3.65))
    candidate = m.loc[m.cluster_member].copy()
    candidate["task_type"] = np.select(
        [candidate.priority_candidate & candidate.information_candidate, candidate.priority_candidate],
        ["mixed", "priority"], default="information",
    )
    for axis, title in zip(ax, ("December candidate cells", "Marine task representatives")):
        _map(axis, latest, np.ones(len(latest)), title, cmap=ListedColormap(["#e3eef2"]), vmax=1)
    for key, color in TASK_COLORS.items():
        subset = candidate.loc[candidate.task_type.eq(key)]
        actual = t.loc[t.task_type.eq(key)]
        ax[0].scatter(65.25 + .5 * subset.grid_col, 8.25 + .5 * subset.grid_row, s=8, color=color, transform=GEO)
        ax[1].scatter(actual.longitude, actual.latitude, s=22, color=color, transform=GEO,
                      linewidth=.4, edgecolors="#262f3a", label=key.capitalize())
    ax[1].legend(frameon=False, loc="lower right", fontsize=7)
    save(fig, "14_surveillance_tasks")

    fig, ax = _layout(1, 3, size=(10.4, 3.2))
    eps = sensitivity.loc[sensitivity.parameter.eq("eps_km") | sensitivity.scenario.eq("baseline")].copy()
    ax[0].plot(eps.groupby("eps_km").task_count.mean(), color=COLORS[0], marker="o")
    ax[0].set(xlabel="DBSCAN epsilon (km)", ylabel="Mean monthly tasks", title="Clustering sensitivity")
    rel = reliability.loc[reliability.uncertainty.eq("total_standard_deviation")]
    _curve(ax[1], rel, "quantile", "mae", "target", {})
    ax[1].set(xlabel="Within-source uncertainty bin", ylabel="Held-out MAE", title="Uncertainty reliability")
    ax[1].legend(frameon=False, fontsize=7)
    noise = sensitivity.loc[sensitivity.parameter.eq("noise") | sensitivity.scenario.eq("baseline")].copy()
    ax[2].plot(noise.groupby("observation_noise").expected_information_per_cell_nats.mean(),
               color=COLORS[1], marker="o")
    ax[2].set(xlabel="Patrol noise variance", ylabel="Mean gain per cell (nats)", title="Noise sensitivity", xscale="log")
    save(fig, "15_sensitivity_reliability")
    return paths

