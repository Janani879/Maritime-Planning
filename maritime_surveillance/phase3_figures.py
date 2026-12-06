"""Publication figures rendered solely from the archived research artifacts."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PHASE1 = ROOT / "spatial_intelligence/outputs/phase1/research"
PHASE2 = ROOT / "outputs/phase2/v1/research"
OUTPUT = ROOT / "outputs/phase3/v1/research"
GEO = ccrs.PlateCarree()
LON = np.arange(65, 76.01, .5)
LAT = np.arange(8, 22.01, .5)
INK, MUTED = "#192c3e", "#53697a"
TEAL, BLUE, ORANGE, MAGENTA = "#008877", "#2778a8", "#c55f22", "#a5548c"
PALETTE = (BLUE, ORANGE, TEAL, MAGENTA, "#505969", "#7c6515", "#5b52a1")
WATER = "#edf4f7"
TASK_COLORS = {"priority": ORANGE, "information": BLUE, "mixed": MAGENTA}
SPATIAL_NAMES = {"mean": "Historical", "neighbors": "Neighbors", "idw": "IDW", "gcn": "GCN", "gat": "GATv2"}
NAMES = {
    "greedy_priority": "Greedy priority", "traditional_aco": "Traditional ACO",
    "priority_boosted": "Priority-boosted", "adapted_apb": "Adapted APB-ACO",
    "apb_aligned": "Aligned APB-ACO", "aligned_apb": "Aligned APB-ACO",
    "single_multi": "Aligned single", "single_aligned": "Aligned single",
    "fixed_dual": "Fixed dual", "tuned_dual": "Tuned fixed dual",
    "fixed_tuned": "Tuned fixed dual", "rule_dual": "Rule-based dual", "random_dual": "Random control",
    "ppo_dual": "PPO + GAT", "ppo_gat": "PPO + GAT", "ppo_no_gat": "PPO without GAT",
    "ppo_neighborhood": "PPO + neighbors", "ppo_neighbors": "PPO + neighbors",
    "greedy_multi": "Multi-objective greedy",
    "static": "Static", "periodic": "Periodic", "adaptive": "Event-triggered",
}
METHOD_COLORS = {
    "traditional_aco": "#626b7a", "adapted_apb": ORANGE, "single_multi": BLUE,
    "single_aligned": BLUE, "fixed_dual": TEAL, "tuned_dual": TEAL, "fixed_tuned": TEAL,
    "rule_dual": "#5b52a1", "random_dual": "#7c6515", "ppo_dual": MAGENTA, "ppo_gat": MAGENTA,
    "static": "#626b7a", "periodic": ORANGE, "adaptive": BLUE,
}
MONTH = ["", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


@dataclass(frozen=True)
class Figure:
    identifier: str
    title: str
    question: str
    caption: str
    tier: str = "main"
    svg: bool = False


class Atlas:
    def __init__(self, output, phase1, phase2):
        self.output = Path(output).resolve()
        self.roots = {"final": self.output, "phase1": Path(phase1).resolve(), "phase2": Path(phase2).resolve()}
        self.cache = {}
        self.sources = set()
        self.missing = set()
        self.manifest = []
        self.paths = []

    def source(self, name, phase="final"):
        path = self.roots[phase] / name
        if path.is_file():
            self.sources.add((phase, name))
        else:
            self.missing.add((phase, name))
        return path

    def csv(self, name, phase="final"):
        path = self.source(f"{name}.csv", phase)
        key = (path, "csv")
        if key not in self.cache:
            try:
                self.cache[key] = pd.read_csv(path)
            except (FileNotFoundError, pd.errors.EmptyDataError):
                self.cache[key] = pd.DataFrame()
        return self.cache[key]

    def json(self, name, phase="final"):
        path = self.source(f"{name}.json", phase)
        key = (path, "json")
        if key not in self.cache:
            self.cache[key] = json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else []
        return self.cache[key]

    def save(self, fig, spec):
        target = self.output / "figures" / spec.tier
        target.mkdir(parents=True, exist_ok=True)
        names = {}
        for extension in (("png", "pdf", "svg") if spec.svg else ("png", "pdf")):
            file = target / f"{spec.identifier}.{extension}"
            fig.savefig(file, dpi=300, facecolor="white")
            names[extension] = file.relative_to(self.output).as_posix()
            if extension == "png":
                self.paths.append(file)
        plt.close(fig)
        self.manifest.append({
            "id": spec.identifier,
            "title": spec.title,
            "tier": spec.tier,
            "research_question": spec.question,
            "caption": spec.caption,
            "sources": [_provenance(self.roots[phase] / name, phase) for phase, name in sorted(self.sources)],
            "unavailable_sources": [{"stage": phase, "file": name} for phase, name in sorted(self.missing)],
            "generator": "maritime_surveillance/phase3_figures.py",
            "experimental_configuration": self.configuration(),
            "dpi": 300,
            "files": names,
        })
        self.sources.clear()
        self.missing.clear()

    def configuration(self):
        candidates = (
            ("final", "frozen_config.json"), ("final", "run_config.json"),
            ("final", "protocol.json"), ("final", "run_manifest.json"),
            ("final", "config.json"), ("final", "benchmark_manifest.json"),
            ("final", "manifest.json"), ("final", "experiment_manifest.json"),
            ("final", "manifests/benchmarks.json"), ("final", "manifests/final_config.json"),
            ("final", "manifests/frozen_configuration.json"),
            ("final", "manifests/benchmark_manifest.json"),
            ("phase1", "model_config.json"), ("phase2", "model_config.json"),
        )
        return [_provenance(self.roots[phase] / name, phase) for phase, name in candidates
                if (self.roots[phase] / name).is_file()]

    def finalize(self):
        path = self.output / "figure_manifest.json"
        path.write_text(json.dumps(self.manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        return self.paths


def _provenance(path, phase):
    try:
        name = path.relative_to(ROOT).as_posix()
    except ValueError:
        name = path.as_posix()
    return {"stage": phase, "file": name}


def pretty(name):
    return NAMES.get(str(name), str(name).replace("_", " ").strip().capitalize())


def _color(key, index):
    return METHOD_COLORS.get(key, PALETTE[index % len(PALETTE)])


def _panels(rows, cols, *, maps=(), size=None):
    fig = plt.figure(figsize=size or (7.35, rows * 2.85), layout="constrained")
    grid = fig.add_gridspec(rows, cols)
    axes = []
    for i in range(rows * cols):
        ax = fig.add_subplot(grid[i // cols, i % cols], projection=GEO if i in maps else None)
        _panel(ax, i)
        axes.append(ax)
    return fig, axes


def _panel(ax, index):
    ax.text(.012, .988, f"({chr(97 + index)})", transform=ax.transAxes, va="top", ha="left",
            fontsize=8, color=INK, weight="bold", zorder=15,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .88, "pad": 1.1})


def _missing(ax, message="No saved records for this panel"):
    ax.set_axis_off()
    ax.text(.5, .5, message, transform=ax.transAxes, color=MUTED, ha="center", va="center",
            wrap=True, fontsize=8)


def _chart(ax, title, x=None, y=None):
    ax.set_title(title, pad=7)
    if x:
        ax.set_xlabel(x)
    if y:
        ax.set_ylabel(y)
    ax.grid(axis="y", color="#dce5ea", lw=.5)
    ax.set_axisbelow(True)


def _coast(ax, title, extent=(65, 76, 8, 22)):
    ax.set_extent(extent, crs=GEO)
    ax.set_facecolor(WATER)
    ax.coastlines("10m", linewidth=.45, color="#3b4d5b")
    x_ticks = [x for x in [66, 70, 74] if min(extent[:2]) <= x <= max(extent[:2])]
    y_ticks = [y for y in [9, 13, 17, 21] if min(extent[2:]) <= y <= max(extent[2:])]
    ax.set_xticks(x_ticks, crs=GEO)
    ax.set_yticks(y_ticks, crs=GEO)
    ax.set_xticklabels([f"{x}°E" for x in x_ticks])
    ax.set_yticklabels([f"{y}°N" for y in y_ticks])
    ax.tick_params(length=2)
    ax.set_title(title, pad=6)


def _raster(ax, cells, values, title, unit=None, *, cmap="viridis", low=0, high=None,
            norm=None, outlines=False, extent=(65, 76, 8, 22), transform=None, ticks=None):
    _coast(ax, title, extent)
    values = np.asarray(values, dtype=float)
    layer = np.full((len(LAT) - 1, len(LON) - 1), np.nan)
    layer[cells.grid_row.to_numpy(int), cells.grid_col.to_numpy(int)] = values
    if not np.isfinite(layer).any():
        _missing(ax, "No supported cells")
        return None
    options = {"norm": norm} if norm is not None else {"vmin": low, "vmax": high}
    if transform is not None:
        layer = transform(layer)
    handle = ax.pcolormesh(LON, LAT, layer, cmap=cmap, transform=GEO,
                           edgecolors="#b6c3cb" if outlines else "none",
                           linewidth=.18 if outlines else 0, **options)
    if unit:
        ax.figure.colorbar(handle, ax=ax, pad=.026, shrink=.68, label=unit, ticks=ticks)
    return handle


def _month(frame, month=12):
    return frame.loc[frame.month.eq(month)].copy()


def _scale(ax):
    x, y = 65.55, 8.72
    delta = 200 / (111.195 * np.cos(np.deg2rad(y)))
    ax.plot([x, x + delta], [y, y], transform=GEO, color=INK, lw=1.5)
    ax.text(x + delta * .5, y + .19, "200 km", transform=GEO, ha="center", fontsize=7)
    ax.annotate("N", (.91, .87), (.91, .75), xycoords="axes fraction", ha="center",
                arrowprops={"arrowstyle": "-|>", "color": INK, "lw": .8}, color=INK, fontsize=8)


def _arrow(ax, a, b, color=MUTED, **kwargs):
    patch = FancyArrowPatch(a, b, transform=ax.transAxes, arrowstyle="-|>", mutation_scale=8,
                            linewidth=1.0, color=color, **kwargs)
    ax.add_patch(patch)


def _step_box(ax, center, text, color, *, size=(.192, .14), detail=None):
    x, y = center
    w, h = size
    ax.add_patch(Rectangle((x-w/2, y-h/2), w, h, transform=ax.transAxes,
                           facecolor="#f8fbfc", edgecolor="#c5d3dc", linewidth=.7))
    ax.add_patch(Rectangle((x-w/2, y-h/2), .011, h, transform=ax.transAxes, facecolor=color, linewidth=0))
    ax.text(x+.004, y + (.016 if detail else 0), text, transform=ax.transAxes, ha="center",
            va="center", color=INK, weight="bold", fontsize=8)
    if detail:
        ax.text(x+.004, y-.028, detail, transform=ax.transAxes, ha="center", va="center", color=MUTED, fontsize=6.7)


def _architecture():
    fig, ax = plt.subplots(figsize=(7.55, 4.75), layout="constrained")
    ax.set_axis_off()
    stages = ((.17, "MARITIME EVIDENCE", BLUE), (.50, "FLEET OPTIMIZATION", TEAL), (.83, "ROLLING MISSION", ORANGE))
    for x, label, color in stages:
        ax.add_patch(Rectangle((x-.15, .12), .30, .75, transform=ax.transAxes,
                               facecolor="#f3f8fa", edgecolor="#dfe9ed", lw=.6))
        ax.text(x, .93, label, transform=ax.transAxes, ha="center", va="center",
                color=color, weight="bold", fontsize=9)
    groups = (
        (.17, [("Maritime records", "AIS · SAR · vessel encounters"),
               ("Causal spatial products", "SPI · uncertainty · GAT context"),
               ("Service candidates", "DBSCAN · cell footprints · gain")], BLUE),
        (.50, [("Feasible water graph", "Fleet · endurance · deadlines"),
               ("Dual-pheromone ACO", "Priority and information memories"),
               ("Controller and evaluator", "PPO actions · fixed common objective")], TEAL),
        (.83, [("Execute next route segment", "Freeze executed fleet commitments"),
               ("Reveal simulated evidence", "Gaussian posterior update"),
               ("Replan from current state", "Respect revised deadlines and fleet")], ORANGE),
    )
    for x, records, color in groups:
        for j, (title, detail) in enumerate(records):
            y = .73 - .23*j
            _step_box(ax, (x, y), title, color, size=(.265, .133), detail=detail)
            if j < 2:
                _arrow(ax, (x, y-.068), (x, y-.161), color)
    _arrow(ax, (.304, .27), (.364, .27), BLUE)
    _arrow(ax, (.636, .50), (.697, .50), TEAL)
    _arrow(ax, (.83, .192), (.50, .192), ORANGE, connectionstyle="arc3,rad=-.40")
    ax.text(.66, .067, "Updated evidence and available resources", transform=ax.transAxes,
            ha="center", va="center", color=ORANGE, fontsize=7.5)
    return fig


def _study_area(a):
    monthly = a.csv("monthly_spi", "phase1")
    grid = a.csv("annual_spi_baseline", "phase1")
    totals = monthly.groupby("cell_id", as_index=False)[["fishing_hours", "unmatched_sar_count", "encounter_count"]].sum()
    marine = grid.loc[grid.marine_cell].merge(totals, on="cell_id", validate="one_to_one")
    fig, axes = _panels(2, 2, maps=range(4), size=(7.3, 6.3))
    _raster(axes[0], grid, grid.marine_cell, "Arabian Sea study grid",
            cmap=ListedColormap(["#e3ddd0", "#add1dc"]), high=1, outlines=True)
    axes[0].add_patch(Rectangle((65, 8), 11, 14, fill=False, edgecolor=INK, lw=.7, transform=GEO))
    _scale(axes[0])
    inset = axes[0].inset_axes([.06, .66, .42, .29], projection=GEO)
    inset.set_extent([45, 86, -2, 31], crs=GEO)
    inset.set_facecolor("#fbfdfe")
    inset.coastlines("10m", linewidth=.40, color=MUTED)
    inset.add_patch(Rectangle((65, 8), 11, 14, fill=False, edgecolor=ORANGE, lw=.65, transform=GEO))
    for ax, key, name, units in zip(axes[1:], ("fishing_hours", "unmatched_sar_count", "encounter_count"),
                                    ("AIS fishing effort", "Unmatched SAR detections", "Vessel encounters"),
                                    ("log₁₀(1 + hours)", "log₁₀(1 + detections)", "log₁₀(1 + events)")):
        _raster(ax, marine, marine[key], name, units, cmap="cividis", transform=lambda x: np.log10(1+x))
    return fig


def _priority(a):
    grid = a.csv("annual_spi_baseline", "phase1")
    marine = grid.loc[grid.marine_cell]
    monthly = a.csv("monthly_spi", "phase1")
    temporal = a.csv("temporal_persistence", "phase1")
    fig = plt.figure(figsize=(7.45, 5.8), layout="constrained")
    spec = fig.add_gridspec(2, 3)
    axes = [fig.add_subplot(spec[0, i], projection=GEO) for i in range(3)]
    axes += [fig.add_subplot(spec[1, 0], projection=GEO), fig.add_subplot(spec[1, 1:])]
    for i, ax in enumerate(axes):
        _panel(ax, i)
    _raster(axes[0], marine, marine.reproduced_annual_spi, "Annual retrospective", "SPI", high=1)
    for ax, month in zip(axes[1:3], (6, 12)):
        part = _month(monthly, month)
        _raster(ax, part, part.spi, f"{MONTH[month]} causal", "SPI", high=1)
    persistence = _month(temporal)
    _raster(axes[3], persistence, persistence.persistence, "December persistence", "Index", high=1)
    series = monthly.groupby("month").spi
    med = series.median()
    q90 = series.quantile(.90)
    axes[4].plot(med.index, med, "o-", label="Median cell", color=TEAL, ms=3)
    axes[4].plot(q90.index, q90, "o-", label="90th percentile cell", color=ORANGE, ms=3)
    axes[4].fill_between(med.index, med, q90, color=BLUE, alpha=.11)
    axes[4].set_xticks(range(1, 13), MONTH[1:], rotation=25)
    _chart(axes[4], "Monthly distribution of causal SPI", "2022", "Causal SPI")
    axes[4].legend(loc="best", frameon=False)
    return fig


def _uncertainty(a):
    spi = _month(a.csv("monthly_spi", "phase1"))
    information = _month(a.csv("predictive_information", "phase1"))
    uncertain = _month(a.csv("monthly_uncertainty", "phase1"))
    merged = spi.merge(information[["cell_id", "expected_information_gain_nats"]], on="cell_id")
    fig, ax = _panels(2, 2, maps=(0, 1, 2), size=(7.25, 6.2))
    _raster(ax[0], information, information.predictive_variance, "MC predictive variance", "Variance", cmap="magma")
    supported = uncertain[["fishing_record_available", "sar_record_available", "encounters_record_available"]].sum(axis=1)
    _raster(ax[1], uncertain, supported, "Recorded modalities", "Count", cmap="cividis",
            norm=BoundaryNorm([-.5, .5, 1.5, 2.5, 3.5], 256), ticks=[0,1,2,3])
    _raster(ax[2], information, information.expected_information_gain_nats, "Expected information gain", "Nats", cmap="magma")
    x, y = merged.spi, merged.expected_information_gain_nats
    ax[3].scatter(x, y, s=12, alpha=.55, color=BLUE, linewidths=0)
    ax[3].axvline(x.quantile(.8), color=ORANGE, lw=.7, ls="--")
    ax[3].axhline(y.quantile(.8), color=TEAL, lw=.7, ls="--")
    ax[3].text(.96, .95, f"Spearman ρ = {x.corr(y, method='spearman'):.2f}",
               ha="right", va="top", transform=ax[3].transAxes, color=MUTED)
    _chart(ax[3], "Priority–information relationship", "Causal SPI", "Expected information (nats)")
    return fig


def _reconstruction(a):
    metrics = a.csv("comparison", "phase1").query("split == 'test' and target == 'pooled'")
    robustness = a.csv("robustness", "phase1").query("target == 'pooled' and pattern == 'contiguous'")
    reliability = a.csv("uncertainty_reliability", "phase1").query("uncertainty == 'total_standard_deviation'")
    fig, ax = _panels(1, 3, size=(8.1, 3.05))
    for j, (model, label) in enumerate(SPATIAL_NAMES.items()):
        heldout = metrics.loc[metrics.method.eq(model), "rmse"]
        ax[0].errorbar(heldout.mean(), j, xerr=heldout.std() if len(heldout)>1 else None,
                       fmt="o", color=PALETTE[j], capsize=2, ms=4)
        ax[0].scatter(heldout, np.full(len(heldout), j), color=PALETTE[j], s=11, alpha=.38)
        grouped = robustness.loc[robustness.method.eq(model)].groupby("rate").rmse.mean()
        ax[1].plot(grouped.index, grouped, "o-", label=label, color=PALETTE[j], ms=2.5)
    ax[0].set_yticks(range(len(SPATIAL_NAMES)), list(SPATIAL_NAMES.values()))
    ax[0].invert_yaxis()
    _chart(ax[0], "Held-out reconstruction", "RMSE")
    _chart(ax[1], "Contiguous missingness", "Fraction masked", "RMSE")
    ax[1].legend(frameon=False, fontsize=6.4, loc="best")
    for j, (target, group) in enumerate(reliability.groupby("target", sort=True)):
        empirical = group.groupby("quantile").interval90_coverage.mean()
        ax[2].plot(empirical.index, empirical, "o-", color=PALETTE[j], label=pretty(target), ms=3)
    ax[2].axhline(.9, color=MUTED, ls="--", lw=.7)
    _chart(ax[2], "Nominal 90% intervals", "Uncertainty bin", "Empirical coverage")
    ax[2].legend(frameon=False, fontsize=6.5, loc="best")
    return fig


def _tasks(a):
    spi = _month(a.csv("monthly_spi", "phase1"))
    tasks = _month(a.csv("patrol_tasks", "phase1"))
    mapping = _month(a.csv("task_cell_mapping", "phase1"))
    sensitivity = a.csv("task_sensitivity", "phase1")
    fig, ax = _panels(2, 2, maps=(0, 1, 2), size=(7.15, 6.05))
    rows = mapping.loc[mapping.cluster_member].copy()
    rows["kind"] = np.select([rows.priority_candidate & rows.information_candidate, rows.priority_candidate],
                             ["mixed", "priority"], default="information")
    _coast(ax[0], "Candidate cells and DBSCAN membership")
    clusters = rows.merge(tasks[["task_id", "cluster_id", "latitude", "longitude"]], on="task_id", how="left")
    for _, group in clusters.groupby("task_id"):
        color = PALETTE[int(group.cluster_id.iloc[0]) % len(PALETTE)]
        xs, ys = 65.25 + .5*group.grid_col, 8.25 + .5*group.grid_row
        if len(group) > 1:
            for x, y in zip(xs, ys):
                ax[0].plot([x, group.longitude.iloc[0]], [y, group.latitude.iloc[0]], color=color,
                           lw=.35, alpha=.55, transform=GEO)
        ax[0].scatter(xs, ys, s=12, color=color, alpha=.72,
                      marker="s", linewidth=.4, edgecolor="#435462", transform=GEO)
    for kind, color in TASK_COLORS.items():
        part = rows.loc[rows.kind.eq(kind)]
        ax[0].scatter(65.25+.5*part.grid_col, 8.25+.5*part.grid_row, s=4, c=color, marker="o", transform=GEO)
    _coast(ax[1], "Marine task representatives")
    for kind, color in TASK_COLORS.items():
        part = tasks.loc[tasks.task_type.eq(kind)]
        ax[1].scatter(part.longitude, part.latitude, color=color, edgecolor="white",
                      linewidth=.3, s=20, label=kind.capitalize(), transform=GEO)
    ax[1].legend(frameon=False, fontsize=6.6, loc="lower right")
    counts = mapping.loc[mapping.inside_footprint].groupby("cell_id").task_id.nunique()
    _raster(ax[2], spi, spi.cell_id.map(counts).fillna(0), "Modeled service footprints", "Tasks covering cell",
            cmap="cividis")
    eps = sensitivity.loc[sensitivity.parameter.eq("eps_km") | sensitivity.scenario.eq("baseline")]
    groups = eps.groupby("eps_km").task_count
    ax[3].errorbar(groups.mean().index, groups.mean(), yerr=groups.std().fillna(0), fmt="o-",
                   ms=3, color=BLUE, capsize=2)
    _chart(ax[3], "Cluster sensitivity", "DBSCAN radius (km)", "Monthly tasks")
    return fig


def _aco_diagram():
    fig, ax = plt.subplots(figsize=(7.5, 4.05), layout="constrained")
    ax.set_axis_off()
    points = np.array([[.07,.60],[.14,.73],[.20,.62],[.10,.42],[.21,.40]])
    for i, j in [(0, 1), (0, 3), (1, 2), (2, 3), (2, 4), (3, 4)]:
        ax.plot(points[[i,j],0], points[[i,j],1], color="#b1c6d0", lw=1.2, transform=ax.transAxes)
    ax.scatter(*points.T, transform=ax.transAxes, color=[INK, ORANGE, BLUE, TEAL, MAGENTA], s=30, zorder=3)
    ax.text(.135, .29, "Feasible task graph\nCoverage and return slack", ha="center",
            transform=ax.transAxes, color=INK, fontsize=7.6)
    boxes = [
        ((.34,.73), "Priority trail", ORANGE, r"$\tau^P_{ij}$"),
        ((.34,.43), "Information trail", BLUE, r"$\tau^I_{ij}$"),
        ((.59,.59), "Controlled mixing", TEAL, r"$\lambda\tau^P+(1-\lambda)\tau^I$"),
        ((.84,.64), "Construct fleet routes", INK, r"$p_{ij}\propto(\tau^*_{ij})^\alpha\eta_{ij}^{\beta}$"),
        ((.84,.31), "Feasible local search", INK, "Common objective"),
        ((.49,.19), "Separate elites", MAGENTA, "Priority and information edge credit"),
    ]
    for center, title, color, detail in boxes:
        _step_box(ax, center, title, color, size=(.207,.157), detail=detail)
    _arrow(ax,(.444,.72),(.485,.62),ORANGE)
    _arrow(ax,(.444,.46),(.485,.55),BLUE)
    _arrow(ax,(.694,.61),(.735,.64),TEAL)
    _arrow(ax,(.84,.559),(.84,.393),MUTED)
    _arrow(ax,(.736,.28),(.594,.21),MAGENTA)
    _arrow(ax,(.38,.17),(.325,.348),BLUE,connectionstyle="arc3,rad=-.21")
    _arrow(ax,(.393,.245),(.30,.650),ORANGE,connectionstyle="arc3,rad=.24")
    ax.text(.59,.83,"PPO, fixed, or rule-based actions", color=TEAL, ha="center", transform=ax.transAxes, fontsize=7.5)
    _arrow(ax,(.59,.80),(.59,.671),TEAL)
    ax.text(.52,.04,r"$\tau^k\leftarrow \mathrm{clip}\{(1-\rho_k)\tau^k+\Delta\tau^k\},\quad k\in\{P,I\}$",
            color=MUTED, ha="center", transform=ax.transAxes, fontsize=9)
    return fig

def _records(data):
    if isinstance(data, list):
        return pd.DataFrame.from_records(data)
    if isinstance(data, dict):
        for key in ("legs", "records", "routes", "plans"):
            if isinstance(data.get(key), list):
                return pd.DataFrame.from_records(data[key])
    return pd.DataFrame()


def _case(frame, preferred="medium"):
    if "benchmark" not in frame or frame.empty:
        return pd.DataFrame(), None
    part = frame.loc[frame.category.eq(preferred)] if "category" in frame else frame
    if part.empty:
        part = frame
    if "month" in part:
        part = part.loc[part.month.eq(part.month.max())]
    case = sorted(part.benchmark.unique(), key=str)[0]
    return frame.loc[frame.benchmark.eq(case)], case


def _methods(frame, wanted=(), key="algorithm", limit=6):
    if key not in frame:
        return []
    available = list(frame[key].dropna().astype(str).unique())
    return list(dict.fromkeys([x for x in wanted if x in available] + available))[:limit]


def _route_line(ax, path, color, *, arrow=False, style="-", width=1.2, alpha=.9):
    points = np.asarray(path, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 1:
        return None
    ax.plot(*points.T, color=color, lw=width, ls=style, alpha=alpha, transform=GEO, zorder=4)
    if arrow and len(points) > 1:
        k = (len(points)-1)//2
        start, end = points[k], points[k+1]
        if np.linalg.norm(end-start) > .01:
            u, v = start+.32*(end-start), start+.80*(end-start)
            patch = FancyArrowPatch(u, v, transform=GEO._as_mpl_transform(ax), arrowstyle="-|>",
                                    mutation_scale=7, linewidth=.65, color=color, alpha=alpha, zorder=5)
            ax.add_patch(patch)
    return points


def _route_fig(a):
    scores, case = _case(a.csv("static"))
    routes = _records(a.json("routes"))
    spi = a.csv("monthly_spi", "phase1")
    task_rows = a.csv("patrol_tasks", "phase1")
    footprint = a.csv("task_cell_mapping", "phase1")
    nodes = a.csv("graph_nodes", "phase1").set_index("node_index")
    manifest = a.json("manifests/benchmarks")
    fig, axes = _panels(1, 3, maps=range(3), size=(7.45, 3.65))
    if scores.empty or routes.empty or "benchmark" not in routes:
        for ax in axes:
            _missing(ax, "No matched Phase 3 patrol routes saved")
        return fig
    case_routes = routes.loc[routes.benchmark.eq(case)]
    if case_routes.empty:
        for ax in axes:
            _missing(ax, "No geometry saved for the illustrated benchmark")
        return fig
    seed = case_routes.seed.min()
    month = int(scores.month.iloc[0])
    tasks = _month(task_rows, month).set_index("task_id")
    spi = _month(spi, month)
    footprint = _month(footprint, month)
    manifest_tasks = {}
    if isinstance(manifest, dict):
        record = next((x for x in manifest.get("cases", []) if x.get("benchmark") == case), {})
        manifest_tasks = {x["name"]: x for x in record.get("tasks", [])}
    methods = _methods(scores, ("traditional_aco", "tuned_dual", "ppo_dual"), limit=3)
    for ax, method in zip(axes, methods):
        legs = routes.loc[routes.benchmark.eq(case) & routes.algorithm.eq(method) & routes.seed.eq(seed)]
        selected = set(legs.task_id.dropna()) if "task_id" in legs else set()
        if manifest_tasks:
            visited_nodes = sorted({i for name in selected if name in manifest_tasks for i in manifest_tasks[name]["cells"]})
            served_cells = nodes.loc[visited_nodes, "cell_id"]
        else:
            served_cells = footprint.loc[footprint.task_id.isin(selected) & footprint.inside_footprint, "cell_id"]
        measure = scores.loc[scores.algorithm.eq(method) & scores.seed.eq(seed)].iloc[0]
        _raster(ax, spi, spi.spi, pretty(method), cmap="Blues", high=max(.05, spi.spi.quantile(.97)))
        covered = spi.loc[spi.cell_id.isin(served_cells)]
        ax.scatter(covered.longitude, covered.latitude, s=16, c=TEAL, alpha=.28, marker="s",
                   linewidths=0, transform=GEO, zorder=2)
        if manifest_tasks:
            remaining = nodes.loc[[t["node"] for name, t in manifest_tasks.items() if name not in selected]]
            ax.scatter(remaining.longitude, remaining.latitude, s=9, marker="o", facecolor="none",
                       edgecolor="#52616c", linewidth=.36, alpha=.75, transform=GEO, zorder=3)
        for vessel, path in legs.groupby("vessel", sort=True):
            color = PALETTE[int(vessel) % len(PALETTE)]
            first, terminal, numbered = None, None, 0
            for _, leg in path.iterrows():
                points = _route_line(ax, leg.path_lonlat, color, arrow=True)
                if points is None:
                    continue
                first = points[0] if first is None else first
                terminal = points[-1]
                if "task" in leg and pd.notna(leg.task):
                    numbered += 1
                    task_id = leg.get("task_id")
                    task_type = (manifest_tasks[task_id]["category"] if task_id in manifest_tasks else
                                 tasks.at[task_id, "task_type"] if task_id in tasks.index else None)
                    marker = "*" if task_type == "priority" else "D" if task_type == "information" else "o"
                    ax.scatter(*terminal, marker=marker, s=16 if marker == "*" else 9, color=color,
                               edgecolor="white", linewidth=.25, transform=GEO, zorder=5)
                    ax.text(terminal[0]+.12, terminal[1]+.10, str(numbered), fontsize=5.8, color=INK,
                            transform=GEO, zorder=6)
            if first is not None:
                ax.scatter(*first, marker="s", s=16, c="white", edgecolor=color, lw=.8, transform=GEO, zorder=7)
                ax.scatter(*terminal, marker="x", s=13, color=color, lw=.65, transform=GEO, zorder=7)
        ax.text(.04, .033, f"{measure.distance_km:,.0f} km   ·   J = {measure.objective:.3f}", transform=ax.transAxes,
                ha="left", va="bottom", color=INK, fontsize=7,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .88, "pad": 1.6})
    for ax in axes[len(methods):]:
        _missing(ax)
    fig.suptitle(f"{case}  ·  {MONTH[month]}  ·  seed {seed}", color=INK, fontsize=9)
    if manifest_tasks:
        handles = [Line2D([], [], marker=m, color=INK, ls="", ms=3.5, label=label,
                          markerfacecolor="none" if label == "Unvisited" else INK)
                   for m, label in (("*","Priority"), ("D","Information"), ("o","Mixed"), ("o","Unvisited"))]
        fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, fontsize=6.4)
    return fig


def _mean_ci(matrix, seed=59):
    """Percentile interval for resampled instance means, conditional on the case library."""
    values = np.asarray(matrix, dtype=float)
    estimate = np.nanmean(values, axis=0)
    if len(values) < 2:
        return estimate, None, None
    rng = np.random.default_rng(seed)
    blocks = rng.integers(0, len(values), size=(800, len(values)))
    sample = np.nanmean(values[blocks], axis=1)
    low, high = np.nanquantile(sample, [.025, .975], axis=0)
    return estimate, low, high


def _anytime(a):
    rows = a.csv("anytime")
    fig, axes = _panels(1, 3, size=(8.25, 3.1))
    if rows.empty or "category" not in rows:
        for ax in axes:
            _missing(ax, "No final anytime trace")
        return fig
    categories = [x for x in ("small", "medium", "large") if x in rows.category.unique()]
    categories = (categories + [x for x in rows.category.unique() if x not in categories])[:3]
    repeated = rows.loc[~rows.algorithm.astype(str).str.startswith("greedy")]
    methods = _methods(repeated, ("traditional_aco", "aligned_apb", "single_multi", "tuned_dual", "ppo_dual"), limit=5)
    value = "best_common" if "best_common" in rows else "objective"
    evaluation = "actual_evaluations" if "actual_evaluations" in rows else "evaluations"
    for ax, category in zip(axes, categories):
        part = rows.loc[rows.category.eq(category) & rows.algorithm.isin(methods)].dropna(subset=[value, evaluation])
        grouped = part.groupby(["benchmark", "algorithm", "seed"], sort=False)
        if part.empty:
            _missing(ax)
            continue
        window = grouped[evaluation].agg(["min", "max"])
        low, high = int(window["min"].max()), int(window["max"].min())
        if high < low:
            _missing(ax, "No common evaluation interval")
            continue
        checkpoints = np.unique(np.rint(np.linspace(low, high, 41)).astype(int))
        for j, name in enumerate(methods):
            series = {}
            for (bench, algorithm, _), trace in grouped:
                if algorithm != name:
                    continue
                x = trace.sort_values(evaluation).drop_duplicates(evaluation, keep="last")
                indices = np.searchsorted(x[evaluation].to_numpy(), checkpoints, side="right")-1
                indices = np.maximum(0, indices)
                series.setdefault(bench, []).append(x[value].to_numpy()[indices])
            if not series:
                continue
            means = np.asarray([np.mean(s, axis=0) for s in series.values()])
            estimate, lower, upper = _mean_ci(means)
            color = _color(name, j)
            ax.step(checkpoints, estimate, where="post", lw=1.2, color=color, label=pretty(name))
            if lower is not None:
                ax.fill_between(checkpoints, lower, upper, step="post", color=color, alpha=.10)
        _chart(ax, f"{pretty(category)} instances", "Objective evaluations", "Best common objective")
    for ax in axes[len(categories):]:
        _missing(ax, "No instances in this complexity band")
    for ax in axes[:len(categories)]:
        if ax.lines:
            ax.legend(frameon=False, fontsize=6.2, loc="best")
            break
    return fig


def _static(a):
    rows = a.csv("static")
    fig, axes = _panels(2, 3, size=(9.3, 6.1))
    if rows.empty:
        for ax in axes:
            _missing(ax, "No final static runs")
        return fig
    fields = [("objective", "Common objective"), ("priority_coverage", "Priority fraction"),
              ("information_coverage", "Information fraction"), ("distance_km", "Travel distance (km)"),
              ("deadline_compliance", "Deadline compliance"), ("runtime_seconds", "Runtime (s)")]
    mean_case = rows.groupby(["benchmark", "algorithm"], as_index=False)[[x for x, _ in fields]].mean()
    order = mean_case.groupby("algorithm").objective.mean().sort_values(ascending=False).index
    for ax, (key, label) in zip(axes, fields):
        for j, name in enumerate(order):
            values = mean_case.loc[mean_case.algorithm.eq(name), key].dropna().to_numpy()
            if not len(values):
                continue
            center, low, high = _mean_ci(values[:,None])
            xerr = np.array([[center[0]-low[0]], [high[0]-center[0]]]) if low is not None else None
            if xerr is not None:
                xerr = np.maximum(0, xerr)
            color = _color(name, j)
            ax.scatter(values, np.full(len(values), j), color=color, alpha=.26, s=10)
            ax.errorbar(center[0], j, xerr=xerr, fmt="o", color=color, capsize=2, ms=3.7)
        ax.set_yticks(range(len(order)), [pretty(x) for x in order] if ax in (axes[0], axes[3]) else [""]*len(order))
        ax.invert_yaxis()
        _chart(ax, label, label)
    return fig


def _exact(a):
    exact = a.csv("exact")
    gaps = a.csv("exact_comparison")
    fig, axes = _panels(2, 2, size=(7.35, 5.05))
    if exact.empty:
        for ax in axes:
            _missing(ax, "No final solver records")
        return fig
    x = np.arange(len(exact))
    # Short layout labels, booklet caption records full benchmark IDs.
    labels = exact.benchmark.astype(str).tolist()
    axes[0].scatter(x, exact.objective, color=BLUE, marker="o", label="HiGHS incumbent")
    if "upper_bound" in exact:
        axes[0].scatter(x, exact.upper_bound, color=ORANGE, marker="_", label="Upper bound")
    for j, row in enumerate(exact.itertuples()):
        if np.isfinite(row.objective) and np.isfinite(row.upper_bound):
            axes[0].plot([j,j], [row.objective,row.upper_bound], color="#8594a0", lw=.7, zorder=1)
    _chart(axes[0], "Solver incumbents and bounds", None, "Common objective")
    axes[0].legend(frameon=False, fontsize=6.6)
    methods = _methods(gaps, ("traditional_aco", "adapted_apb", "aligned_apb", "single_multi", "tuned_dual", "ppo_dual"), limit=6)
    index = {name: j for j, name in enumerate(exact.benchmark)}
    for j, name in enumerate(methods):
        part = gaps.loc[gaps.algorithm.eq(name)]
        xp = part.benchmark.map(index).astype(float) + (j-(len(methods)-1)/2) * .075
        color = _color(name, j)
        for ax, column in [(axes[1], "absolute_gap"), (axes[2], "certified_gap_percent")]:
            if column in part:
                ax.scatter(xp, part[column], label=pretty(name), color=color, s=14)
        if "bound_gap_percent" in part:
            current = part.bound_gap_percent.notna()
            axes[2].scatter(xp[current], part.bound_gap_percent[current], marker="x", color=color, s=19)
    _chart(axes[1], "Absolute difference from solver reference", None, "Objective units")
    if methods:
        axes[1].legend(frameon=False, fontsize=6, ncol=2, loc="best")
    _chart(axes[2], "Certified gaps and time-limited bounds", None, "Relative gap (%)")
    axes[2].text(.98,.96,"● certified  × bound-based",ha="right",va="top",transform=axes[2].transAxes,color=MUTED,fontsize=6.7)
    axes[3].scatter(x, exact.runtime_seconds, color=INK, marker="o", label="HiGHS")
    if not gaps.empty and "runtime_seconds" in gaps:
        heuristic = gaps.groupby("benchmark").runtime_seconds.median()
        axes[3].scatter(x, exact.benchmark.map(heuristic), color=TEAL, marker="x", label="Median heuristic")
    if (exact.runtime_seconds>0).all():
        axes[3].set_yscale("log")
    _chart(axes[3], "Measured solver runtime", None, "Seconds")
    axes[3].legend(frameon=False, fontsize=6.5)
    for ax in axes:
        ax.set_xticks(x, labels, rotation=32, ha="right")
    return fig


def _pareto(a):
    rows = a.csv("pareto")
    geom = _records(a.json("routes/pareto"))
    fig, axes = _panels(2, 3, maps=(3,4), size=(8.25, 6.15))
    if rows.empty:
        for ax in axes:
            _missing(ax, "No final objective-weight sweep")
        return fig
    epsilon = rows.loc[rows.priority_share.isna()].copy()
    rows = rows.loc[rows.priority_share.notna()].copy()
    if rows.empty:
        for ax in axes:
            _missing(ax, "No saved empirical objective-weight sweep")
        return fig
    cases = sorted(rows.benchmark.unique()) if "benchmark" in rows else []
    rows = rows.loc[rows.benchmark.eq(cases[-1])] if cases else rows
    frontier = rows.nondominated.fillna(False).astype(bool) if "nondominated" in rows else np.zeros(len(rows), bool)
    fields = [("priority_coverage", "information_coverage", "Priority fraction", "Information fraction"),
              ("distance_km", "priority_coverage", "Travel distance (km)", "Priority fraction"),
              ("distance_km", "information_coverage", "Travel distance (km)", "Information fraction")]
    for ax, (x, y, xlabel, ylabel) in zip(axes[:3], fields):
        dots = ax.scatter(rows[x], rows[y], c=rows.priority_share, cmap="viridis", vmin=0,
                          vmax=1, alpha=.64, s=23, linewidth=.25, edgecolor=INK)
        ax.scatter(rows.loc[frontier,x], rows.loc[frontier,y], edgecolor=INK, facecolor="none",
                   s=58, linewidths=.75, label="Empirical nondominated")
        _chart(ax, "Weight sweep", xlabel, ylabel)
    axes[0].legend(loc="best", frameon=False, fontsize=6.3)
    fig.colorbar(dots, ax=axes[:3], location="bottom", shrink=.44, pad=.13, label="Priority share in reward weights")
    if {"priority_share", "algorithm", "benchmark", "vessel", "path_lonlat"} <= set(geom) and cases:
        part = geom.loc[geom.benchmark.eq(cases[-1])]
        tuned = part.loc[part.algorithm.eq("tuned_dual")]
        if not tuned.empty:
            part = tuned
        for ax, share in zip(axes[3:5], [part.priority_share.min(),part.priority_share.max()]):
            group = part.loc[part.priority_share.eq(share)]
            _coast(ax, f"Priority weight share {share:.0%}")
            for vessel, legs in group.groupby("vessel", sort=True):
                color = PALETTE[int(vessel)%len(PALETTE)]
                for path in legs.path_lonlat:
                    _route_line(ax,path,color,arrow=True)
    else:
        for ax in axes[3:5]:
            _missing(ax, "No archived weight-sweep route")
    ax = axes[5]
    if not epsilon.empty and "epsilon_nats" in epsilon:
        series = epsilon.dropna(subset=["epsilon_nats","priority_coverage"]).sort_values("epsilon_nats")
        certified = series.proven_optimal.eq(True)
        ax.scatter(series.loc[certified,"epsilon_nats"],series.loc[certified,"priority_coverage"],
                   label="Certified ε objective",color=TEAL)
        ax.scatter(series.loc[~certified,"epsilon_nats"],series.loc[~certified,"priority_coverage"],
                   label="Time-limited incumbent",marker="x",color=ORANGE)
        _chart(ax, "Small-case ε constraints", "Minimum information (nats)", "Priority fraction")
        ax.legend(loc="best",frameon=False,fontsize=6.2)
    else:
        _missing(ax,"No saved ε-constraint solve")
    if cases:
        fig.suptitle(f"Benchmark {cases[-1]}", fontsize=9)
    return fig


def _pheromones(a):
    rows = a.csv("pheromone_diagnostics")
    fig, axes = _panels(2, 3, size=(8.05, 5.45))
    if rows.empty:
        for ax in axes:
            _missing(ax, "No final pheromone diagnostics")
        return fig
    scores, case = _case(rows)
    methods = _methods(scores, ("ppo_dual", "tuned_dual", "fixed_dual"), limit=1)
    if not methods:
        for ax in axes:
            _missing(ax)
        return fig
    method = methods[0]
    part = scores.loc[scores.algorithm.eq(method)]
    seed = part.seed.min()
    part = part.loc[part.seed.eq(seed)].sort_values("iteration")
    file = a.source(f"pheromones/{case}-{method}-{seed}.npz")
    priority = information = iterations = None
    if file.is_file():
        with np.load(file) as z:
            if {"priority", "information", "iterations"} <= set(z.files):
                priority, information, iterations = z["priority"], z["information"], z["iterations"]
    if priority is not None and len(priority):
        mask = (priority[0] > 0) & (information[0] > 0)
        max_value = max(float(np.max(priority)), float(np.max(information)), 1e-6)
        final_delta = priority[-1] - information[-1]
        delta_max = max(float(np.max(np.abs(final_delta))), 1e-6)
        options = (("Priority memory", priority[-1], "magma", 0, max_value),
                   ("Information memory", information[-1], "magma", 0, max_value),
                   ("Priority minus information", final_delta, "RdBu_r", -delta_max, delta_max))
        heats = []
        for ax, (title, values, cmap, low, high) in zip(axes[:3], options):
            heats.append(ax.imshow(np.ma.masked_where(~mask, values), cmap=cmap, vmin=low, vmax=high,
                                   interpolation="nearest", aspect="equal"))
            ax.set_title(title)
            ax.set(xlabel="Destination arc index", ylabel="Origin arc index")
        fig.colorbar(heats[1], ax=axes[:2],
                     shrink=.70, location="bottom", label="Pheromone intensity")
        fig.colorbar(heats[2], ax=axes[2], shrink=.86, location="bottom", label="Difference")
        if mask.any():
            i, j = np.unravel_index(np.argmax(np.where(mask, np.abs(final_delta), -1)), mask.shape)
            axes[5].plot(iterations, priority[:,i,j], label="Priority", color=ORANGE, lw=1.3)
            axes[5].plot(iterations, information[:,i,j], label="Information", color=BLUE, lw=1.3)
            axes[5].legend(frameon=False, fontsize=6.6)
            _chart(axes[5], f"Strongest divergent arc {i} → {j}", "Iteration", "Pheromone intensity")
        else:
            _missing(axes[5], "No overlapping active arcs in saved memories")
    else:
        for ax in (*axes[:3], axes[5]):
            _missing(ax, "No dual-memory snapshot for this run")
    for key, label, color in [("divergence", "Memory divergence", BLUE), ("solution_diversity", "Distinct routes", MAGENTA)]:
        if key in part:
            axes[3].plot(part.iteration, part[key], label=label, color=color)
    for key, label, color in [("ratio_p", "Priority", ORANGE), ("ratio_i", "Information", BLUE)]:
        if key in part:
            axes[4].plot(part.iteration, part[key], label=label, color=color)
    _chart(axes[3], "Memory and route diversity", "Iteration", "Normalized index")
    _chart(axes[4], "Deposit relative to evaporation", "Iteration", "Reinforcement ratio")
    for ax in axes[3:5]:
        if ax.lines:
            ax.legend(frameon=False, fontsize=6.3)
    fig.suptitle(f"{case}  ·  {pretty(method)}  ·  seed {seed}", fontsize=9, color=INK)
    return fig


def _ppo(a):
    training = a.csv("ppo_training")
    validation = a.csv("ppo_validation")
    traces = a.csv("pheromone_diagnostics")
    static = a.csv("static")
    fig, axes = _panels(2, 2, size=(7.45, 5.3))
    for j, (variant, part) in enumerate(training.groupby("variant") if {"variant","seed","step","reward"} <= set(training) else []):
        smoothed = [x.sort_values("step").set_index("step").reward.rolling(32,min_periods=1).mean()
                    for _, x in part.groupby("seed")]
        average = pd.concat(smoothed,axis=1).mean(axis=1)
        axes[0].plot(average.index, average, color=PALETTE[j], label=pretty(variant))
    _chart(axes[0], "Policy training reward", "Environment transitions", "32-transition mean")
    if axes[0].lines:
        axes[0].legend(frameon=False, fontsize=6.4)
    else:
        _missing(axes[0], "No new policy training log")
    if {"variant","step","objective"} <= set(validation):
        for j, (variant, part) in enumerate(validation.groupby("variant", sort=True)):
            agg = part.groupby("step").objective.agg(["mean","std"])
            axes[1].plot(agg.index, agg["mean"], "o-", color=PALETTE[j], label=pretty(variant), ms=3)
            sd = agg["std"].fillna(0)
            axes[1].fill_between(agg.index,agg["mean"]-sd,agg["mean"]+sd,color=PALETTE[j],alpha=.12)
    _chart(axes[1], "Controller validation", "Environment transitions", "Mean objective")
    if axes[1].lines:
        axes[1].legend(frameon=False, fontsize=6.3)
    else:
        _missing(axes[1], "No chronological policy validation results")
    if not traces.empty and "algorithm" in traces:
        filtered = traces.loc[traces.algorithm.astype(str).str.startswith("ppo_")]
        part, case = _case(filtered)
        if not part.empty:
            names = _methods(part, ("ppo_dual",), limit=1)
            part = part.loc[part.algorithm.eq(names[0]) & part.seed.eq(part.seed.min())].sort_values("iteration")
            actions = [("mixing","Priority mixing", TEAL), ("priority_evaporation","Priority evaporation", ORANGE),
                       ("information_evaporation","Information evaporation", BLUE)]
            for key, label, color in actions:
                if key in part:
                    axes[2].step(part.iteration,part[key],where="post",label=label,color=color)
            _chart(axes[2], f"Held-out actions · {case}", "ACO iteration", "Bounded parameter value")
            if axes[2].lines:
                axes[2].legend(frameon=False, fontsize=6.3)
    if not axes[2].lines:
        _missing(axes[2], "No held-out PPO action trace")
    if not static.empty:
        relevant = _methods(static, ("tuned_dual", "rule_dual", "random_dual", "ppo_dual", "ppo_no_gat", "ppo_neighbors"), limit=6)
        for j, variant in enumerate(relevant):
            x = static.loc[static.algorithm.eq(variant)].groupby("benchmark").objective.mean()
            axes[3].scatter(x, np.full(len(x),j), s=15, alpha=.55, color=_color(variant,j))
            axes[3].plot(x.mean(),j,marker="D", ms=3.9,color=INK)
        axes[3].set_yticks(range(len(relevant)), [pretty(n) for n in relevant])
        axes[3].invert_yaxis()
        _chart(axes[3], "Held-out controller comparison", "Common objective")
    else:
        _missing(axes[3], "No held-out controller comparison")
    return fig

def _ablation(a):
    statistics = a.csv("statistics")
    ablation = a.csv("ablation")
    fig, axes = _panels(1, 2, size=(8.0, 4.2))
    tests = {"comparison", "mean_difference", "ci_low", "ci_high", "p_holm", "effect_size"}
    if tests <= set(statistics):
        stats = statistics.dropna(subset=["mean_difference"]).head(10).reset_index(drop=True)
    else:
        stats = pd.DataFrame()
    if not stats.empty:
        for j, row in enumerate(stats.itertuples()):
            error = None
            if np.isfinite(row.ci_low) and np.isfinite(row.ci_high):
                error = [[max(0.,row.mean_difference-row.ci_low)], [max(0.,row.ci_high-row.mean_difference)]]
            axes[0].errorbar(row.mean_difference, j, xerr=error, fmt="o", color=BLUE, capsize=2, ms=3.8)
            extra = f"p={row.p_holm:.3g}" if np.isfinite(row.p_holm) else "p unavailable"
            if np.isfinite(row.effect_size):
                extra += f"   ES={row.effect_size:.2f}"
            axes[0].text(.989,j-.17,extra, transform=axes[0].get_yaxis_transform(),
                         ha="right",color=MUTED,fontsize=6.3,
                         bbox={"facecolor":"white","edgecolor":"none","pad":.3,"alpha":.75})
        axes[0].axvline(0,color=MUTED,lw=.7,ls="--")
        axes[0].set_yticks(range(len(stats)), [pretty(x) for x in stats.comparison])
        axes[0].invert_yaxis()
        _chart(axes[0], "Paired method comparisons", "Objective difference")
    else:
        _missing(axes[0], "No complete paired statistical comparison")
    fields = {"factor", "level", "benchmark", "seed", "objective"}
    if fields <= set(ablation) and not ablation.empty:
        # A factor-level marker shows actual numerical results; points are per-case means.
        levels = {}
        for (factor, level), part in ablation.groupby(["factor", "level"], sort=True):
            levels[(factor,str(level))] = part.groupby("benchmark").objective.mean().to_numpy()
        for j, ((factor, level), values) in enumerate(levels.items()):
            center, low, high = _mean_ci(values[:,None])
            xerr = None if low is None else np.maximum(0, [[center[0]-low[0]], [high[0]-center[0]]])
            color = PALETTE[list(dict.fromkeys(f for f,l in levels)).index(factor) % len(PALETTE)]
            axes[1].scatter(values,np.full(len(values),j),s=13,color=color,alpha=.3)
            axes[1].errorbar(center[0],j,xerr=xerr,fmt="o",color=color,ms=3.8,capsize=2)
        axes[1].set_yticks(range(len(levels)), [f"{pretty(f)} · {pretty(l)}" for f,l in levels])
        axes[1].invert_yaxis()
        _chart(axes[1], "Controlled mechanism interventions", "Common objective")
    else:
        _missing(axes[1], "No final controlled ablations")
    return fig


def _sensitivity(a):
    rows = a.csv("static")
    scenarios = a.csv("benchmarks")
    details = a.csv("sensitivity")
    fig, axes = _panels(3, 3, size=(8.5, 7.15))
    if not rows.empty and "reachable" in scenarios:
        paired = rows.merge(scenarios[["benchmark","reachable"]].drop_duplicates("benchmark"), on="benchmark", how="inner")
        names = _methods(paired, ("single_multi","tuned_dual","rule_dual","ppo_dual"), limit=4)
        agg = paired.groupby(["algorithm","benchmark","reachable"],as_index=False)[["objective","runtime_seconds"]].mean()
        for j, name in enumerate(names):
            part = agg.loc[agg.algorithm.eq(name)].sort_values("reachable")
            for ax, key in zip(axes[:2], ("objective","runtime_seconds")):
                ax.scatter(part.reachable, part[key], label=pretty(name), color=_color(name,j), s=17, alpha=.8)
        _chart(axes[0], "Objective by effective instance size", "Reachable tasks", "Common objective")
        _chart(axes[1], "Runtime by effective instance size", "Reachable tasks", "Runtime (s)")
        if axes[0].collections:
            axes[0].legend(frameon=False, fontsize=6)
    else:
        for ax in axes[:2]:
            _missing(ax,"No scalability experiment records")
    remaining = axes[2:]
    if details.empty or not {"factor","level","objective"} <= set(details):
        for ax in remaining:
            _missing(ax,"No recorded sensitivity treatments")
    else:
        fields = list(details.factor.unique())
        semantic = {
            "endurance": ("endurance","fleet","speed","resources"),
            "observation": ("observation","noise","uncertainty"),
            "missingness": ("missing","conflict"),
            "deadline": ("deadline","service","urgency"),
        }
        panels = []
        for tokens in semantic.values():
            f = next((name for name in fields if name not in panels and any(t in str(name).lower() for t in tokens)), None)
            if f is not None:
                panels.append(f)
        panels += [x for x in fields if x not in panels]
        for ax, factor in zip(remaining, panels):
            subset = details.loc[details.factor.eq(factor)]
            for j, (name, group) in enumerate(subset.groupby("algorithm",sort=False) if "algorithm" in subset else [("Sensitivity",subset)]):
                levels = group.groupby("level").objective.mean()
                x = pd.to_numeric(pd.Index(levels.index), errors="coerce")
                if np.isfinite(x).all():
                    order = np.argsort(x)
                    ax.plot(x[order], levels.iloc[order], "o-", color=_color(name,j), label=pretty(name), ms=3)
                else:
                    ax.plot(levels.index.astype(str),levels,"o-", color=_color(name,j),label=pretty(name),ms=3)
                    ax.tick_params(axis="x", rotation=22)
            _chart(ax, pretty(factor), "Scenario setting", "Common objective")
            if j:
                ax.legend(frameon=False, fontsize=6)
        for ax in remaining[len(panels):]:
            _missing(ax,"No additional sensitivity factor")
    return fig


def _dynamic_maps(a):
    plans = _records(a.json("dynamic_plans"))
    execution = _records(a.json("executed_routes"))
    events = _records(a.json("dynamic_events"))
    updates = a.csv("observation_updates")
    spi = a.csv("monthly_spi", "phase1")
    prior = a.csv("predictive_information", "phase1")
    graph = a.csv("graph_nodes", "phase1").set_index("node_index")
    fig, axes = _panels(1, 3, maps=range(3), size=(7.75, 3.7))
    if plans.empty or not {"scenario","strategy","seed","epoch","month","path_lonlat"} <= set(plans):
        for ax in axes:
            _missing(ax,"No final simulation geometry")
        return fig
    part = plans.loc[plans.strategy.eq("adaptive")]
    if part.empty:
        part = plans
    emerging = part.loc[part.scenario.eq("emerging_priority")]
    if not emerging.empty:
        part = emerging
    ppo = part.loc[part.algorithm.eq("ppo_dual")] if "algorithm" in part else pd.DataFrame()
    if not ppo.empty:
        part = ppo
    selected = part.sort_values(["scenario","seed","epoch"]).iloc[0]
    criteria = [k for k in ("scenario","strategy","seed","month","algorithm","benchmark","study") if k in selected]

    def subset(frame):
        for key in criteria:
            if key in frame and pd.notna(selected[key]):
                frame = frame.loc[frame[key].eq(selected[key])]
        return frame

    epoch = subset(plans).sort_values("epoch")
    t0 = epoch.iloc[0]
    later = epoch.loc[epoch.epoch.gt(t0.epoch)]
    occurred = subset(events)
    if not occurred.empty:
        after_event = later.loc[later.epoch.ge(occurred.epoch.min())]
        if not after_event.empty:
            later = after_event
    t1 = later.iloc[0] if len(later) else None
    month = int(selected.month)
    cells = _month(spi,month)
    gain = _month(prior,month)
    actual = subset(execution)
    observed = subset(updates)
    home = .97
    _raster(axes[0],cells,cells.spi,"Initial plan and causal SPI",cmap="Blues",high=max(.05,cells.spi.quantile(home)))
    _raster(axes[1],gain,gain.expected_information_gain_nats,
            f"Replan at epoch {t1.epoch}" if t1 is not None else "No later plan recorded",
            cmap="cividis",high=gain.expected_information_gain_nats.quantile(home))
    _coast(axes[2],"Executed routes and reveals")
    for ax, record in zip(axes[:2],(t0,t1)):
        if record is None:
            continue
        for vessel, path in enumerate(record.path_lonlat):
            points = _route_line(ax,path,PALETTE[vessel%len(PALETTE)],style="--",arrow=True)
            if points is not None:
                ax.scatter(*points[0],marker="s", color="white",edgecolor=INK,s=15,lw=.6,
                           transform=GEO,zorder=6)
    if not actual.empty and "path_lonlat" in actual:
        for row in actual.itertuples():
            _route_line(axes[2],row.path_lonlat,PALETTE[int(row.vessel)%len(PALETTE)],arrow=False,width=1.3)
            if t1 is not None and row.epoch < t1.epoch:
                _route_line(axes[1],row.path_lonlat,PALETTE[int(row.vessel)%len(PALETTE)],width=.8,alpha=.55)
    if "cell_id" in observed:
        fitted = cells.merge(observed.groupby("cell_id",as_index=False)[["prior_variance","posterior_variance"]].last(),
                             on="cell_id")
        reduction = fitted.prior_variance-fitted.posterior_variance
        reveal = axes[2].scatter(fitted.longitude,fitted.latitude,marker="s",s=13,c=reduction,cmap="YlGn",
                                 edgecolors=TEAL,linewidth=.27,transform=GEO,zorder=3,label="Revealed cell")
        if len(fitted):
            fig.colorbar(reveal,ax=axes[2],shrink=.64,pad=.02,label="Variance reduction")
    if "affected_cells" in occurred:
        indices = {i for part in occurred.affected_cells if isinstance(part,list) for i in part}
        positions = graph.loc[sorted(indices)]
        if len(positions):
            axes[1].scatter(positions.longitude,positions.latitude,marker="*",color=ORANGE,s=19,
                            transform=GEO,zorder=5,label="Event footprint")
            axes[1].legend(loc="lower right",frameon=False,fontsize=6.2)
    keys = [Line2D([],[],color=INK,lw=1.15,ls="--",label="Planned"),
            Line2D([],[],color=INK,lw=1.15,label="Executed"),
            Line2D([],[],marker="s",ls="",color=TEAL,label="Reveal",ms=4)]
    axes[2].legend(handles=keys,loc="lower right",frameon=False,fontsize=6.3)
    fig.suptitle(f"{pretty(selected.scenario)}  ·  {MONTH[month]}  ·  seed {selected.seed}",fontsize=9,color=INK)
    return fig


def _dynamic_outcomes(a):
    totals = a.csv("dynamic")
    traces = a.csv("mission_trajectories")
    fig, axes = _panels(2,3,size=(9.0,5.8))
    if totals.empty:
        for ax in axes:
            _missing(ax,"No final mission results")
        return fig
    if "study" in totals:
        totals = totals.loc[totals.study.eq("replanning")]
    if "study" in traces:
        traces = traces.loc[traces.study.eq("replanning")]
    for method in ("ppo_dual","tuned_dual","fixed_dual"):
        if "algorithm" in totals and totals.algorithm.eq(method).any():
            totals = totals.loc[totals.algorithm.eq(method)]
            if "algorithm" in traces:
                traces = traces.loc[traces.algorithm.eq(method)]
            break
    scenario = "emerging_priority"
    if scenario not in set(totals.scenario):
        scenario = totals.scenario.iloc[0]
    if not traces.empty:
        focused = traces.loc[traces.scenario.eq(scenario)]
        for j,(strategy, part) in enumerate(focused.groupby("strategy",sort=True)):
            means = part.groupby("epoch").cumulative_mission_reward.agg(["mean","std"])
            color = _color(strategy,j)
            axes[0].plot(means.index,means["mean"],"o-",label=pretty(strategy),color=color,ms=2.8)
            sd = means["std"].fillna(0)
            axes[0].fill_between(means.index,means["mean"]-sd,means["mean"]+sd,color=color,alpha=.14)
        _chart(axes[0], f"Cumulative reward · {pretty(scenario)}","Decision epoch","Mission reward")
        if axes[0].lines:
            axes[0].legend(frameon=False,fontsize=6.1)
    else:
        _missing(axes[0],"No recorded mission trajectories")
    scenarios = list(totals.scenario.drop_duplicates())
    strategies = list(totals.strategy.drop_duplicates())
    positions = np.arange(len(scenarios))
    conditions = [
        ("cumulative_mission_reward","Final mission reward","Objective units"),
        ("information_nats","Modeled information acquired","Nats"),
        ("modeled_variance_reduction","Modeled posterior change","Variance reduction"),
        ("deadline_compliance","Priority deadline compliance","Fraction"),
        ("mean_replanning_latency_seconds","Replanning latency","Seconds"),
    ]
    for ax,(metric,title,unit) in zip(axes[1:],conditions):
        if metric not in totals:
            _missing(ax,"Metric unavailable for this profile")
            continue
        for j, strategy in enumerate(strategies):
            case = totals.loc[totals.strategy.eq(strategy)].groupby("scenario")[metric].agg(["mean","std"]).reindex(scenarios)
            shift = (j-(len(strategies)-1)/2)*.20
            ax.errorbar(case["mean"],positions+shift,xerr=case["std"].fillna(0),fmt="o",
                        color=_color(strategy,j),label=pretty(strategy),capsize=1.6,ms=3.1)
        ax.set_yticks(positions,[pretty(s) for s in scenarios] if ax in (axes[1],axes[3]) else [""]*len(scenarios),
                      fontsize=6.5)
        ax.invert_yaxis()
        _chart(ax,title,unit)
        if ax is axes[1]:
            ax.legend(frameon=False,fontsize=6.3)
    return fig


def _supp_difficulty(a):
    trials = a.csv("benchmarks")
    fig, axes = _panels(1, 3, size=(8.05,2.9))
    if trials.empty:
        for ax in axes:
            _missing(ax,"No benchmark manifest")
        return fig
    for j,(category,part) in enumerate(trials.groupby("category")):
        for ax,x,y in zip(axes,("tasks","reachable","conflict"),("reachable","arcs","overlap")):
            if {x,y} <= set(part):
                ax.scatter(part[x],part[y],label=pretty(category),color=PALETTE[j],s=17)
    _chart(axes[0],"Raw and reachable counts","Total tasks","Individually reachable")
    _chart(axes[1],"Feasible transition structure","Individually reachable","Feasible arcs")
    _chart(axes[2],"Reward conflict and overlap","Priority–information conflict","Footprint overlap")
    if axes[0].collections:
        axes[0].legend(frameon=False,fontsize=6.4)
    return fig


def _supp_ppo(a):
    losses = a.csv("ppo_losses")
    traces = a.csv("pheromone_diagnostics")
    fig, axes = _panels(2,3,size=(8.4,5.2))
    fields = [("actor_loss","Actor loss"),("critic_loss","Critic loss"),("entropy","Entropy"),
              ("approx_kl","Approximate KL"),("explained_variance","Explained variance")]
    for ax, (key, title) in zip(axes,fields):
        if losses.empty or key not in losses:
            _missing(ax,"No recorded loss values")
            continue
        for j,(variant,data) in enumerate(losses.groupby("variant")):
            grouped = data.groupby("step")[key].mean()
            ax.plot(grouped.index,grouped,color=PALETTE[j],label=pretty(variant))
        _chart(ax,title,"Environment transitions",title)
    if axes[0].lines:
        axes[0].legend(frameon=False,fontsize=6.2)
    ax = axes[-1]
    if traces.empty or "category" not in traces or "mixing" not in traces:
        _missing(ax,"No recorded controller actions")
    else:
        actions = traces.loc[traces.algorithm.eq("ppo_dual"),["category","mixing"]].dropna()
        sets = list(actions.groupby("category").mixing)
        if sets:
            ax.boxplot([x.to_numpy() for _,x in sets], tick_labels=[pretty(k) for k,_ in sets],
                       showfliers=False)
            _chart(ax,"PPO mixing distributions","Instance category","Priority trail weight")
        else:
            _missing(ax,"No PPO action variation recorded")
    return fig


def _supp_pheromones(a):
    traces = a.csv("pheromone_diagnostics")
    fig, axes = _panels(1,3,size=(8.15,3))
    metrics = (
        (("min_bound_fraction_p","min_bound_fraction_i","bound_min_p","bound_min_i","at_min_p","at_min_i",
          "priority_min_fraction","information_min_fraction","min_frac_p","min_frac_i"),"Trail mass at lower bound"),
        (("max_bound_fraction_p","max_bound_fraction_i","bound_max_p","bound_max_i","at_max_p","at_max_i",
          "priority_max_fraction","information_max_fraction","max_frac_p","max_frac_i"),"Trail mass at upper bound"),
        (("transition_entropy","stagnation"),"Search diagnostics"),
    )
    for ax,(names,title) in zip(axes,metrics):
        keys = [key for key in names if key in traces]
        if not keys:
            _missing(ax,"No saved "+title.lower())
            continue
        for j,key in enumerate(keys):
            values = traces.groupby("iteration")[key].mean()
            ax.plot(values.index,values,label=pretty(key),color=PALETTE[j])
        _chart(ax,title,"Iteration","Mean across recorded traces")
        ax.legend(frameon=False,fontsize=6.3)
    return fig


def _supp_source_sensitivity(a):
    fig, axes = plt.subplots(1,3,figsize=(9.7,3.55),layout="constrained")
    source=a.csv("source_ablation")
    if not source.empty:
        means=source.groupby("source_configuration").common_objective.mean().sort_values()
        axes[0].barh([pretty(v) for v in means.index],means,color=PALETTE[0])
        _chart(axes[0],"Source fusion ablation","Common objective","")
    else:
        _missing(axes[0],"No saved source-ablation rows")
    urgent=a.csv("priority_ratio")
    if not urgent.empty:
        values=urgent.groupby("actual_priority_ratio").deadline_compliance.mean()
        axes[1].plot(100*values.index,100*values,marker="o",color=PALETTE[1])
        _chart(axes[1],"High-priority workload","Priority share (%)","On-time priority (%)")
    else:
        _missing(axes[1],"No saved ratio sensitivity")
    ac=a.csv("aco_sensitivity")
    if not ac.empty:
        data=ac.loc[ac.factor.eq("ants")].groupby("level").objective.agg(["mean","std"])
        axes[2].errorbar(data.index,data["mean"],data["std"].fillna(0),fmt="o-",color=PALETTE[2],capsize=3)
        _chart(axes[2],"Matched search budget","Ants per iteration","Common objective")
    else:
        _missing(axes[2],"No saved ACO sensitivity")
    for i,axis in enumerate(axes):
        axis.text(-.1,1.08,f"({chr(97+i)})",transform=axis.transAxes,fontweight="bold")
    return fig


SPECS = (
    (Figure("01_research_architecture","Causal evidence, fleet optimization and mission feedback","RQ1, RQ5",
            "AIS fishing effort, unmatched SAR detections and vessel encounters inform causal monthly spatial intelligence. The optimizer evaluates shared fleet coverage over a water graph. Executed route segments update the simulated observation state and resource budgets before replanning.",svg=True), lambda a: _architecture()),
    (Figure("02_study_area_maritime_data","Arabian Sea study extent and maritime observations","RQ1, RQ4",
            "The 0.5° grid spans 65–76° E and 8–22° N. The other panels sum 2022 AIS fishing hours, unmatched SAR detections and encounter counts over marine cells. Log-transformed color scales are source-specific and the coastline and study boundary are shown for reference."), _study_area),
    (Figure("03_spatiotemporal_priority","Retrospective, causal and persistent surveillance priority","RQ1, RQ4",
            "Annual retrospective SPI and June and December causal SPI share the 0–1 scale. The lower panels show December persistence and the monthly median and 90th-percentile SPI over marine cells. The band marks the interval between those descriptive quantiles."), _priority),
    (Figure("04_uncertainty_information","Predictive uncertainty and expected information gain","RQ4, RQ6",
            "December predictive variance, recorded modality count and Gaussian expected information gain are shown across the marine grid. Scatter points are cells and lines mark the marginal 80th percentiles. Availability tracks the supporting records available to the study, while physical sensor coverage remains unknown."), _uncertainty),
    (Figure("05_spatial_model_evaluation","Held-out spatial models and missingness","RQ4",
            "Phase 1 pooled reconstruction RMSE compares historical mean, neighborhood mean, IDW, GCN and GATv2. Points and bars represent seeds and their descriptive standard deviation. Curves show contiguous missingness and empirical coverage by uncertainty bin against the nominal 90% interval. Neighborhood averaging yielded the smallest mean held-out RMSE."), _reconstruction),
    (Figure("06_task_generation","DBSCAN candidates, task locations and service overlap","RQ1, RQ6",
            "December candidate cells display DBSCAN task membership and associated reward types. Representative locations and counts of modeled task footprints per marine cell show why selected tasks can overlap. The sensitivity panel summarizes the mean and standard deviation of monthly task counts across DBSCAN radii."), _tasks),
    (Figure("07_dual_pheromone_mechanism","Dual-pheromone ACO transition and reinforcement","RQ2, RQ3",
            "Separate priority and information memories feed the feasible transition rule with a coverage-aware heuristic. Fixed, rule-based, or PPO actions control mixing and evaporation. Independent elites reinforce their corresponding memory after feasible solution construction and local search.",svg=True),lambda a: _aco_diagram()),
    (Figure("08_comparative_patrol_routes","Comparative patrol routes at matched scenario and seed","RQ1, RQ2",
            "Routes use common geography and an underlying causal SPI layer. Color distinguishes vessels, arrows give travel direction, and numeric labels give task visit order. Squares mark starting depots and crosses mark terminals. Where Phase 1 task IDs match, highlighted cells mark served modeled footprints. Distances follow the water graph."), _route_fig),
    (Figure("09_matched_anytime_performance","Anytime performance by reachable-task complexity","RQ1, RQ2, RQ3",
            "Best common objectives are plotted on the overlapping recorded evaluation window. Values are held at the last recorded evaluation; seeds are averaged within each instance before resampling instances for descriptive percentile intervals. Categories with one recorded instance have no bootstrap band."), _anytime),
    (Figure("10_static_baseline_performance","Static performance and computational cost","RQ1, RQ2, RQ3",
            "Each point is a benchmark mean over its evaluation seeds. Larger markers show the mean over benchmarks, with descriptive 95% instance-bootstrap intervals where multiple benchmarks exist. Coverage and compliance are fractions, while distance and runtime use kilometers and seconds."), _static),
    (Figure("11_exact_optimality","HiGHS incumbent, bound and heuristic gap","RQ1, RQ6",
            "Incumbents, upper bounds, absolute differences, relative gaps and solver runtime use the saved final benchmark records. Relative certified gaps are plotted with circles and time-limited bound-based gaps with crosses. The solver log identifies the certified status of each instance."), _exact),
    (Figure("12_empirical_tradeoffs","Empirical priority, information and distance trade-offs","RQ2, RQ6",
            "Saved weighted-sum runs are projected onto paired objective axes and colored by their priority weight share. Outlined points are nondominated among the evaluated routes under all recorded dominance directions. This finite candidate set offers an empirical trade-off comparison."), _pareto),
    (Figure("13_pheromone_specialization","Independent pheromone memory and deposit behavior","RQ2, RQ3",
            "Final priority and information matrices share an intensity scale. The signed difference masks inactive arcs. Diagnostic traces display matrix divergence, distinct-route fraction and reinforcement relative to evaporation. The selected arc has the largest absolute final trail difference in the illustrated archive."), _pheromones),
    (Figure("14_ppo_learning_adaptation","PPO learning, validation and held-out actions","RQ3, RQ4",
            "Training reward uses a 32-transition moving mean across seeds. Validation means and descriptive seed variation assess staged checkpoints. A representative held-out run shows the three action parameters. The final panel compares fixed, rule-based, random and learned controllers where evaluated."), _ppo),
    (Figure("15_statistics_ablation","Paired statistics and controlled component interventions","RQ2, RQ3, RQ4",
            "Paired objective differences retain their recorded effect sizes, multiplicity-adjusted p-values and confidence intervals. Ablation markers summarize case means and descriptive case-bootstrap intervals. The comparisons are conditional on the simulated benchmark library."), _ablation),
    (Figure("16_robustness_scalability","Reachable-task scalability and sensitivity","RQ6",
            "Objective and runtime summarize seed averages for each benchmark by the effective reachable-task count. Remaining panels show the saved sensitivity treatments for the fleet and surveillance evidence. The sensitivity records identify scenario settings and unit scales."), _sensitivity),
    (Figure("17_dynamic_replanning_map","Mission route changes after a scenario event","RQ5",
            "The sequence presents recorded initial and later plans plus executed route segments. Dashed lines are planned, solid lines are executed and squares show revealed cells in the final panel. The left background is causal SPI, and the middle background is initial modeled information gain. The simulation records specify the event, observation and posterior updates."), _dynamic_maps),
    (Figure("18_dynamic_mission_performance","Cumulative surveillance and dynamic strategy outcomes","RQ5",
            "The trajectory panel shows mean cumulative mission reward and descriptive seed variation for one illustrated event. Endpoint panels compare scenario means and standard deviations for mission reward, information, variance reduction, deadline compliance and replanning latency. Initial optimization time is excluded from replanning latency."), _dynamic_outcomes),
    (Figure("S01_benchmark_difficulty","Effective task counts and benchmark difficulty","RQ6",
            "The manifest distinguishes total tasks and individually reachable tasks and reports feasible arc counts, priority–information conflict and footprint overlap by complexity class.",tier="supplementary"), _supp_difficulty),
    (Figure("S02_ppo_diagnostics","Supplementary PPO losses and action distributions","RQ3, RQ4",
            "Saved actor and critic losses, entropy, approximate KL and explained variance show training diagnostics. Held-out mixing distributions summarize observed actions by instance category.",tier="supplementary"), _supp_ppo),
    (Figure("S03_pheromone_bounds","Pheromone bounds and search diagnostics","RQ2, RQ6",
            "Recorded lower- and upper-bound trail fractions and optimization diagnostics reveal saturation or stagnation. A panel is unavailable if the execution profile did not save the corresponding series.",tier="supplementary"), _supp_pheromones),
    (Figure("S04_source_and_hyperparameter_sensitivity","Source, workload and ant population sensitivity","RQ1, RQ6",
            "Source-fusion ablations share a fixed full-source scoring landscape. The priority ratio is the realized integer fraction of tasks. Ant populations are compared at an equal objective-evaluation budget, with standard deviations across the recorded case and seed combinations.",tier="supplementary"), _supp_source_sensitivity),
)


def generate(out=OUTPUT, phase1=PHASE1, phase2=PHASE2, *, captions=False):
    """Produce PNG/PDF pairs, vector diagrams, and the per-group provenance manifest."""
    names = {spec.identifier for spec, _ in SPECS}
    if len(names) != len(SPECS):
        raise ValueError("Figure identifiers must be unique.")
    a = Atlas(out, phase1, phase2)
    a.output.mkdir(parents=True, exist_ok=True)
    style = {"font.family":"DejaVu Sans", "font.size":7.8, "axes.titlesize":8.2, "axes.labelsize":7.5,
             "xtick.labelsize":7.0, "ytick.labelsize":7.0, "axes.spines.top":False,
             "axes.spines.right":False, "axes.labelcolor":INK, "axes.titlecolor":INK,
             "xtick.color":INK, "ytick.color":INK, "text.color":INK, "pdf.fonttype":42,
             "svg.fonttype":"none", "lines.linewidth":1.1}
    with plt.rc_context(style):
        for spec, build in SPECS:
            a.save(build(a), spec)
    if captions:
        write_captions()
    return a.finalize()


def write_captions(path=ROOT/"FINAL_FIGURE_CAPTIONS.md"):
    lines = [
        "# Final figure captions",
        "",
        "The final atlas contains 18 main groups and four supplementary groups. PNG files are 300 DPI.",
        "Each group has a PDF, and the architecture diagrams also have SVG files. The figure manifest records",
        "source files, saved configurations and any unavailable panels for the selected execution profile.",
        "",
    ]
    for tier, header in [("main","Main manuscript figures"),("supplementary","Supplementary figures")]:
        lines += [f"## {header}", ""]
        for spec, _ in SPECS:
            if spec.tier != tier:
                continue
            number = spec.identifier.split("_",1)[0].lstrip("0")
            lines += [f"### {number}. {spec.title}", "", spec.caption, "",
                      f"**Research questions** {spec.question}. **File** {chr(96)}{spec.identifier}{chr(96)}.", ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--phase1", type=Path, default=PHASE1)
    parser.add_argument("--phase2", type=Path, default=PHASE2)
    parser.add_argument("--write-captions", action="store_true")
    args = parser.parse_args()
    paths = generate(args.output, args.phase1, args.phase2, captions=args.write_captions)
    print(f"Generated {len(paths)} figure groups at {args.output / 'figures'}.")


if __name__ == "__main__":
    main()

