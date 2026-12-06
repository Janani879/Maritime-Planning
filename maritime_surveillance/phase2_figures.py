"""Build Phase 2 research plots from recorded tables and route geometry."""
import json

import matplotlib
matplotlib.use("Agg")

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import numpy as np
import pandas as pd

NAMES = {
    "greedy_priority": "Greedy priority", "traditional_aco": "Traditional ACO",
    "priority_boosted": "Priority-boosted", "adapted_apb": "Adapted APB-ACO",
    "single_multi": "Single multiobjective", "fixed_dual": "Fixed dual",
    "rule_dual": "Rule-based dual", "ppo_dual": "PPO dual with GAT", "ppo_no_gat": "PPO dual without GAT",
}
COLORS = ["#70818f", "#6a8c99", "#6570a8", "#70478a", "#d28129", "#009e73", "#b34b75", "#1771aa", "#333333"]
STRATEGY_COLORS = {"static": "#505c67", "periodic": "#dc8128", "adaptive": "#1771aa"}
GEO = ccrs.PlateCarree()
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "axes.titlesize": 9})


def layout(rows, columns, size, projection=False):
    kw = {"projection": GEO} if projection else {}
    fig, axes = plt.subplots(rows, columns, figsize=size, layout="constrained", squeeze=False, subplot_kw=kw)
    return fig, axes.ravel()


def coast(ax, title):
    ax.set_extent([65, 76, 8, 22], crs=GEO)
    ax.set_facecolor("#f0f6f8")
    ax.coastlines("10m", linewidth=.5, color="#3a4b58")
    ax.set_xticks([66, 70, 74], crs=GEO)
    ax.set_yticks([8, 12, 16, 20], crs=GEO)
    ax.set_xticklabels(["66°E", "70°E", "74°E"])
    ax.set_yticklabels(["8°N", "12°N", "16°N", "20°N"])
    ax.set_title(title)


def route(ax, coordinates, index, label=None, *, alpha=.95):
    coords = np.asarray(coordinates)
    color = ["#0072b2", "#d55e00", "#009e73", "#aa4499"][index % 4]
    ax.plot(coords[:, 0], coords[:, 1], color=color, label=label, lw=1.35, alpha=alpha, transform=GEO)


def generate(out):
    def frame(name):
        return pd.read_csv(out / f"{name}.csv")

    def data(name):
        return json.loads((out / f"{name}.json").read_text(encoding="utf-8"))

    target = out / "figures"
    target.mkdir(exist_ok=True)
    files = []

    def save(fig, title):
        for ext in ("png", "pdf"):
            fig.savefig(target / f"{title}.{ext}", dpi=300, facecolor="white")
        plt.close(fig)
        files.append(target / f"{title}.png")

    config = data("model_config")
    seeds = config["settings"]["profiles"][config["profile"]]["seeds"]
    static = frame("static_comparison")
    month, seed = int(static.month.max()), min(seeds)

    fig, axs = layout(1, 1, (8.6, 4.1))
    ax = axs[0]
    ax.set_axis_off()
    boxes = {
        "Phase 1 evidence\nSPI · variance · causal GAT": (.16, .78),
        "Fleet and water graph\nEndurance · deadlines · arcs": (.16, .45),
        "PPO actor–critic\nMixing · separate evaporation": (.51, .85),
        "Dual-pheromone ACO\nMarginal fleet-wide coverage": (.51, .49),
        "Shared route evaluator\nCoverage · cost · lateness": (.51, .15),
        "Execute route segment\nGaussian observation reveal": (.86, .49),
        "Update resources and beliefs\nPreserve completed service": (.86, .15),
    }
    for i, (name, (x,y)) in enumerate(boxes.items()):
        ax.text(x, y, name, ha="center", va="center", transform=ax.transAxes,
                bbox={"boxstyle": "round,pad=.55", "facecolor": "#dceff3" if i not in (2,3) else "#e3f0e8",
                      "edgecolor": "#527487"})
    links = [((.29,.78),(.43,.53)), ((.30,.45),(.40,.49)), ((.51,.79),(.51,.55)),
             ((.51,.42),(.51,.21)), ((.62,.50),(.74,.50)), ((.86,.43),(.86,.22)),
             ((.75,.15),(.65,.15)), ((.53,.20),(.60,.79))]
    for start, end in links:
        ax.add_patch(FancyArrowPatch(start, end, transform=ax.transAxes, color="#58717f", arrowstyle="-|>",
                                     mutation_scale=10, linewidth=.8,
                                     connectionstyle="arc3,rad=.34" if start == (.53,.20) else "arc3"))
    save(fig, "01_algorithm_architecture")

    paths = data("routes")
    fig, axs = layout(1, 3, (9.4, 3.7), True)
    for ax, method in zip(axs, ("greedy_priority", "fixed_dual", "ppo_dual")):
        coast(ax, NAMES[method])
        selected = [r for r in paths if r["month"] == month and r["seed"] == seed and r["algorithm"] == method]
        vessels = sorted({r["vessel"] for r in selected})
        for k in vessels:
            legs = [r for r in selected if r["vessel"] == k]
            for ix, item in enumerate(legs):
                route(ax, item["path_lonlat"], k, item["vessel_name"] if ix == 0 else None)
                if item["task"] is not None:
                    ax.scatter(*item["path_lonlat"][-1], marker="o", s=10, color="#20313c", transform=GEO, zorder=4)
            ax.scatter(*legs[0]["path_lonlat"][0], marker="s", s=22, color="white", edgecolor="#26343d", transform=GEO, zorder=5)
            ax.scatter(*legs[-1]["path_lonlat"][-1], marker="x", s=20, color="#26343d", transform=GEO, zorder=6)
        if vessels:
            ax.legend(loc="lower right", fontsize=7, framealpha=.9)
    save(fig, "02_patrol_routes")

    convergence = frame("convergence")
    fig, axs = layout(1, 1, (6.6, 3.5))
    ax = axs[0]
    for method, color in zip(NAMES, COLORS):
        if method == "greedy_priority":
            continue
        stats = convergence.loc[convergence.algorithm.eq(method)].groupby("iteration").objective.agg(["mean","std"])
        ax.plot(stats.index, stats["mean"], color=color, label=NAMES[method])
        spread = stats["std"].fillna(0)
        if method in ("fixed_dual", "ppo_dual"):
            ax.fill_between(stats.index, stats["mean"]-spread, stats["mean"]+spread, color=color, alpha=.12)
    ax.set(xlabel="ACO iteration", ylabel="Common objective", title="Held-out static convergence")
    ax.legend(ncol=2, frameon=False, fontsize=7)
    save(fig, "03_aco_convergence")

    fig, axs = layout(1, 3, (10.8, 4.2))
    order = list(NAMES)
    for ax, value, label in zip(axs, ("priority_coverage", "information_coverage", "distance_km"),
                               ("Normalized priority", "Normalized information", "Patrol distance (km)")):
        grouped = static.groupby("algorithm")[value].agg(["mean","std"]).reindex(order)
        ax.barh(range(len(NAMES)), grouped["mean"], xerr=grouped["std"].fillna(0), color=COLORS, capsize=2)
        ax.set_yticks(range(len(order)), [NAMES[x] for x in order] if ax is axs[0] else [""]*len(order))
        ax.set_xlabel(label)
        ax.invert_yaxis()
    save(fig, "04_multiobjective_comparison")

    exact, gaps = frame("exact_benchmarks"), frame("exact_comparison")
    fig, axs = layout(1, 2, (7.5, 3.2))
    axs[0].plot(exact.task_count, exact.objective, color="#333333", marker="o", label="MILP incumbent")
    axs[0].plot(exact.task_count, exact.upper_bound, color="#d28129", marker=".", ls="--", label="MILP upper bound")
    axs[0].set(xlabel="Tasks", ylabel="Common objective", xticks=exact.task_count)
    axs[0].legend(frameon=False, fontsize=7)
    for method, color in zip(("single_multi", "fixed_dual", "rule_dual", "ppo_dual"), ("#d28129","#009e73","#b34b75","#1771aa")):
        series = gaps.loc[gaps.algorithm.eq(method)]
        axs[1].plot(series.task_count, series.certified_gap_percent, label=NAMES[method], color=color, marker="o")
    if gaps.certified_gap_percent.notna().any():
        axs[1].legend(frameon=False, fontsize=7)
    axs[1].set(xlabel="Tasks", ylabel="Certified gap (%)", xticks=exact.task_count)
    save(fig, "05_exact_benchmarks")

    trade = frame("tradeoff")
    fig, axs = layout(1, 1, (4.65, 3.5))
    dots = axs[0].scatter(trade.priority_coverage, trade.information_coverage, c=trade.priority_weight_fraction,
                           cmap="viridis", vmin=0, vmax=1, s=45, edgecolor="#26303e", linewidth=.4)
    fig.colorbar(dots, ax=axs[0], label="Priority share of reward weight")
    axs[0].set(xlabel="Normalized priority coverage", ylabel="Normalized information coverage",
               title=f"Month {month} · Fixed-dual objective weight sweep")
    save(fig, "06_priority_information_tradeoff")

    file = out / "pheromones" / f"m{month}-{seed}-ppo_dual.npz"
    with np.load(file) as store:
        iterations, p, i = store["iterations"], store["priority"], store["information"]
    fig, axs = layout(2, 3, (8.1, 5.3))
    indices = (0, len(iterations)//2, len(iterations)-1)
    maximum = max(p.max(), i.max(), 1.)
    for row, values, label in [(0, p, "Priority"), (1, i, "Information")]:
        for col, frame_id in enumerate(indices):
            ax = axs[row*3+col]
            matrix = np.ma.masked_where(values[0] == 0, values[frame_id])
            heat = ax.imshow(matrix, vmin=0, vmax=maximum, cmap="magma", interpolation="nearest")
            ax.set_title(f"{label} · iteration {iterations[frame_id]}")
            ax.set(xlabel="Destination arc index", ylabel="Origin arc index")
    fig.colorbar(heat, ax=list(axs), label="Pheromone", shrink=.72)
    save(fig, "07_independent_pheromones")

    training = frame("ppo_history")
    training["episode"] = training.groupby(["variant", "seed"]).episode_end.transform(lambda x: x.cumsum()-x.astype(int))
    episode = training.groupby(["variant", "seed", "episode"], as_index=False).agg(
        reward=("reward", "sum"), complete=("episode_end", "max"))
    episode = episode.loc[episode.complete]
    fig, axs = layout(1, 2, (8.1, 3.15))
    for method, color in [("ppo_dual", "#1771aa"), ("ppo_no_gat", "#b34b75")]:
        series = episode.loc[episode.variant.eq(method)].groupby("episode").reward.mean().rolling(5, min_periods=1).mean()
        axs[0].plot(series.index+1, series, label=NAMES[method], color=color)
    axs[0].set(xlabel="Completed training episode", ylabel="Mean episodic reward", title="Five-episode running mean")
    axs[0].legend(frameon=False, fontsize=7)
    actions = convergence.query("algorithm == 'ppo_dual' and month == @month and seed == @seed")
    for key, label, color in [("mixing", "Priority mixing", "#1771aa"), ("priority_evaporation", "Priority evaporation", "#009e73"),
                              ("information_evaporation", "Information evaporation", "#d28129")]:
        axs[1].step(actions.iteration, actions[key], where="post", label=label, color=color)
    axs[1].set(xlabel="ACO iteration", ylabel="Controller parameter", ylim=(0,1), title="Held-out PPO actions")
    axs[1].legend(frameon=False, fontsize=7)
    save(fig, "08_ppo_training_actions")

    plans = data("dynamic_plans")
    candidates = [r for r in plans if r["strategy"] == "adaptive" and r["scenario"] == "emerging_priority"]
    if not candidates:
        candidates = [r for r in plans if r["strategy"] == "adaptive"]
    selected = candidates[0]
    matched = [r for r in candidates if r["scenario"] == selected["scenario"] and r["seed"] == selected["seed"]]
    after = next((r for r in matched if r["epoch"] > 0), None)
    if after is None:
        # Report the actual executed route when a profile did not trigger a replan.
        legs = [x for x in data("executed_routes") if x["scenario"] == selected["scenario"]
                and x["strategy"] == selected["strategy"] and x["seed"] == selected["seed"]]
        paths_after = [(l["vessel"], l["path_lonlat"]) for l in legs]
        after_title = "Executed paths · no new plan"
    else:
        paths_after = list(enumerate(after["path_lonlat"]))
        after_title = f"Remaining plan · epoch {after['epoch']}"
    fig, axs = layout(1, 2, (6.5, 4), True)
    for ax, source, title in [(axs[0], list(enumerate(selected["path_lonlat"])), "Initial plan"),
                                (axs[1], paths_after, after_title)]:
        coast(ax, title)
        for k, coords in source:
            route(ax, coords, k, alpha=.85)
            ax.scatter(*coords[0], marker="s", s=23, color="#fbfbfb", edgecolor="#24343e", transform=GEO, zorder=5)
    fig.suptitle(selected["scenario"].replace("_", " ").capitalize())
    save(fig, "09_dynamic_replanning")

    mission = frame("mission_trajectories")
    scenarios = mission.scenario.unique()
    fig, axs = layout(1 if len(scenarios) <= 3 else 2, min(3, len(scenarios)), (max(4,3.35*min(3,len(scenarios))), 3.05 if len(scenarios)<=3 else 5.))
    for ax, scenario in zip(axs, scenarios):
        subset = mission.loc[mission.scenario.eq(scenario)]
        timeline = pd.RangeIndex(subset.epoch.max()+1)
        for mode, color in STRATEGY_COLORS.items():
            records = [x.set_index("epoch").cumulative_mission_reward.reindex(timeline).ffill()
                       for _, x in subset.loc[subset.strategy.eq(mode)].groupby("seed")]
            mean = pd.concat(records, axis=1).mean(axis=1)
            ax.plot(mean.index, mean, color=color, label=mode.capitalize(), marker=".", ms=3.5)
        ax.axhline(0, lw=.6, color=".65")
        ax.set(xlabel="Decision epoch", ylabel="Cumulative mission reward",
               title=scenario.replace("_"," ").capitalize())
    for ax in axs[len(scenarios):]:
        ax.axis("off")
    axs[0].legend(frameon=False, fontsize=7)
    save(fig, "10_dynamic_mission_performance")
    return files

