from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import SpatialConfig
from .uncertainty_model import build_monthly_uncertainty
from .temporal_persistence import compute_temporal_persistence


def save(name: str, figures_dir: Path) -> None:
    plt.tight_layout()
    plt.savefig(figures_dir / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.savefig(figures_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close()


def generate() -> list[Path]:
    config = SpatialConfig()
    figures_dir = config.workspace / "spatial_intelligence" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    output_dir = config.workspace / "spatial_intelligence" / "outputs"
    uncertainty_frame = pd.read_csv(output_dir / "monthly_uncertainty.csv")
    persistence_frame = pd.read_csv(output_dir / "temporal_persistence.csv")
    uncertainty = uncertainty_frame.drop(columns=["month"]).to_numpy(dtype=float)
    persistence = persistence_frame.drop(columns=["month"]).to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(range(1, 13), uncertainty.mean(axis=1), marker="o", label="Mean uncertainty")
    ax.plot(range(1, 13), persistence.mean(axis=1), marker="o", label="Mean persistence")
    ax.set_xlabel("Month (2022)")
    ax.set_ylabel("Mean normalized score")
    ax.set_title("Arabian Sea Monthly Uncertainty and Persistence")
    ax.grid(alpha=0.3)
    ax.legend()
    save("monthly_uncertainty_persistence", figures_dir)

    fig, ax = plt.subplots(figsize=(11, 5))
    components = {}
    component_path = output_dir / "uncertainty_components.csv"
    if component_path.exists():
        component_frame = pd.read_csv(component_path)
        for name in ["availability_missing", "sar_detection_uncertainty", "matching_uncertainty", "disagreement", "recency"]:
            if name in component_frame:
                components[name] = component_frame[name].to_numpy(dtype=float)
    else:
        components = {"Combined uncertainty": uncertainty.mean(axis=1)}
    left = np.zeros(12)
    for name, values in components.items():
        ax.bar(range(1, 13), values, bottom=left, label=name)
        left += values
    ax.set_xlabel("Month (2022)")
    ax.set_ylabel("Component score")
    ax.set_title("Monthly Uncertainty Components")
    ax.legend(fontsize=8)
    save("uncertainty_components", figures_dir)

    metrics_path = config.workspace / "spatial_intelligence" / "outputs" / "evaluation_metrics.csv"
    if metrics_path.exists():
        metrics = pd.read_csv(metrics_path)
        baseline = metrics[
            (metrics["experiment"].str.startswith("uncertainty_sensitivity"))
            & (metrics["metric"] == "mean_uncertainty")
        ]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(baseline["experiment"].str.replace("uncertainty_sensitivity_", ""), baseline["value"])
        ax.set_ylabel("Mean uncertainty")
        ax.set_title("Uncertainty Weight Sensitivity")
        ax.tick_params(axis="x", rotation=20)
        save("uncertainty_weight_sensitivity", figures_dir)

    task_path = config.workspace / "spatial_intelligence" / "outputs" / "patrol_tasks.csv"
    if task_path.exists():
        tasks = pd.read_csv(task_path)
        counts = tasks.groupby(["month", "task_type"]).size().unstack(fill_value=0)
        counts.plot(kind="bar", stacked=True, figsize=(11, 5), width=0.8)
        plt.xlabel("Month (2022)")
        plt.ylabel("Task count")
        plt.title("Monthly Patrol Task Composition")
        plt.legend(title="Task type")
        save("patrol_task_composition", figures_dir)

    return sorted(figures_dir.glob("*"))


if __name__ == "__main__":
    for figure in generate():
        print(figure)
