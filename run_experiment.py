from pathlib import Path
import argparse
import csv
import json

from maritime_surveillance.config import REGION_CONFIGS
from maritime_surveillance.pipeline import run_region_pipeline


def result_summary(region: str, seed: int, result: dict) -> dict:
    def route_summary(name: str) -> dict:
        route = getattr(result[name], "routes", [])
        distances = getattr(result[name], "distances", [])
        flat_distances = [
            float(distance[0]) if isinstance(distance, list) else float(distance)
            for distance in distances
        ]
        return {
            "priority_coverage": result[name].priority_coverage,
            "information_acquisition": result[name].information_acquisition,
            "total_distance_km": float(sum(flat_distances)),
            "route_count": len(route),
            "route_sizes": [len(r) for r in route],
        }

    return {
        "region": region,
        "seed": seed,
        "grid_cells": result["grid_cells"],
        "priority_tasks": result["priority_tasks"],
        "information_gap_tasks": result["information_gap_tasks"],
        "combined_tasks": result["combined_tasks"],
        "mean_uncertainty": result["mean_uncertainty"],
        "mean_information_gain": result["mean_information_gain"],
        "greedy": route_summary("greedy"),
        "conventional_aco": route_summary("conventional_aco"),
        "fixed_dual_aco": route_summary("fixed_dual"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", choices=["arabian_sea", "western_pacific", "both"], default="arabian_sea")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    region_keys = (
        ["arabian_sea", "western_pacific"]
        if args.region == "both"
        else [args.region]
    )
    rows = []
    for region_key in region_keys:
        config = REGION_CONFIGS[region_key]
        for seed in args.seeds:
            try:
                result = run_region_pipeline(
                    project_root,
                    config,
                    seed=seed,
                    aco_iterations=args.iterations,
                )
                rows.append(result_summary(region_key, seed, result))
            except ValueError as exc:
                if region_key == "western_pacific":
                    print(f"SKIPPED {region_key}: {exc}")
                    continue
                raise

    json_path = output / "experiment_results.json"
    csv_path = output / "experiment_results.csv"
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            for row in rows:
                writer.writerow(row)

    print(json.dumps(rows, indent=2))
    print(f"Wrote {json_path}")
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
