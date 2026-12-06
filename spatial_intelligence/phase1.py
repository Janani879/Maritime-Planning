"""Run the Arabian Sea Phase 1 pipeline without touching archived products."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd

from .config import SpatialConfig
from .phase1_data import fit_scales, preprocess, write_json
from .phase1_features import ABLATIONS, FEATURES, StudyFeatures

PACKAGE = Path(__file__).resolve().parent
DEFAULT_CONFIG = PACKAGE / "phase1_config.json"
DEFAULT_OUTPUT = PACKAGE / "outputs" / "phase1"


def run(args):
    start = perf_counter()
    config = SpatialConfig()
    root = args.output.resolve()
    out = root / args.profile
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "figures":
        from .phase1_figures import generate
        print(f"Generated {len(generate(out))} figures in {out / 'figures'}")
        return

    params = json.loads(args.config.read_text(encoding="utf-8-sig"))
    profile = params["profiles"][args.profile]
    part_start = perf_counter()
    grid, arrays, audit = preprocess(root / "cache", config, args.refresh_data, args.workers)
    timings = {"preprocessing_with_cache_seconds": perf_counter() - part_start}
    study = StudyFeatures(grid, arrays, config)
    from .phase1_exports import deploy, export_spatial, export_tasks
    features = export_spatial(study, grid, arrays, audit, params, out)
    if args.stage == "preprocess":
        print(f"Preprocessed {len(study.grid)} marine cells by 12 months in {perf_counter()-start:.1f} s")
        return

    import torch
    from .graph_builder import geographic_graph
    from .phase1_experiments import TRAIN, VAL, comparative, fit_or_resume
    from .phase1_models import MaskedProtocol

    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    edges, edge_features, distances, components, metadata = geographic_graph(
        study.grid, config, params["neighbor_mode"]
    )
    node_map = study.grid.drop(columns=["spi", "high_priority"]).assign(
        node_index=np.arange(len(study.grid)), component=components
    )
    node_map.to_csv(out / "graph_nodes.csv", index=False)
    src, dst = edges.numpy()
    pd.DataFrame({"source_node": src, "target_node": dst, "distance_km": distances[src, dst],
                  "distance_normalized": edge_features.numpy().ravel()}).to_csv(out / "graph_edges.csv", index=False)
    torch.save({"edge_index": edges, "edge_attr": edge_features, "node_features": torch.tensor(features.tensor),
                "metadata": metadata, "feature_names": FEATURES}, out / "spatial_graph.pt")
    from .phase1_exports import monthly_table
    monthly_table(study, {name: features.tensor[..., i] for i, name in enumerate(FEATURES)}).to_csv(
        out / "node_features.csv", index=False
    )

    protocol = MaskedProtocol(study, fit_scales(study.activity[TRAIN]), fit_scales(study.raw[TRAIN]),
                              distances, edges, edge_features, params, device)
    files = sorted(PACKAGE.glob("phase1*.py")) + [PACKAGE / "graph_builder.py", PACKAGE / "config.py"]
    code = b"".join(path.read_bytes() for path in files if path.stem not in {"phase1_figures", "phase1_viewer"})
    digest = hashlib.sha256(code + json.dumps([params, args.profile, audit["cache_key"], str(device)],
                                             sort_keys=True).encode()).hexdigest()
    manifest_path = out / "model_config.json"
    previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    resume = not args.restart and previous.get("fingerprint") == digest and "checkpoint_namespace" in previous
    namespace = previous["checkpoint_namespace"] if resume else uuid4().hex[:12]
    write_json(manifest_path, {"fingerprint": digest, "profile": args.profile, "settings": params,
                               "checkpoint_namespace": namespace,
                               "device": str(device), "torch_threads": args.threads, "torch": torch.__version__,
                               "model_features": FEATURES, "training_months": (TRAIN + 1).tolist(),
                               "validation_months": (VAL + 1).tolist(), "test_months": [11, 12]})
    print(f"{args.profile} on {device}, {len(profile['seeds'])} seeds, up to {profile['epochs']} epochs; "
          f"checkpoint resume {'enabled' if resume else 'disabled'}", flush=True)

    checkpoints = out / "checkpoints" / namespace
    checkpoints.mkdir(parents=True, exist_ok=True)
    if args.stage == "train":
        for seed in profile["seeds"]:
            for label, model, variant in [("gat", "gat", "full"), ("gcn", "gcn", "full")] + [
                (v, "mlp" if v == "without_attention" else "gat", v) for v in ABLATIONS if v != "full"
            ]:
                _, history, seconds = fit_or_resume(protocol, seed, TRAIN, VAL, profile, model, variant,
                                                  checkpoints / f"{label}-{seed}.pt", resume)
                print(f"{label}, seed {seed}: {len(history)} epochs in {seconds:.2f} s", flush=True)
        return

    part_start = perf_counter()
    comparative(protocol, profile, out, checkpoints, resume)
    timings["comparative_experiments_seconds"] = perf_counter() - part_start
    print(f"Experiments took {timings['comparative_experiments_seconds']:.1f} s. "
          f"Estimated rolling training time ~{timings['comparative_experiments_seconds']*1.5/len(profile['seeds']):.0f} s.",
          flush=True)
    part_start = perf_counter()
    prior, variance = deploy(study, edges, edge_features, distances, params, profile, device, out,
                             checkpoints, protocol, resume)
    timings["causal_deployment_seconds"] = perf_counter() - part_start
    part_start = perf_counter()
    tasks, mapping = export_tasks(study, distances, features, prior, variance, params, args.profile, out)
    timings["tasks_and_sensitivity_seconds"] = perf_counter() - part_start
    if args.stage == "all":
        part_start = perf_counter()
        from .phase1_figures import generate
        timings["figure_count"] = len(generate(out))
        timings["figures_seconds"] = perf_counter() - part_start
    timings["total_seconds"] = perf_counter() - start
    write_json(out / "run_summary.json", {
        "profile": args.profile, "timing": timings, "graph": metadata, "tasks": len(tasks),
        "task_types": tasks.task_type.value_counts().to_dict(),
        "task_sizes": tasks.cell_count.describe().to_dict() if len(tasks) else {},
        "isolated_tasks": int(tasks.isolated.sum()), "credited_task_cell_months": int(mapping.reward_eligible.sum()),
        "phases_completed": ["preprocess", "train", "evaluate"] + (["figures"] if args.stage == "all" else []),
    })
    print(f"{args.profile} completed in {timings['total_seconds']:.1f} s. Results: {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", choices=("preprocess", "train", "evaluate", "figures", "all"), default="all")
    parser.add_argument("--profile", choices=("smoke", "research", "extended"), default="research")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--workers", type=int, default=min(3, os.cpu_count() or 1))
    parser.add_argument("--refresh-data", action="store_true")
    parser.add_argument("--restart", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()

