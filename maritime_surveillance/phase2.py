"""Reproducible Phase 2 training, preliminary experiments and artifact export."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .phase2_dynamic import STRATEGIES, DynamicSettings, simulate
from .phase2_exact import exhaustive, solve_exact
from .phase2_problem import DEFAULT_PHASE1, Problem, Task, Vessel, Weights, evaluate, load_study
from .phase2_search import ALGORITHMS, Budget, optimize

PACKAGE = Path(__file__).resolve().parent
DEFAULT_CONFIG = PACKAGE / "phase2_config.json"
DEFAULT_OUTPUT = PACKAGE.parent / "outputs/phase2/v1"


def _convert(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value).__name__}.")


def save_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, default=_convert, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def save_csv(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)


def make_problem(study, config, month, **kwargs):
    return study.problem(month, config["fleet"], Weights(**config["weights"]),
                         hard_deadlines=config["deadline_mode"] == "hard",
                         deadline_hours=config["priority_deadline_hours"], **kwargs)


def training_pool(study, config, profile, seed, training_months):
    rng = np.random.default_rng(seed)
    cases, manifest = [], []
    for i in range(profile["train_cases"]):
        month = training_months[i % len(training_months)]
        fleet = [{**v, "endurance_hours": float(v["endurance_hours"] * rng.uniform(.75, 1.22))}
                 for v in config["fleet"]]
        if len(fleet) > 1 and rng.random() < .3:
            fleet = [fleet[int(rng.integers(len(fleet)))]]
        variant = {**config, "fleet": fleet, "priority_deadline_hours": float(rng.uniform(12, 26))}
        augment = {"max_tasks": int(rng.integers(6, 13)), "information_limit": int(rng.integers(8, 25)),
                   "noise_multiplier": float(rng.choice([.5, 1., 2.])), "missingness": float(rng.uniform(0, .24)),
                   "seed": int(rng.integers(2**31))}
        problem = make_problem(study, variant, month, **augment)
        cases.append(problem)
        manifest.append({"month": month, "fleet": fleet, "deadline_hours": variant["priority_deadline_hours"],
                         "augmentation": augment, "tasks": [t.name for t in problem.tasks]})
    return cases, manifest


def train_policies(study, config, profile, out, fingerprint, restart):
    from .ppo import ActionBounds, PPO, TRAIN_MONTHS, controller, train_controller

    checkpoint_dir = out / "checkpoints" / fingerprint[:16]
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    bounds = ActionBounds(**config["action_bounds"])
    settings = config["ppo"]
    callbacks, training, histories = {}, [], []
    for seed in profile["seeds"]:
        cases = None
        for variant, use_gat in (("ppo_dual", True), ("ppo_no_gat", False)):
            key = f"{variant}-{seed}"
            policy_path = checkpoint_dir / f"{key}.zip"
            log_path = checkpoint_dir / f"{key}.csv"
            metadata = checkpoint_dir / f"{key}.json"
            if not restart and all(x.is_file() for x in (policy_path, log_path, metadata)):
                model = PPO.load(policy_path, device="cpu")
                history = pd.read_csv(log_path).to_dict("records")
                record = json.loads(metadata.read_text(encoding="utf-8"))
                print(f"Resumed {key}", flush=True)
            else:
                metadata.unlink(missing_ok=True)
                if cases is None:
                    cases, manifest = training_pool(study, config, profile, seed, TRAIN_MONTHS)
                    save_json(checkpoint_dir / f"train-scenarios-{seed}.json", manifest)
                model, history, record = train_controller(
                    cases, Budget(**profile["train_budget"]), steps=profile["ppo_steps"],
                    seed=seed, use_gat=use_gat, interval=settings["train_interval"], bounds=bounds,
                    rollout=settings["rollout"], batch=settings["batch"], learning_rate=settings["learning_rate"])
                tmp = checkpoint_dir / f"{key}.partial.zip"
                model.save(tmp)
                tmp.replace(policy_path)
                save_csv(log_path, history)
                save_json(metadata, record)
                print(f"Trained {key}: {record['steps']} steps in {record['seconds']:.1f} s", flush=True)
            callbacks[variant, seed] = controller(model, use_gat, bounds)
            training.append({"variant": variant, "checkpoint": policy_path.relative_to(out).as_posix(), **record})
            histories.extend({"variant": variant, "seed": seed, **r} for r in history)
    save_json(out / "ppo_training.json", training)
    save_csv(out / "ppo_history.csv", histories)
    return callbacks, training


def route_geometry(problem, water, outcome, metadata):
    rows = []
    for leg in outcome.legs:
        stop = problem.tasks[leg["task"]] if leg["task"] is not None else None
        nodes = water.path(leg["from_node"], leg["to_node"])
        rows.append({**metadata, **leg, "vessel_name": problem.vessels[leg["vessel"]].name,
                     "task_id": stop.name if stop else None, "path_nodes": nodes,
                     "path_lonlat": water.coords[nodes].tolist()})
    return rows


def assignments(problem, water, outcome, metadata):
    stops = {s["task"]: s for s in outcome.stops}
    rows = []
    for i, task in enumerate(problem.tasks):
        record = stops.get(i)
        rows.append({**metadata, "task_id": task.name, "task_type": task.category,
                     "representative_cell_id": water.nodes.iloc[task.node].cell_id,
                     "serviced": i in stops, "vessel": record["vessel"] if record else None,
                     "service_start": record["arrival"] if record else None,
                     "deadline": task.deadline, "priority_credit": record["priority_credit"] if record else 0.,
                     "information_credit_nats": record["information_credit_nats"] if record else 0.,
                     "footprint_cells": len(task.cells)})
    return rows


def run_static(study, config, profile, out, policies):
    from .ppo import VALIDATION_MONTHS

    budget = Budget(**profile["search_budget"])
    metrics, curves, legs, services, covered, validation = [], [], [], [], [], []
    for month in profile["test_months"]:
        for seed in profile["seeds"]:
            # The task subset is fixed across algorithms for a given profile and month.
            problem = make_problem(study, config, month, max_tasks=profile["static_task_limit"], seed=month)
            for algorithm in ALGORITHMS:
                result = optimize(problem, algorithm, budget, seed,
                                  policy=policies.get((algorithm, seed)), interval=config["controller_interval"])
                identity = {"month": month, "seed": seed, "algorithm": algorithm}
                metrics.append({**identity, **result.evaluation.metrics, "native_objective": result.native_objective,
                                "runtime_seconds": result.runtime, "evaluations": result.evaluations,
                                "planned": True, "heldout_reconstruction_improvement": None})
                curves.extend({**identity, **row} for row in result.convergence)
                legs.extend(route_geometry(problem, study.water, result.evaluation, identity))
                services.extend(assignments(problem, study.water, result.evaluation, identity))
                covered.extend({**identity, "cell_id": study.water.nodes.iloc[i].cell_id,
                                "priority": problem.priority[i], "information_nats": problem.information[i]}
                               for i in np.flatnonzero(result.evaluation.covered))
                if result.pheromones:
                    snapshots = result.pheromones
                    arrays = {"iterations": [a[0] for a in snapshots], "priority": [a[1] for a in snapshots],
                              "labels": [*(t.name for t in problem.tasks),
                                         *(f"{v.name} {end}" for v in problem.vessels for end in ("start", "terminal"))]}
                    if snapshots[0][2] is not None:
                        arrays["information"] = [a[2] for a in snapshots]
                    np.savez_compressed(out / "pheromones" / f"m{month}-{seed}-{algorithm}.npz", **arrays)
            print(f"Static comparison month {month}, seed {seed}", flush=True)
    for month in VALIDATION_MONTHS:
        problem = make_problem(study, config, month, max_tasks=profile["static_task_limit"], seed=month)
        for seed in profile["seeds"]:
            for algorithm in ("fixed_dual", "rule_dual", "ppo_dual", "ppo_no_gat"):
                result = optimize(problem, algorithm, budget, seed, policy=policies.get((algorithm, seed)),
                                  interval=config["controller_interval"], capture=False)
                validation.append({"month": month, "seed": seed, "algorithm": algorithm,
                                   **result.evaluation.metrics, "evaluations": result.evaluations})
    save_csv(out / "static_comparison.csv", metrics)
    save_csv(out / "ppo_validation.csv", validation)
    save_csv(out / "convergence.csv", curves)
    save_csv(out / "task_assignments.csv", services)
    save_csv(out / "planned_coverage.csv", covered)
    save_json(out / "routes.json", legs)
    return metrics


def exact_instances(study, config, profile):
    month = profile["test_months"][-1]
    seed = profile["seeds"][0]
    for size in profile["milp_sizes"]:
        # Keep the two-vessel enumeration check and prefer one vessel when it reaches enough tasks.
        fleet_sizes = (len(config["fleet"]),) if size <= 5 else (1, len(config["fleet"]))
        for fleet_size in fleet_sizes:
            trial = {**config, "fleet": config["fleet"][:fleet_size]}
            full = make_problem(study, trial, month, seed=seed)
            feasible = set(int(i) for v in full.vessels for i in
                           full.feasible_moves(v, v.start, 0., full.available)[0])
            if len(feasible) >= size:
                break
        if len(feasible) < size:
            raise ValueError(f"Only {len(feasible)} individually reachable tasks for benchmark size {size}.")
        high = sorted(i for i in feasible if full.tasks[i].high)[:size]
        rng = np.random.default_rng(seed+size)
        excess = sorted(feasible.difference(high))
        chosen = sorted([*high, *rng.choice(excess, size-len(high), replace=False).tolist()])
        yield size, replace(full, tasks=tuple(full.tasks[i] for i in chosen), reference=None)


def run_exact(study, config, profile, out, policies):
    budget = Budget(**profile["search_budget"])
    rows, comparison, routes, assignments_rows = [], [], [], []
    seed = profile["seeds"][0]
    for size, problem in exact_instances(study, config, profile):
        exact_routes, value, status = solve_exact(problem, profile["milp_seconds"])
        enumerated = None
        if size <= 5:
            _, candidate = exhaustive(problem)
            enumerated = candidate.objective
            if not np.isclose(enumerated, value.objective, atol=1e-7):
                raise RuntimeError("Exact and exhaustive objectives disagree.")
        row = {"task_count": size, "vessels": len(problem.vessels), "month": problem.month,
               **value.metrics, **status, "enumerated_objective": enumerated}
        rows.append(row)
        identity = {"month": problem.month, "seed": seed, "algorithm": "highs_milp", "task_count": size}
        routes.extend(route_geometry(problem, study.water, value, identity))
        assignments_rows.extend(assignments(problem, study.water, value, identity))
        for algorithm in ALGORITHMS:
            result = optimize(problem, algorithm, budget, seed, policy=policies.get((algorithm, seed)),
                              interval=config["controller_interval"], capture=False)
            j = result.evaluation.objective
            if status["proven_optimal"] and j > value.objective + 1e-6:
                raise RuntimeError("A feasible heuristic beat a proven optimum.")
            gap = 100*(value.objective-j)/abs(value.objective) if abs(value.objective) > 1e-8 else None
            comparison.append({"task_count": size, "algorithm": algorithm, "heuristic_objective": j,
                               "exact_incumbent_objective": value.objective, "upper_bound": status["upper_bound"],
                               "certified_gap_percent": gap if status["proven_optimal"] else None,
                               "incumbent_difference_percent": gap if status["milp_incumbent"] and not status["proven_optimal"] else None,
                               "runtime_seconds": result.runtime, "violations": result.evaluation.metrics["violations"]})
        print(f"MILP {size} tasks: J={value.objective:.5f}, proven={status['proven_optimal']}", flush=True)
    save_csv(out / "exact_benchmarks.csv", rows)
    save_csv(out / "exact_comparison.csv", comparison)
    save_csv(out / "exact_task_assignments.csv", assignments_rows)
    save_json(out / "exact_routes.json", routes)
    return rows


def run_tradeoff(study, config, profile, out):
    month, seed = profile["test_months"][-1], profile["seeds"][0]
    base = make_problem(study, config, month, max_tasks=profile["static_task_limit"], seed=month)
    weights = base.weights
    rows = []
    for lam in np.linspace(.1, .9, profile["tradeoff_points"]):
        total = weights.priority + weights.information
        sweep = replace(base, weights=replace(weights, priority=total*lam, information=total*(1-lam)))
        result = optimize(sweep, "fixed_dual", Budget(**profile["search_budget"]), seed, capture=False)
        rows.append({"month": month, "seed": seed, "priority_weight_fraction": lam,
                     **result.evaluation.metrics, "evaluations": result.evaluations})
    save_csv(out / "tradeoff.csv", rows)


def run_dynamic(study, config, profile, out, policies):
    budget = Budget(**profile["dynamic_budget"])
    settings = DynamicSettings(**config["dynamic_settings"])
    month = profile["dynamic_month"]
    problem = make_problem(study, config, month, max_tasks=profile["static_task_limit"], seed=month)
    all_metrics, curves, plans, execution, observations, controller_history = [], [], [], [], [], []
    for seed in profile["seeds"]:
        for scenario in profile["dynamic_scenarios"]:
            for strategy in STRATEGIES:
                result = simulate(problem, scenario, strategy, algorithm="ppo_dual",
                                  policy=policies["ppo_dual", seed], seed=seed, interval=config["controller_interval"],
                                  budget=budget, settings=settings)
                identity = {"month": month, "seed": seed, "scenario": scenario, "strategy": strategy,
                            "algorithm": "ppo_dual"}
                all_metrics.append({**identity, **result["metrics"], "event_task": result["event_task"],
                                    "terminal_nodes": str(result["terminal_nodes"]),
                                    "remaining_endurance": str(result["remaining_endurance"])})
                curves.extend({**identity, **x} for x in result["trajectory"])
                controller_history.extend({**identity, **x} for x in result["search_history"])
                for row in result["plans"]:
                    geometry = []
                    for route, start, terminal in zip(row["routes"], row["starts"], row["terminals"]):
                        coords, current = [study.water.coords[start].tolist()], start
                        stops = [problem.tasks[i].node for i in route] + [terminal]
                        for stop in stops:
                            path = study.water.path(current, stop)
                            coords.extend(study.water.coords[path[1:]].tolist())
                            current = stop
                        geometry.append(coords)
                    plans.append({**identity, **row, "path_lonlat": geometry})
                for row in result["executed"]:
                    nodes = study.water.path(row["from_node"], row["to_node"])
                    execution.append({**identity, **row, "path_nodes": nodes,
                                      "path_lonlat": study.water.coords[nodes].tolist()})
                observations.extend({**identity, **x, "cell_id": study.water.nodes.iloc[x["cell"]].cell_id}
                                    for x in result["observations"])
        print(f"Dynamic strategies completed for seed {seed}", flush=True)
    save_csv(out / "dynamic_comparison.csv", all_metrics)
    save_csv(out / "mission_trajectories.csv", curves)
    save_csv(out / "observation_updates.csv", observations)
    save_csv(out / "dynamic_controller_history.csv", controller_history)
    save_json(out / "dynamic_plans.json", plans)
    save_json(out / "executed_routes.json", execution)
    return all_metrics


def overlap_check(out):
    p = Problem((Task("A", 1, (0, 1)), Task("B", 2, (1, 2))),
                (Vessel("One", 0, 0, 10., 20.), Vessel("Two", 0, 0, 10., 20.)),
                np.ones((3, 3))-np.eye(3), np.array([1.,2.,3.]), np.array([.1,.2,.3]))
    result = evaluate(p, ((0,), (1,)))
    assert not result.violations and np.isclose(result.metrics["information_nats"], .6)
    save_json(out / "overlap_validation.json", {"task_sum_priority": 8., "task_sum_information_nats": .8,
                                                "unique_priority": result.metrics["priority_mass"],
                                                "unique_information_nats": result.metrics["information_nats"],
                                                "unique_cells": result.metrics["unique_cells"],
                                                "per_task_marginals": result.stops})


def cached_stage(out, name, files, fingerprint, restart, worker):
    start = perf_counter()
    marker = out / f"stage-{name}.json"
    if not restart and marker.is_file() and all((out / f).is_file() for f in files):
        recorded = json.loads(marker.read_text(encoding="utf-8"))
        if recorded["fingerprint"] == fingerprint:
            print(f"Resumed {name} outputs", flush=True)
            rows = pd.read_csv(out / files[0]).to_dict("records")
            return rows, perf_counter() - start
    marker.unlink(missing_ok=True)
    result = worker()
    seconds = perf_counter() - start
    save_json(marker, {"fingerprint": fingerprint, "runtime_seconds": seconds, "rows": len(result)})
    return result, seconds


def execute(args):
    started = perf_counter()
    out = args.output.resolve() / args.profile
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "figures":
        from .phase2_figures import generate
        print(f"Generated {len(generate(out))} figures in {out/'figures'}", flush=True)
        return
    from .ppo import TEST_MONTHS
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if config["deadline_mode"] not in {"soft", "hard"}:
        raise ValueError("Use a soft or hard deadline mode.")
    profile = config["profiles"][args.profile]
    if not set(profile["test_months"]).union([profile["dynamic_month"]]).issubset(TEST_MONTHS):
        raise ValueError("Use November–December for held-out experiments.")
    data = args.phase1.resolve()
    study = load_study(data)
    key = hashlib.sha256(json.dumps([config, args.profile], sort_keys=True).encode())
    for path in sorted([*PACKAGE.glob("phase2*.py"), PACKAGE / "ppo.py"]):
        if path.stem != "phase2_figures":
            key.update(path.read_bytes())
    for name in sorted(study.tables):
        key.update((data / f"{name}.csv").read_bytes())
    for name in ("graph_nodes.csv", "graph_edges.csv", "deployment_models.json"):
        key.update((data/name).read_bytes())
    fingerprint = key.hexdigest()
    save_json(out / "model_config.json", {"profile": args.profile, "settings": config, "fingerprint": fingerprint,
                                         "phase1_source": str(data), "water_graph_arcs": study.water.kept_arcs,
                                         "land_intersecting_arcs_removed": study.water.removed_arcs,
                                         "coordinates": study.water.coords})
    times = {}
    now = perf_counter()
    policies, training = train_policies(study, config, profile, out, fingerprint, args.restart)
    times["ppo_seconds"] = perf_counter()-now
    if args.stage == "train":
        return
    (out / "pheromones").mkdir(exist_ok=True)
    overlap_check(out)

    def static_and_tradeoff():
        result = run_static(study, config, profile, out, policies)
        run_tradeoff(study, config, profile, out)
        return result

    exact, times["exact_seconds"] = cached_stage(
        out, "exact", ("exact_benchmarks.csv", "exact_routes.json", "exact_comparison.csv",
                       "exact_task_assignments.csv"),
        fingerprint, args.restart, lambda: run_exact(study, config, profile, out, policies))
    archives = [f"pheromones/m{month}-{seed}-{algorithm}.npz"
                for month in profile["test_months"] for seed in profile["seeds"] for algorithm in ALGORITHMS[1:]]
    static, times["static_seconds"] = cached_stage(
        out, "static", ("static_comparison.csv", "routes.json", "convergence.csv", "tradeoff.csv",
                        "task_assignments.csv", "planned_coverage.csv", "ppo_validation.csv", *archives),
        fingerprint, args.restart, static_and_tradeoff)
    dynamic, times["dynamic_seconds"] = cached_stage(
        out, "dynamic", ("dynamic_comparison.csv", "mission_trajectories.csv", "dynamic_plans.json",
                         "observation_updates.csv", "dynamic_controller_history.csv", "executed_routes.json"),
        fingerprint, args.restart, lambda: run_dynamic(study, config, profile, out, policies))
    figures = []
    if args.stage == "all":
        from .phase2_figures import generate
        now = perf_counter()
        figures = generate(out)
        times["figure_seconds"] = perf_counter()-now
    times["total_seconds"] = perf_counter()-started
    save_json(out / "run_summary.json", {
        "profile": args.profile, "times": times, "exact_instances": len(exact),
        "exact_proven": sum(x["proven_optimal"] for x in exact), "static_runs": len(static),
        "dynamic_runs": len(dynamic), "controllers": len(training), "ppo_steps": sum(r["steps"] for r in training),
        "violations": sum(r["violations"] for r in [*exact, *static, *dynamic]),
        "figures": [p.name for p in figures],
    })
    print(f"{args.profile} completed in {times['total_seconds']:.1f} s. Outputs: {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", choices=("train", "evaluate", "all", "figures"), default="all")
    parser.add_argument("--profile", choices=("smoke", "research", "extended"), default="research")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--phase1", type=Path, default=DEFAULT_PHASE1)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--restart", action="store_true")
    with threadpool_limits(limits=1):
        execute(parser.parse_args())


if __name__ == "__main__":
    main()

