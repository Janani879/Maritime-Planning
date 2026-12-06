"""Local MARIS dashboard API backed by checked research data and real solvers."""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from functools import lru_cache
import json
import math
from pathlib import Path
from threading import Event, Lock
from typing import Annotated, Any, Literal
from uuid import uuid4

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .phase2 import assignments, route_geometry
from .phase2_exact import solve_exact
from .phase2_problem import DEFAULT_PHASE1, Weights, load_study
from .phase2_search import ALGORITHMS as REFERENCE_ALGORITHMS, Budget

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "outputs/phase3/v1/research"
REFERENCE = ROOT / "outputs/phase2/v1/research"
FRONTEND = ROOT / "frontend/dist"
CONFIG = Path(__file__).with_name("phase2_config.json")
ALGORITHMS = (*REFERENCE_ALGORITHMS, "aligned_apb", "tuned_dual", "random_dual", "ppo_neighbors", "greedy_multi", "exact")
SCENARIOS = (
    "stable", "emerging_priority", "information_deficit", "vessel_unavailable", "reduced_endurance",
    "deadline_change", "multiple_hotspots", "shifting_hotspot", "increasing_uncertainty",
    "sequential_changes", "service_duration", "delayed_vessel",
)

LAYERS = {
    "spi": "Surveillance priority index",
    "fishing_hours": "AIS fishing effort (h)",
    "unmatched_sar_count": "Unmatched SAR detections",
    "encounter_count": "Vessel encounters",
    "predictive_variance": "Predictive variance",
    "expected_information_gain_nats": "Expected information gain (nats)",
    "persistence": "Temporal persistence",
    "hotspot_fixed": "Priority hotspots",
    "uncertainty": "Observation uncertainty",
}

TABLES = {
    "benchmarks": ("Benchmark library", "phase3", "benchmarks.csv"),
    "static": ("Final baseline comparison", "phase3", "static.csv"),
    "anytime": ("Matched-budget convergence", "phase3", "anytime.csv"),
    "exact": ("Exact benchmarks", "phase3", "exact.csv"),
    "exact_comparison": ("Certified and bound-based gaps", "phase3", "exact_comparison.csv"),
    "statistics": ("Paired statistical comparisons", "phase3", "statistics.csv"),
    "pareto": ("Empirical nondominated plans", "phase3", "pareto.csv"),
    "ablation": ("Component ablations", "phase3", "ablation.csv"),
    "sensitivity": ("Robustness and scalability", "phase3", "sensitivity.csv"),
    "source_ablation": ("Data-source ablation", "phase3", "source_ablation.csv"),
    "aco_sensitivity": ("ACO hyperparameter sensitivity", "phase3", "aco_sensitivity.csv"),
    "priority_ratio": ("High-priority ratio sensitivity", "phase3", "priority_ratio.csv"),
    "task_sensitivity": ("Task generation and routing sensitivity", "phase3", "task_generation_sensitivity.csv"),
    "objective_sensitivity": ("Objective-weight sensitivity", "phase3", "objective_weight_sensitivity.csv"),
    "extra_robustness": ("Spatial missingness and heuristic ablation", "phase3", "extra_robustness.csv"),
    "dynamic": ("Dynamic mission performance", "phase3", "dynamic.csv"),
    "mission_trajectories": ("Dynamic mission trajectories", "phase3", "mission_trajectories.csv"),
    "pheromone_diagnostics": ("Pheromone diagnostics", "phase3", "pheromone_diagnostics.csv"),
    "ppo_training": ("PPO training trajectories", "phase3", "ppo_training.csv"),
    "ppo_validation": ("PPO validation", "phase3", "ppo_validation.csv"),
    "ppo_losses": ("PPO optimizer diagnostics", "phase3", "ppo_losses.csv"),
    "phase2_static": ("Phase 2 reference comparison", "phase2", "static_comparison.csv"),
    "phase2_exact": ("Phase 2 exact benchmarks", "phase2", "exact_benchmarks.csv"),
    "phase2_dynamic": ("Phase 2 mission comparison", "phase2", "dynamic_comparison.csv"),
    "phase2_controller": ("Phase 2 held-out controller actions", "phase2", "convergence.csv"),
    "phase2_ppo_training": ("Phase 2 PPO training", "phase2", "ppo_history.csv"),
    "phase2_ppo_validation": ("Phase 2 PPO validation", "phase2", "ppo_validation.csv"),
    "phase1_comparison": ("Phase 1 spatial model evaluation", "phase1", "comparison.csv"),
    "phase1_robustness": ("Phase 1 spatial robustness", "phase1", "robustness.csv"),
    "phase1_reliability": ("Phase 1 uncertainty reliability", "phase1", "uncertainty_reliability.csv"),
}

DOCS = {
    "methodology": ("Final methodology", "FINAL_METHODOLOGY.md"),
    "methods_reference": ("Phase 1 and 2 methods", "METHODOLOGY.md"),
    "limitations": ("Data and design limitations", "DATA_LIMITATIONS.md"),
    "reproduce": ("Reproduction instructions", "README.md"),
    "report": ("Final project report", "FINAL_PROJECT_REPORT.md"),
    "paper": ("Manuscript draft", "PAPER_DRAFT.md"),
    "contributions": ("Research contributions", "RESEARCH_CONTRIBUTIONS.md"),
    "results": ("Final experimental results", "FINAL_EXPERIMENTAL_RESULTS.md"),
    "tables": ("Publication tables", "FINAL_TABLES.md"),
    "captions": ("Figure captions", "FINAL_FIGURE_CAPTIONS.md"),
    "audit": ("Research audit", "PHASE3_AUDIT.md"),
    "algorithms": ("Formal algorithms", "ALGORITHMS.md"),
}

Month = Annotated[int, Field(ge=1, le=12)]
Epoch = Annotated[int, Field(ge=1, le=15)]
Seed = Annotated[int, Field(ge=0, le=2**31-1)]
CellId = Annotated[str, Field(pattern=r"^r\d{2}c\d{2}$")]
Row = dict[str, Any]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)


class ObjectiveWeights(Input):
    priority: float = Field(.46, ge=0, le=10)
    information: float = Field(.44, ge=0, le=10)
    distance: float = Field(.10, ge=0, le=10)
    lateness: float = Field(.18, ge=0, le=10)

    @model_validator(mode="after")
    def check_weight(self):
        if not any(self.model_dump().values()):
            raise ValueError("Supply at least one nonzero objective weight.")
        return self


class VesselInput(Input):
    name: str = Field(min_length=1, max_length=60)
    start: CellId
    terminal: CellId | None = None
    speed_knots: float = Field(ge=1, le=50)
    endurance_hours: float = Field(gt=0, le=720)


def default_fleet():
    return json.loads(CONFIG.read_text(encoding="utf-8-sig"))["fleet"]


class MissionInput(Input):
    month: Month = 12
    algorithm: str = Field("fixed_dual", max_length=32)
    fleet: list[VesselInput] = Field(default_factory=default_fleet, min_length=1, max_length=8, validate_default=True)
    weights: ObjectiveWeights = Field(default_factory=ObjectiveWeights)
    service_hours: float | None = Field(None, ge=0, le=48)
    deadline_hours: float = Field(20, gt=0, le=720)
    hard_deadlines: bool = False
    iterations: int = Field(9, ge=1, le=200)
    ants: int = Field(5, ge=1, le=100)
    local_evaluations: int = Field(5, ge=0, le=100)
    evaluation_budget: int | None = Field(None, ge=2, le=10000)
    controller_interval: int = Field(3, ge=1, le=40)
    seed: Seed = 42
    policy_seed: Seed | None = None
    benchmark: str | None = Field(None, pattern=r"^[A-Za-z0-9_-]+$", max_length=100)
    noise_multiplier: float = Field(1, gt=0, le=10)
    missingness: float = Field(0, ge=0, le=1)

    @model_validator(mode="after")
    def check_mission(self):
        if len({v.name for v in self.fleet}) != len(self.fleet):
            raise ValueError("Vessel names must be distinct.")
        if self.iterations*(self.ants+self.local_evaluations) > 10000:
            raise ValueError("Use at most 10,000 requested objective evaluations.")
        return self


class ComparisonInput(MissionInput):
    algorithms: list[str] = Field(min_length=2, max_length=6)


class SimulationInput(MissionInput):
    scenario: str = Field("stable", max_length=40)
    strategy: Literal["static", "periodic", "adaptive"] = "adaptive"
    max_epochs: int = Field(6, ge=2, le=16)
    event_epoch: Epoch = 1
    periodic_every: int = Field(2, ge=1, le=15)
    trigger_threshold: float = Field(.09, ge=0, le=1)
    replanning_cost: float = Field(.004, ge=0, le=1)

    @model_validator(mode="after")
    def check_horizon(self):
        if self.event_epoch >= self.max_epochs:
            raise ValueError("The event epoch must precede the mission horizon.")
        return self


class EventInput(Input):
    scenario: str
    epoch: Epoch


class ReplanInput(Input):
    epoch: Epoch


class AdvanceInput(Input):
    epoch: int | None = Field(None, ge=0, le=16)


class SpatialView(BaseModel):
    month: int
    cells: list[Row]
    tasks: list[Row]
    footprints: dict[str, list[str]]
    coastline: list[list[list[float]]]
    layers: dict[str, str]


class Dataset(BaseModel):
    id: str
    label: str
    phase: str
    csv: str
    json_url: str = Field(serialization_alias="json")


class DatasetRows(BaseModel):
    id: str
    label: str
    rows: list[Row]
    total_rows: int
    offset: int = 0


class Figure(BaseModel):
    id: str
    title: str
    caption: str = ""
    png: str
    pdf: str | None = None
    svg: str | None = None
    provenance: str
    group: str = "main"


class JobResult(BaseModel):
    model_config = ConfigDict(extra="allow")
    metrics: Row = Field(default_factory=dict)
    routes: list[Row] = Field(default_factory=list)
    assignments: list[Row] = Field(default_factory=list)
    convergence: list[Row] = Field(default_factory=list)
    pheromones: list[Row] = Field(default_factory=list)
    trajectory: list[Row] = Field(default_factory=list)
    plans: list[Row] = Field(default_factory=list)
    executed: list[Row] = Field(default_factory=list)
    observations: list[Row] = Field(default_factory=list)


class JobStatus(BaseModel):
    id: str
    kind: Literal["optimize", "simulate", "compare"]
    status: Literal["queued", "running", "completed", "failed", "cancelled"]
    progress: float
    result: JobResult | None = None
    error: str | None = None


class SimulationFrame(BaseModel):
    id: str
    epoch: int
    maximum_epoch: int
    metrics: Row | None
    executed: list[Row]
    observations: list[Row]
    plans: list[Row]
    vessels: list[Row]
    spatial_updates: list[Row] = Field(default_factory=list)
    planned: list[Row] = Field(default_factory=list)
    cancelled: list[Row] = Field(default_factory=list)
    events: list[Row] = Field(default_factory=list)


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def rows(frame):
    return json.loads(frame.to_json(orient="records", double_precision=12))


@lru_cache(maxsize=32)
def dataset_table(path, version):
    return pd.read_csv(path)


@lru_cache(maxsize=1)
def coastline() -> list[list[list[float]]]:
    """Clip the same locally cached Natural Earth land data used for route validation."""
    import cartopy
    import shapely
    from cartopy.io.shapereader import Reader

    folder = Path("shapefiles/natural_earth/physical/ne_10m_land.shp")
    mask = shapely.box(64.4, 7.4, 76.6, 22.6)
    candidates = [Path(cartopy.config[key]) / folder for key in ("data_dir", "pre_existing_data_dir")]
    source = next((path for path in candidates if path.is_file()), None)
    if source is None:
        return []
    with_land = Reader(source)
    try:
        polygons = [shapely.intersection(g, mask) for g in with_land.geometries() if g.intersects(mask)]
    finally:
        with_land.close()

    def parts(g):
        if g.geom_type == "Polygon" and not g.is_empty:
            yield [list(x) for x in g.simplify(.015, preserve_topology=True).exterior.coords]
        elif hasattr(g, "geoms"):
            for sub in g.geoms:
                yield from parts(sub)

    return [ring for g in polygons for ring in parts(g)]


@dataclass
class Job:
    kind: str
    request: MissionInput
    id: str = field(default_factory=lambda: uuid4().hex)
    status: str = "queued"
    progress: float = 0.
    result: dict | None = None
    error: str | None = None
    cancelled: Event = field(default_factory=Event)
    cursor: int = -1
    timeline: dict[int, str] = field(default_factory=dict)
    forced: tuple[int, ...] = ()
    parent: tuple[int, list[Row]] | None = None

    def public(self):
        return {"id": self.id, "kind": self.kind, "status": self.status, "progress": self.progress,
                "result": self.result, "error": self.error}


class JobQueue:
    def __init__(self, workers=2, capacity=12):
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="maris")
        self.capacity = capacity
        self.jobs: OrderedDict[str, Job] = OrderedDict()
        self.lock = Lock()

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)

    def get(self, key):
        with self.lock:
            job = self.jobs.get(key)
            if job is None:
                raise HTTPException(404, "Unknown or expired job.")
            return job

    def status(self, job):
        with self.lock:
            return job.public()

    def stop(self, job):
        with self.lock:
            if job.status in ("queued", "running"):
                job.cancelled.set()
                job.status = "cancelled"
            return job.public()

    def submit(self, job, function):
        with self.lock:
            active = sum(j.status in ("queued", "running") for j in self.jobs.values())
            if active >= self.capacity:
                raise HTTPException(429, "The local optimization queue is full.")
            if len(self.jobs) >= 60:
                oldest = next(k for k, j in self.jobs.items() if j.status not in ("queued", "running"))
                del self.jobs[oldest]
            self.jobs[job.id] = job
            started = job.public()

        def progress(value):
            with self.lock:
                if not job.cancelled.is_set():
                    job.progress = max(job.progress, min(.99, max(0., float(value))))

        def run():
            with self.lock:
                if job.cancelled.is_set():
                    return
                job.status = "running"
            try:
                payload = json_safe(function(progress, job.cancelled.is_set))
            except Exception as error:
                with self.lock:
                    if not job.cancelled.is_set():
                        job.error = str(error) or type(error).__name__
                        job.status = "failed"
            else:
                with self.lock:
                    if not job.cancelled.is_set():
                        job.result = payload
                        job.progress = 1.
                        job.status = "completed"

        self.pool.submit(run)
        return started


class Engine:
    def __init__(self, phase1, reference, research):
        self.phase1, self.reference, self.research = map(Path, (phase1, reference, research))

    @property
    def study(self):
        return load_study(self.phase1.resolve())

    @lru_cache(maxsize=12)
    def spatial(self, month):
        by = ["month", "cell_id"]
        names = ("monthly_spi", "predictive_information", "monthly_uncertainty", "temporal_persistence")
        try:
            study = self.study
        except (ValueError, OSError) as error:
            raise HTTPException(503, f"Processed spatial data are unavailable: {error}") from error
        frame = study.tables[names[0]].loc[lambda x: x.month.eq(month)].copy()
        for name in names[1:]:
            right = study.tables[name].loc[lambda x: x.month.eq(month)]
            selected = by + [c for c in right.columns if c not in frame]
            frame = frame.merge(right[selected], on=by, validate="one_to_one")
        task = study.tables["patrol_tasks"].loc[lambda x: x.month.eq(month)]
        mapping = study.tables["task_cell_mapping"].loc[lambda x: x.month.eq(month)&x.inside_footprint]
        footprints = {name: group.cell_id.tolist() for name, group in mapping.groupby("task_id")}
        return {"month": month, "cells": rows(frame), "tasks": rows(task), "footprints": footprints,
                "coastline": coastline(), "layers": LAYERS}

    def datasets(self):
        roots = {"phase1": self.phase1, "phase2": self.reference, "phase3": self.research}
        for key, (label, phase, filename) in TABLES.items():
            path = roots[phase] / filename
            if path.is_file():
                yield key, label, phase, path

    def dataset(self, target):
        for key, label, phase, path in self.datasets():
            if key == target:
                return label, phase, path
        raise HTTPException(404, "Research dataset is unavailable.")

    def check(self, request, algorithms, *, simulation=False):
        if any(a not in ALGORITHMS for a in algorithms):
            raise HTTPException(422, "Select an available algorithm.")
        if simulation and "exact" in algorithms:
            raise HTTPException(422, "Use a heuristic for rolling-horizon simulation.")
        if simulation and request.scenario not in SCENARIOS:
            raise HTTPException(422, "Select an available simulation event.")
        if simulation and request.scenario == "sequential_changes" and request.event_epoch + 1 >= request.max_epochs:
            raise HTTPException(422, "The sequential event requires two epochs inside the horizon.")
        if request.benchmark:
            try:
                self.benchmark_problem(request)
            except FileNotFoundError as error:
                raise HTTPException(503, "The frozen benchmark manifest is not available.") from error
            except ValueError as error:
                raise HTTPException(422, str(error)) from error
            return
        try:
            field_ids = self.study.water.ids
        except (ValueError, OSError) as error:
            raise HTTPException(503, f"Processed research input is unavailable: {error}") from error
        unknown = {v.start for v in request.fleet if v.start not in field_ids}
        unknown |= {v.terminal for v in request.fleet if v.terminal and v.terminal not in field_ids}
        if unknown:
            raise HTTPException(422, f"Unknown marine grid cells: {', '.join(sorted(unknown))}.")
        for vessel in request.fleet:
            direct = self.study.water.distance[field_ids[vessel.start], field_ids[vessel.terminal or vessel.start]]
            if direct > 1.852*vessel.speed_knots*vessel.endurance_hours + 1e-8:
                raise HTTPException(422, f"{vessel.name} cannot reach its terminal within the stated endurance.")

    def problem(self, request):
        weights = Weights(**request.weights.model_dump())
        if request.benchmark:
            problem = self.benchmark_problem(request)
            return replace(problem, weights=weights)
        else:
            fleet = [{**v.model_dump(exclude_none=True)} for v in request.fleet]
            problem = self.study.problem(request.month, fleet, weights, hard_deadlines=request.hard_deadlines,
                deadline_hours=request.deadline_hours, noise_multiplier=request.noise_multiplier,
                missingness=request.missingness, seed=request.seed)
        tasks = tuple(replace(t, service=request.service_hours) for t in problem.tasks) if request.service_hours is not None else problem.tasks
        return replace(problem, tasks=tasks, weights=weights, hard_deadlines=request.hard_deadlines)

    def benchmark_problem(self, request):
        from .phase3_benchmarks import load_benchmark
        return load_benchmark(request.benchmark, self.research, self.study)

    def available_policies(self):
        final = self.research / "policy_manifest.json"
        reference = self.reference / "ppo_training.json"
        available = []
        for name, file in (("phase3", final), ("phase2", reference)):
            if not file.is_file():
                continue
            try:
                data = json.loads(file.read_text(encoding="utf-8-sig"))
                records = data if isinstance(data, list) else data.get("policies", [])
                for row in records:
                    relative = Path(row["checkpoint"])
                    scope = file.parent.resolve()
                    model = relative.resolve() if relative.is_absolute() else (scope / relative).resolve()
                    if not model.is_file() and relative.parts and relative.parts[0] == "outputs":
                        model = (ROOT / relative).resolve()
                    if model.is_relative_to(scope) and model.is_file() and model.suffix == ".zip":
                        available.append({"phase": name, "variant": row["variant"], "path": model,
                                          "seed": int(row["seed"]), "steps": int(row.get("steps", 0))})
            except (KeyError, OSError, ValueError):
                continue
        return available

    @lru_cache(maxsize=8)
    def load_policy(self, path, variant, phase):
        from .ppo import PPO, controller
        model = PPO.load(path, device="cpu")
        if phase == "phase3":
            from .phase3_ppo import controller
            return controller(model, variant)
        return controller(model, variant != "ppo_no_gat")

    def policy(self, algorithm, seed):
        if not algorithm.startswith("ppo_"):
            return None, None
        models = [r for r in self.available_policies() if r["variant"] == algorithm and (seed is None or r["seed"] == seed)]
        if not models:
            raise ValueError(f"No saved {algorithm} policy matches the requested training seed.")
        chosen = min(models, key=lambda m: (m["phase"] != "phase3", -m["steps"], m["seed"]))
        return self.load_policy(chosen["path"], algorithm, chosen["phase"]), {
            **{k: v for k, v in chosen.items() if k != "path"}, "checkpoint": chosen["path"].name,
        }

    def protocol(self, algorithm):
        from .phase2_search import Parameters
        from .phase3_search import Mechanism

        file = self.research / "manifests/protocol.json"
        configuration = json.loads(file.read_text(encoding="utf-8-sig")) if file.is_file() else {}
        mechanics = Mechanism(**configuration.get("mechanism", {}))
        parameters = Parameters(**configuration.get("fixed_parameters", {})) if algorithm == "tuned_dual" else None
        return mechanics, parameters

    @staticmethod
    def budget(request):
        return Budget(iterations=request.iterations, ants=request.ants,
                      local_evaluations=request.local_evaluations, history_every=max(1, request.iterations//20))

    def optimize(self, request, progress, cancel):
        problem = self.problem(request)
        algorithm = request.algorithm
        policy, policy_info = self.policy(algorithm, request.policy_seed)
        progress(.03)
        if algorithm == "exact":
            _, outcome, certificate = solve_exact(problem, time_limit=20.)
            outputs = {"convergence": [], "pheromones": [], "certificate": certificate}
            runtime = certificate.get("runtime_seconds")
        else:
            from .phase3_search import optimize

            state_log = []
            if policy is not None:
                from .phase3_ppo import prepare_state, state
                from .ppo import encode_state

                prepare_state(problem, self.study.water)
                tuned_policy = policy

                def policy(search):
                    action = tuned_policy(search)
                    inputs = state(search, algorithm) if policy_info["phase"] == "phase3" else encode_state(
                        search, use_gat=algorithm != "ppo_no_gat")
                    state_log.append({"iteration": search.iteration, "evaluations": search.evaluations,
                                      "features": inputs, **vars(action)})
                    return action

            mechanism, parameters = self.protocol(algorithm)
            result = optimize(problem, algorithm, self.budget(request), request.seed,
                              evaluation_budget=request.evaluation_budget, policy=policy,
                              interval=request.controller_interval, capture=True, progress=progress, cancel=cancel,
                              mechanism=mechanism, parameters=parameters)
            outcome = result.evaluation
            runtime = result.runtime
            history = {item["iteration"]: item for item in result.convergence}
            outputs = {"convergence": result.convergence, "pheromones": [
                {"iteration": i, "priority": priority, "information": information,
                 "mixing": history.get(i, {}).get("mixing", .55)}
                for i, priority, information in result.pheromones],
                "evaluations": result.evaluations, "native_objective": result.native_objective,
                "anytime": getattr(result, "anytime", []), "states": state_log,
            }
        water = self.study.water
        ordered = defaultdict(int)
        route_rows = route_geometry(problem, water, outcome, {})
        for route in route_rows:
            if route["task"] is not None:
                ordered[route["vessel"]] += 1
                route["stop_number"] = ordered[route["vessel"]]
        assn = assignments(problem, water, outcome, {})
        for item, task in zip(assn, problem.tasks):
            item.update({"latitude": float(water.coords[task.node, 1]), "longitude": float(water.coords[task.node, 0]),
                         "cells": water.nodes.iloc[list(task.cells)].cell_id.tolist(),
                         "service_hours": task.service})
        fleet = []
        for index, vessel in enumerate(problem.vessels):
            selected = [r for r in route_rows if r["vessel"] == index]
            effort = sum(r["travel_hours"] for r in selected) + sum(
                r["service_hours"] for r in outcome.stops if r["vessel"] == index)
            fleet.append({"vessel": index, "name": vessel.name, "endurance_hours": vessel.endurance,
                          "remaining_endurance": vessel.endurance-effort,
                          "utilization": effort/vessel.endurance,
                          "returned_to_depot": bool(selected and selected[-1]["to_node"] == vessel.terminal),
                          "start": water.nodes.iloc[vessel.start].cell_id,
                          "terminal": water.nodes.iloc[vessel.terminal].cell_id})
        return {**outputs, "metrics": {**outcome.metrics, "runtime_seconds": runtime},
                "routes": route_rows, "assignments": assn,
                "covered_cells": water.nodes.iloc[np.flatnonzero(outcome.covered)].cell_id.tolist(),
                "fleet": fleet, "violations": list(outcome.violations),
                "arc_labels": [t.name for t in problem.tasks]+[label for v in problem.vessels
                              for label in (f"{v.name} start", f"{v.name} terminal")],
                "month": problem.month, "algorithm": algorithm, "policy": policy_info,
                "seed": request.seed, "benchmark": request.benchmark,
                "provenance": "Interactive optimization using saved Phase 1 inputs"}

    def simulate(self, job, progress, cancel):
        from .phase2_dynamic import DynamicSettings
        from .phase3_dynamic import simulate

        request = job.request
        assert isinstance(request, SimulationInput)
        problem = self.problem(request)
        policy, policy_info = self.policy(request.algorithm, request.policy_seed)
        settings = DynamicSettings(max_epochs=request.max_epochs, event_epoch=request.event_epoch,
            periodic_every=request.periodic_every, trigger_threshold=request.trigger_threshold,
            replanning_cost=request.replanning_cost)
        progress(.05)
        water = self.study.water
        mechanism, parameters = self.protocol(request.algorithm)
        result = simulate(problem, request.scenario, request.strategy, algorithm=request.algorithm,
                          policy=policy, seed=request.seed, interval=request.controller_interval,
                          budget=self.budget(request), settings=settings,
                          schedule=[{"epoch": epoch, "scenario": code} for epoch, code in sorted(job.timeline.items())],
                          forced_epochs=job.forced, progress=progress, cancel=cancel, water=water,
                          mechanism=mechanism, parameters=parameters, evaluation_budget=request.evaluation_budget)
        for record in result["executed"]:
            nodes = water.path(record["from_node"], record["to_node"])
            record["path_nodes"] = nodes
            record["path_lonlat"] = water.coords[nodes].tolist()
        if job.parent:
            epoch, executed = job.parent
            prefix = [leg for leg in result["executed"] if leg["epoch"] < epoch]
            if json_safe(prefix) != executed:
                raise RuntimeError("The new run did not preserve its executed route prefix.")
        def remaining_geometry(routes, starts, terminals):
            geometry = []
            stopped = []
            segments = []
            for k, route in enumerate(routes):
                current = starts[k]
                coordinates = [water.coords[current].tolist()]
                visits = []
                for task_id in [*route, None]:
                    node = problem.tasks[task_id].node if task_id is not None else terminals[k]
                    path = water.path(current, node)
                    coordinates.extend(water.coords[path[1:]].tolist())
                    task_name = problem.tasks[task_id].name if task_id is not None else None
                    segments.append({"vessel": k, "task_id": task_name,
                                     "path_lonlat": water.coords[path].tolist()})
                    current = node
                    if task_id is not None:
                        visits.append(task_name)
                geometry.append(coordinates)
                stopped.append(visits)
            return geometry, stopped, segments

        for plan in result["plans"]:
            plan["path_lonlat"], plan["stops"], plan["segments"] = remaining_geometry(
                plan["routes"], plan["starts"], plan["terminals"])
        cell_ids = water.nodes.cell_id.tolist()
        result["cell_ids"] = cell_ids
        for state in result["states"]:
            state["path_lonlat"], state["stops"], state["segments"] = remaining_geometry(
                state["remaining"], state["positions"], [v.terminal for v in problem.vessels])
            state["position_lonlat"] = water.coords[state["positions"]].tolist()
        for event in result.get("events", []):
            event["affected_cell_ids"] = [cell_ids[i] for i in event["affected_cells"]]
        for observation in result["observations"]:
            cell = int(observation["cell"])
            observation["cell_id"] = water.nodes.iloc[cell].cell_id
            observation["longitude"], observation["latitude"] = water.coords[cell].tolist()
            observation["posterior_information_nats"] = .5*math.log1p(observation["posterior_variance"]/problem.noise[cell])
        result["fleet"] = [{"vessel": i, "name": v.name, "start": water.nodes.iloc[v.start].cell_id,
                            "longitude": float(water.coords[v.start, 0]), "latitude": float(water.coords[v.start, 1]),
                            "endurance_hours": v.endurance} for i, v in enumerate(problem.vessels)]
        result["convergence"] = result.pop("search_history", [])
        result["policy"] = policy_info
        result["month"], result["algorithm"], result["benchmark"] = problem.month, request.algorithm, request.benchmark
        result["provenance"] = "Research simulation with seeded observations and configurable shocks"
        return result



    def demo(self, month):
        path = self.reference / "static_comparison.csv"
        if not path.is_file():
            raise HTTPException(404, "The saved reference mission is unavailable.")
        table = pd.read_csv(path)
        chosen = table.loc[table.month.eq(month) & table.algorithm.eq("fixed_dual")].sort_values("seed").head(1)
        if chosen.empty:
            raise HTTPException(404, "No saved reference mission for this month.")
        metrics = rows(chosen)[0]
        seed, algorithm = metrics["seed"], metrics["algorithm"]

        def same(record):
            return record["month"] == month and record["seed"] == seed and record["algorithm"] == algorithm

        legs = self.reference / "routes.json"
        routes = [x for x in json.loads(legs.read_text(encoding="utf-8")) if same(x)] if legs.is_file() else []
        points = self.reference / "task_assignments.csv"
        tasks = [x for x in rows(pd.read_csv(points)) if same(x)] if points.is_file() else []
        return {"month": month, "algorithm": algorithm, "seed": seed, "metrics": metrics, "routes": routes,
                "assignments": tasks, "provenance": "Saved Phase 2 held-out mission"}

    def figure_catalog(self):
        for phase, root in (("phase3", self.research), ("phase2", self.reference), ("phase1", self.phase1)):
            directory = root / "figures"
            manifest = root / "figure_manifest.json"
            lookup = {}
            if manifest.is_file():
                try:
                    source = json.loads(manifest.read_text(encoding="utf-8-sig"))
                    records = source if isinstance(source, list) else source.get("figures", [])
                    for row in records:
                        for key in ("id", "png", "file", "stem"):
                            if key in row:
                                lookup[Path(row[key]).stem] = row
                        if row.get("files", {}).get("png"):
                            lookup[Path(row["files"]["png"]).stem] = row
                except (ValueError, KeyError, OSError):
                    pass
            caption_file = ROOT / ("FINAL_FIGURE_CAPTIONS.md" if phase == "phase3" else "FIGURE_CAPTIONS.md")
            caption_markdown = caption_file.read_text(encoding="utf-8-sig") if caption_file.exists() else ""
            for png in sorted(directory.rglob("*.png")):
                details = lookup.get(png.stem, {})
                caption = details.get("caption", "")
                if not caption:
                    caption = next((line.strip() for line in caption_markdown.splitlines()
                                    if f"(\x60{png.stem}\x60)" in line), "")
                title = details.get("title") or png.stem.lstrip("0123456789_-").replace("_", " ").capitalize()
                group = png.parent.name if png.parent != directory else "reference"
                key = f"{phase}-{png.stem}"
                files = {fmt: png.with_suffix(f".{fmt}") for fmt in ("png", "pdf", "svg")
                         if png.with_suffix(f".{fmt}").is_file()}
                urls = {kind: f"/api/figures/{key}/{kind}" for kind in files}
                yield Figure(id=key, title=title, caption=caption, group=details.get("tier", group),
                             provenance=f"{phase.replace('phase', 'Phase ')} saved research", **urls), files


def create_app(*, phase1=DEFAULT_PHASE1, reference=REFERENCE, research=RESEARCH, frontend=FRONTEND):
    engine = Engine(phase1, reference, research)
    queue = JobQueue()

    @asynccontextmanager
    async def lifespan(_):
        yield
        queue.close()

    api = FastAPI(title="MARIS research dashboard", version="1.0", lifespan=lifespan)
    api.state.jobs = queue
    api.state.engine = engine

    @api.exception_handler(RequestValidationError)
    async def invalid_request(_, error):
        return JSONResponse(status_code=422, content={"detail": jsonable_encoder(json_safe(error.errors()))})

    def month_inventory():
        available = (engine.phase1 / "monthly_spi.csv").is_file()
        try:
            task_months = list(engine.study.months) if available else []
        except (ValueError, OSError):
            available, task_months = False, []
        return {"months": list(range(1, 13)) if available else [], "task_months": task_months}

    @api.get("/api/health")
    def health():
        return {"status": "ready", "phase1": engine.phase1.is_dir(), "phase3": engine.research.is_dir()}

    @api.get("/api/meta")
    def meta():
        profile = json.loads(CONFIG.read_text(encoding="utf-8-sig"))
        policies = engine.available_policies()
        return {**month_inventory(),
                "algorithms": list(ALGORITHMS), "available_policies": sorted({m["variant"] for m in policies}),
                "fleet": profile["fleet"], "weights": profile["weights"], "layers": LAYERS,
                "layer_units": {"spi": "index", "fishing_hours": "h", "unmatched_sar_count": "detections",
                                "encounter_count": "events", "expected_information_gain_nats": "nats"},
                "scenarios": list(SCENARIOS), "strategies": ["static", "periodic", "adaptive"],
                "phase3": (engine.research / "static.csv").is_file(),
                "docs": [{"id": key, "label": label} for key, (label, name) in DOCS.items() if (ROOT / name).is_file()]}

    @api.get("/api/months")
    def months():
        return month_inventory()

    @api.get("/api/layers")
    def layers():
        return {"layers": LAYERS}

    @api.get("/api/fleet")
    def fleet():
        return {"fleet": default_fleet()}

    @api.get("/api/algorithms")
    def algorithms():
        return {"algorithms": list(ALGORITHMS), "policy_options": [
            {k: v for k, v in item.items() if k != "path"} for item in engine.available_policies()]}

    @api.get("/api/spatial/{month}", response_model=SpatialView)
    def spatial(month: Month):
        return engine.spatial(month)

    @api.get("/api/spatial/{month}/cells/{cell_id}")
    def cell(month: Month, cell_id: CellId):
        view = engine.spatial(month)
        item = next((row for row in view["cells"] if row["cell_id"] == cell_id), None)
        if item is None:
            raise HTTPException(404, "Marine grid cell unavailable.")
        return {**item, "tasks": [t for t, cells in view["footprints"].items() if cell_id in cells]}

    @api.get("/api/tasks/{month}")
    def tasks(month: Month):
        view = engine.spatial(month)
        return {"month": month, "tasks": view["tasks"], "footprints": view["footprints"]}

    @api.get("/api/demo")
    def demo(month: Month = 12):
        return engine.demo(month)

    @api.post("/api/jobs/optimize", status_code=202, response_model=JobStatus)
    def optimize(request: MissionInput):
        engine.check(request, [request.algorithm])
        return queue.submit(Job("optimize", request), lambda progress, cancel: engine.optimize(request, progress, cancel))

    @api.post("/api/jobs/compare", status_code=202, response_model=JobStatus)
    def compare(request: ComparisonInput):
        engine.check(request, request.algorithms)
        if len(set(request.algorithms)) != len(request.algorithms):
            raise HTTPException(422, "Select distinct algorithms.")
        params = request.model_dump(exclude={"algorithms"})

        def run(progress, cancel):
            comparisons = []
            for index, method in enumerate(request.algorithms):
                if cancel():
                    break
                def move(value):
                    progress((index+value)/len(request.algorithms))
                item = MissionInput(**{**params, "algorithm": method})
                comparisons.append(engine.optimize(item, move, cancel))
            return {"comparisons": comparisons, "provenance": "Interactive paired comparison"}

        return queue.submit(Job("compare", request), run)

    def submit_simulation(job):
        return queue.submit(job, lambda progress, cancel: engine.simulate(job, progress, cancel))

    @api.post("/api/jobs/simulate", status_code=202, response_model=JobStatus)
    def simulate(request: SimulationInput):
        from .phase3_dynamic import default_schedule

        engine.check(request, [request.algorithm], simulation=True)
        timeline = {item["epoch"]: item["scenario"] for item in default_schedule(request.scenario, request.event_epoch)}
        return submit_simulation(Job("simulate", request, timeline=timeline))

    @api.get("/api/jobs/{job_id}", response_model=JobStatus)
    def status(job_id: str):
        return queue.status(queue.get(job_id))

    @api.delete("/api/jobs/{job_id}", response_model=JobStatus)
    def stop(job_id: str):
        return queue.stop(queue.get(job_id))

    def available_job(job_id, kind=None):
        job = queue.get(job_id)
        if kind and job.kind != kind:
            raise HTTPException(409, "This job has a different mission type.")
        if job.status != "completed" or job.result is None:
            raise HTTPException(409, "Wait for the job to complete.")
        return job

    def result_part(job_id, field):
        job = available_job(job_id)
        return {"id": job.id, field: job.result.get(field, [])}

    @api.get("/api/jobs/{job_id}/routes")
    def routes(job_id: str):
        job = available_job(job_id)
        if job.kind == "simulate":
            return {"id": job.id, "routes": job.result["executed"], "plans": job.result["plans"]}
        return result_part(job_id, "routes")

    @api.get("/api/jobs/{job_id}/pheromones")
    def pheromones(job_id: str):
        return result_part(job_id, "pheromones")

    @api.get("/api/jobs/{job_id}/actions")
    def actions(job_id: str):
        job = available_job(job_id)
        return {"id": job.id, "convergence": job.result.get("convergence", []),
                "states": job.result.get("states", []), "policy": job.result.get("policy")}

    def playback(job, epoch):
        result = job.result
        moments = result["trajectory"]
        maximum = int(moments[-1]["epoch"]) if moments else 0
        current = min(epoch, maximum)
        legs = [leg for leg in result["executed"] if leg["epoch"] <= current]
        observations = [e for e in result["observations"] if e["epoch"] <= current]
        plans = result["plans"]
        latest = [plan for plan in plans if plan["epoch"] <= max(0, current)]
        positions = {v["vessel"]: v.copy() for v in result["fleet"]}
        for leg in legs:
            point = leg["path_lonlat"][-1]
            positions[leg["vessel"]].update(longitude=point[0], latitude=point[1],
                                           remaining_endurance=leg["remaining_endurance"])
        epochs = result.get("states", [])
        epoch_state = next((x for x in reversed(epochs) if x["epoch"] <= current), None)
        updates = []
        planned = []
        if epoch_state is not None:
            updates = [{"cell_id": cell_id, "spi": priority, "expected_information_gain_nats": information}
                       for cell_id, priority, information in zip(
                           result["cell_ids"], epoch_state["priority"], epoch_state["information"])]
            if current < maximum:
                planned = epoch_state["segments"]
                for k, point in enumerate(epoch_state["position_lonlat"]):
                    positions[k].update(longitude=point[0], latitude=point[1],
                                        remaining_endurance=epoch_state["remaining_endurance"][k])
            else:
                for k, remaining in enumerate(result["remaining_endurance"]):
                    positions[k]["remaining_endurance"] = remaining
        state = next((x for x in reversed(moments) if x["epoch"] <= current), None)
        cancelled = []
        for plan in latest:
            prior = next((x for x in reversed(epochs) if x["epoch"] < plan["epoch"]), None)
            if prior:
                retained = {(leg["vessel"], leg["task_id"]) for leg in plan["segments"]}
                cancelled.extend({**leg, "epoch": plan["epoch"]} for leg in prior["segments"]
                                 if leg["task_id"] and (leg["vessel"], leg["task_id"]) not in retained)
        return {"id": job.id, "epoch": current, "maximum_epoch": maximum, "metrics": state,
                "executed": legs, "observations": observations, "plans": latest[-1:], "vessels": list(positions.values()),
                "spatial_updates": updates, "planned": planned, "cancelled": cancelled,
                "events": [x for x in result.get("events", []) if x["epoch"] <= current]}

    @api.get("/api/jobs/{job_id}/state", response_model=SimulationFrame)
    def state(job_id: str, epoch: int = Query(-1, ge=-1, le=16)):
        return playback(available_job(job_id, "simulate"), epoch)

    @api.post("/api/jobs/{job_id}/advance", response_model=SimulationFrame)
    def advance(job_id: str, request: AdvanceInput = AdvanceInput()):
        job = available_job(job_id, "simulate")
        with queue.lock:
            value = playback(job, job.cursor+1 if request.epoch is None else request.epoch)
            job.cursor = value["epoch"]
            return value

    def branch(job, epoch, *, scenario=None, force=False):
        request = job.request
        if epoch >= request.max_epochs:
            raise HTTPException(422, "The requested epoch is outside the mission horizon.")
        if epoch > max(x["epoch"] for x in job.result["trajectory"]):
            raise HTTPException(422, "The vessel mission has already ended by that epoch.")
        timeline = job.timeline.copy()
        if scenario is not None:
            timeline = {i: code for i, code in timeline.items() if i < epoch}
            if scenario == "sequential_changes":
                if epoch + 1 >= request.max_epochs:
                    raise HTTPException(422, "The sequential event requires two epochs inside the horizon.")
                timeline[epoch], timeline[epoch+1] = "emerging_priority", "information_deficit"
            elif scenario != "stable":
                timeline[epoch] = scenario
        if len(timeline) > 3:
            raise HTTPException(422, "At most three events can be scheduled in one mission.")
        forced = tuple(sorted({*job.forced, epoch})) if force else job.forced
        prefix = [leg for leg in job.result["executed"] if leg["epoch"] < epoch]
        return submit_simulation(Job("simulate", request, timeline=timeline, forced=forced,
                                     parent=(epoch, prefix)))

    @api.post("/api/jobs/{job_id}/event", status_code=202, response_model=JobStatus)
    def event(job_id: str, request: EventInput):
        if request.scenario not in SCENARIOS:
            raise HTTPException(422, "Unknown simulation event.")
        return branch(available_job(job_id, "simulate"), request.epoch, scenario=request.scenario)

    @api.post("/api/jobs/{job_id}/replan", status_code=202, response_model=JobStatus)
    def replan(job_id: str, request: ReplanInput):
        return branch(available_job(job_id, "simulate"), request.epoch, force=True)

    @api.get("/api/research")
    def research_index():
        return {"datasets": [Dataset(id=key, label=label, phase=phase, csv=f"/api/download/{key}.csv",
                                     json_url=f"/api/download/{key}.json")
                             for key, label, phase, _ in engine.datasets()]}

    @api.get("/api/research/{dataset}", response_model=DatasetRows)
    def research_data(dataset: str, offset: int = Query(0, ge=0), limit: int = Query(20000, ge=1, le=50000)):
        label, _, path = engine.dataset(dataset)
        table = dataset_table(path, path.stat().st_mtime_ns)
        return {"id": dataset, "label": label, "rows": rows(table.iloc[offset:offset+limit]),
                "total_rows": len(table), "offset": offset}

    @api.get("/api/download/{artifact}.{extension}")
    def download(artifact: str, extension: Literal["csv", "json"]):
        _, _, path = engine.dataset(artifact)
        if extension == "csv":
            return FileResponse(path, media_type="text/csv", filename=path.name)
        return Response(dataset_table(path, path.stat().st_mtime_ns).to_json(orient="records", double_precision=12), media_type="application/json",
                        headers={"Content-Disposition": f'attachment; filename="{artifact}.json"'})

    @api.get("/api/figures")
    def figures():
        return {"figures": [item for item, _ in engine.figure_catalog()]}

    @api.get("/api/figures/{figure_id}/{extension}")
    def figure(figure_id: str, extension: Literal["png", "pdf", "svg"], download: bool = False):
        for item, files in engine.figure_catalog():
            if item.id == figure_id and extension in files:
                path = files[extension]
                return FileResponse(path, filename=path.name if download else None,
                    media_type={"png": "image/png", "pdf": "application/pdf", "svg": "image/svg+xml"}[extension])
        raise HTTPException(404, "Figure format is unavailable.")

    @api.get("/api/docs/{document}")
    def docs(document: str):
        entry = DOCS.get(document)
        if entry is None or not (ROOT / entry[1]).is_file():
            raise HTTPException(404, "Research document is unavailable.")
        return {"id": document, "title": entry[0], "text": (ROOT / entry[1]).read_text(encoding="utf-8-sig")}

    if Path(frontend, "index.html").is_file():
        api.mount("/", StaticFiles(directory=frontend, html=True), name="dashboard")
    else:
        @api.get("/", response_class=HTMLResponse, include_in_schema=False)
        def root():
            return '<main><h1>MARIS API</h1><p>Build the local dashboard to serve it here.</p><a href="/docs">API documentation</a></main>'

    return api


app = create_app()

