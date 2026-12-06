"""Phase 2 problem, water distances, data handoff and common evaluator."""
from dataclasses import dataclass, field, replace
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

EPS = 1e-8
DEFAULT_PHASE1 = Path(__file__).resolve().parents[1] / "spatial_intelligence/outputs/phase1/research"


def knots_to_kmh(knots):
    if not np.isfinite(knots) or knots <= 0:
        raise ValueError("Vessel speed in knots must be positive and finite.")
    return 1.852 * knots


def ratio(value, reference):
    return value / reference if reference > EPS else 0.0


@dataclass(frozen=True)
class Weights:
    priority: float = .46
    information: float = .44
    distance: float = .10
    lateness: float = .18

    def __post_init__(self):
        if any(not np.isfinite(x) or x < 0 for x in vars(self).values()):
            raise ValueError("Objective weights must be finite and nonnegative.")


@dataclass(frozen=True)
class Vessel:
    name: str
    start: int
    terminal: int
    speed_knots: float
    endurance: float
    available_at: float = 0.

    @property
    def speed(self):
        return knots_to_kmh(self.speed_knots)


@dataclass(frozen=True)
class Task:
    name: str
    node: int
    cells: tuple[int, ...]
    service: float = 2.
    deadline: float = 24.
    high: bool = False
    category: str = "information"


@dataclass(frozen=True)
class Reference:
    priority: float
    information: float
    distance: float
    lateness_hours: float
    lateness_tasks: int


@dataclass
class Problem:
    tasks: tuple[Task, ...]
    vessels: tuple[Vessel, ...]
    distance: np.ndarray
    priority: np.ndarray
    information: np.ndarray
    weights: Weights = Weights()
    hard_deadlines: bool = False
    reference: Reference | None = None
    initial_covered: np.ndarray | None = None
    completed: dict[int, float] = field(default_factory=dict)
    month: int = 0
    mean: np.ndarray | None = None
    variance: np.ndarray | None = None
    noise: np.ndarray | None = None
    observational_uncertainty: np.ndarray | None = None
    predictive_variance: np.ndarray | None = None
    persistence: np.ndarray | None = None
    embeddings: np.ndarray | None = None

    def __post_init__(self):
        size = len(self.priority)
        if self.distance.shape != (size, size) or self.information.shape != (size,):
            raise ValueError("Reward and distance tables must share marine node indices.")
        if any(not np.isfinite(a).all() or (a < 0).any() for a in (self.priority, self.information)):
            raise ValueError("Cell reward vectors must be finite and nonnegative.")
        if np.isnan(self.distance).any() or (self.distance < 0).any() or not np.allclose(np.diag(self.distance), 0):
            raise ValueError("Distances must be nonnegative with a zero diagonal.")
        if len({t.name for t in self.tasks}) != len(self.tasks) or len({v.name for v in self.vessels}) != len(self.vessels):
            raise ValueError("Task and vessel identifiers must be unique.")
        self.footprints = np.zeros((len(self.tasks), size), dtype=bool)
        for i, task in enumerate(self.tasks):
            if not 0 <= task.node < size or any(not 0 <= c < size for c in task.cells):
                raise ValueError(f"Task {task.name} references an invalid marine node.")
            if not np.isfinite([task.service, task.deadline]).all() or min(task.service, task.deadline) < 0:
                raise ValueError("Task service and deadline must be finite nonnegative hours.")
            self.footprints[i, list(task.cells)] = True
        self.nodes = np.array([t.node for t in self.tasks], dtype=int)
        self.service = np.array([t.service for t in self.tasks])
        self.deadline = np.array([t.deadline for t in self.tasks])
        self.high = np.array([t.high for t in self.tasks], dtype=bool)
        self.eligible = self.footprints.any(axis=0)
        self.initial_covered = (np.zeros(size, bool) if self.initial_covered is None
                                else np.asarray(self.initial_covered, dtype=bool).copy())
        if self.initial_covered.shape != (size,) or any(not 0 <= i < len(self.tasks) for i in self.completed):
            raise ValueError("Invalid coverage or completed task state.")
        self.available = np.ones(len(self.tasks), dtype=bool)
        self.available[list(self.completed)] = False
        for vessel in self.vessels:
            if not (0 <= vessel.start < size and 0 <= vessel.terminal < size):
                raise ValueError("Vessels must use valid marine start and terminal nodes.")
            if not np.isfinite([vessel.endurance, vessel.available_at]).all() or min(vessel.endurance, vessel.available_at) < 0:
                raise ValueError("Vessel endurance and availability must use finite nonnegative hours.")
            if self.distance[vessel.start, vessel.terminal] / vessel.speed > vessel.endurance + EPS:
                raise ValueError(f"Direct return is infeasible for {vessel.name}.")
        if self.reference is None:
            self.reference = Reference(
                float(self.priority[self.eligible].sum()), float(self.information[self.eligible].sum()),
                sum(v.endurance * v.speed for v in self.vessels),
                max(1., max((v.available_at + v.endurance for v in self.vessels), default=0.)),
                max(1, len(self.tasks)),
            )

    def empty(self):
        return tuple(() for _ in self.vessels)

    def marginal(self, available_cells, tasks):
        new = self.footprints[tasks] & available_cells
        return new @ self.priority, new @ self.information

    def feasible_moves(self, vessel, current, elapsed, available):
        options = np.flatnonzero(available)
        nodes = self.nodes[options]
        outward = self.distance[current, nodes]
        back = self.distance[nodes, vessel.terminal]
        arrival = vessel.available_at + elapsed + outward / vessel.speed
        remaining = vessel.endurance - elapsed
        feasible = (outward + back) / vessel.speed + self.service[options] <= remaining + EPS
        if self.hard_deadlines:
            feasible &= arrival <= self.deadline[options] + EPS
        options, outward, arrival, back = options[feasible], outward[feasible], arrival[feasible], back[feasible]
        incremental = np.maximum(0, outward + back - self.distance[current, vessel.terminal])
        return options, outward, arrival, incremental


@dataclass
class Evaluation:
    metrics: dict
    covered: np.ndarray
    stops: list[dict]
    legs: list[dict]
    violations: tuple[str, ...]

    @property
    def objective(self):
        return self.metrics["objective"]


def lateness(problem, task, arrival=None):
    if not problem.high[task]:
        return 0.
    if arrival is None:
        return 1.
    return max(0., arrival - problem.deadline[task]) / problem.reference.lateness_hours


def evaluate(problem: Problem, routes) -> Evaluation:
    """Validate closed paths, count fleet-wide union coverage and produce leg records."""
    if len(routes) != len(problem.vessels):
        raise ValueError("Provide one ordered task route per vessel, including empty routes.")
    traveled = service = travel_hours = 0.
    covered = problem.initial_covered.copy()
    violations, stops, legs = [], [], []
    visited = dict(problem.completed)
    for k, (vessel, route) in enumerate(zip(problem.vessels, routes)):
        current, elapsed = vessel.start, 0.
        for task_id in (*route, None):
            if task_id is None:
                node = vessel.terminal
            elif not isinstance(task_id, (int, np.integer)) or not 0 <= task_id < len(problem.tasks):
                violations.append(f"{vessel.name}: invalid task index {task_id}")
                continue
            else:
                node = problem.tasks[task_id].node
            distance = problem.distance[current, node]
            if not np.isfinite(distance):
                violations.append(f"{vessel.name}: disallowed travel arc {current}->{node}")
                break
            leg_hours = distance / vessel.speed
            leg = {"vessel": k, "from_node": current, "to_node": node, "distance_km": float(distance),
                   "depart_at": vessel.available_at + elapsed, "travel_hours": float(leg_hours), "task": task_id}
            legs.append(leg)
            traveled += distance
            elapsed += leg_hours
            travel_hours += leg_hours
            current = node
            if task_id is None:
                continue
            task = problem.tasks[task_id]
            now = vessel.available_at + elapsed
            if task_id in visited:
                violations.append(f"{vessel.name}: repeated or completed task {task.name}")
            else:
                visited[task_id] = now
            if problem.hard_deadlines and now > task.deadline + EPS:
                violations.append(f"{vessel.name}: deadline missed at {task.name}")
            fresh = problem.footprints[task_id] & ~covered
            covered |= fresh
            stops.append({**leg, "arrival": now, "service_hours": task.service,
                          "finish": now + task.service, "task_id": task.name,
                          "new_cells": int(fresh.sum()), "priority_credit": float(problem.priority[fresh].sum()),
                          "information_credit_nats": float(problem.information[fresh].sum())})
            elapsed += task.service
            service += task.service
        if current != vessel.terminal:
            violations.append(f"{vessel.name}: terminal not reached")
        if elapsed > vessel.endurance + EPS:
            violations.append(f"{vessel.name}: endurance exceeded")
    high = np.flatnonzero(problem.high)
    deadline_count = sum(visited.get(i, np.inf) <= problem.deadline[i] + EPS for i in high)
    new = covered & ~problem.initial_covered
    p, info = float(problem.priority[new].sum()), float(problem.information[new].sum())
    ref, w = problem.reference, problem.weights
    cp, ci, cd = ratio(p, ref.priority), ratio(info, ref.information), ratio(traveled, ref.distance)
    cl = sum(lateness(problem, i, visited.get(i)) for i in high) / ref.lateness_tasks
    obj = w.priority * cp + w.information * ci - w.distance * cd - w.lateness * cl
    metrics = {
        "objective": float(obj) if not violations else -np.inf,
        "priority_coverage": cp, "information_coverage": ci, "operational_cost": cd, "priority_lateness": cl,
        "priority_mass": p, "information_nats": info, "deadline_compliance": ratio(deadline_count, len(high)),
        "high_tasks": len(high), "high_on_time": int(deadline_count), "unique_cells": int(new.sum()),
        "distance_km": float(traveled), "travel_hours": float(travel_hours), "service_hours": float(service),
        "vessel_hours": float(travel_hours + service),
        "resource_utilization": ratio(travel_hours + service, sum(v.endurance for v in problem.vessels)),
        "serviced_tasks": len(visited) - len(problem.completed), "unserviced_tasks": len(problem.tasks) - len(visited),
        "violations": len(violations),
    }
    if problem.variance is not None and problem.noise is not None:
        v, r = problem.variance[new], problem.noise[new]
        metrics["modeled_variance_reduction"] = float(np.sum(v * v / (v + r)))
    return Evaluation(metrics, covered, stops, legs, tuple(violations))


class WaterGraph:
    """Shortest paths on land-filtered segments between archived marine centers."""

    def __init__(self, directory):
        import shapely
        from cartopy.io import shapereader

        self.nodes = pd.read_csv(directory / "graph_nodes.csv").sort_values("node_index").reset_index(drop=True)
        if not np.array_equal(self.nodes.node_index, np.arange(len(self.nodes))) or not self.nodes.marine_cell.all():
            raise ValueError("Invalid Phase 1 marine node mapping.")
        self.ids = dict(zip(self.nodes.cell_id, self.nodes.node_index))
        self.coords = self.nodes[["longitude", "latitude"]].to_numpy()
        data = pd.read_csv(directory / "graph_edges.csv")
        src, dst = data[["source_node", "target_node"]].to_numpy(int).T
        reader = shapereader.Reader(shapereader.natural_earth(resolution="10m", category="physical", name="land"))
        bounds = shapely.box(64.5, 7.5, 76.5, 22.5)
        try:
            relevant = [shapely.intersection(g, bounds) for g in reader.geometries() if shapely.intersects(g, bounds)]
        finally:
            reader.close()
        land = shapely.union_all(relevant)
        shapely.prepare(land)
        paths = shapely.linestrings(self.coords[np.column_stack([src, dst])])
        allowed = ~shapely.intersects(land, paths)
        edge_weight = data.distance_km.to_numpy()[allowed]
        self.graph = csr_matrix((edge_weight, (src[allowed], dst[allowed])), shape=(len(self.nodes), len(self.nodes)))
        self.distance, self.previous = dijkstra(self.graph, directed=True, return_predecessors=True)
        self.removed_arcs = int((~allowed).sum())
        self.kept_arcs = int(allowed.sum())

    def path(self, source, target):
        if not np.isfinite(self.distance[source, target]):
            raise ValueError("No path joins these marine nodes.")
        path = [int(target)]
        while path[-1] != source:
            path.append(int(self.previous[source, path[-1]]))
        return path[::-1]


class Study:
    """Load and cache the relevant Phase 1 CSVs and chronological evidence."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.water = WaterGraph(self.directory)
        self.tables = {}
        for file in ("patrol_tasks", "task_cell_mapping", "monthly_spi", "predictive_information",
                     "gat_embeddings", "temporal_persistence", "monthly_uncertainty"):
            self.tables[file] = pd.read_csv(self.directory / f"{file}.csv")
        deployment = json.loads((self.directory / "deployment_models.json").read_text(encoding="utf-8"))
        for item in deployment["months"]:
            if max([*item["fit_months"], *item["validation_months"]], default=0) >= item["month"]:
                raise ValueError("Phase 1 embeddings include information from the decision month or later in model fitting.")
        self.months = tuple(int(t) for t in sorted(self.tables["patrol_tasks"].month.unique()))

    def fleet(self, specs):
        return tuple(Vessel(s["name"], self.water.ids[s["start"]], self.water.ids[s.get("terminal", s["start"])],
                            s["speed_knots"], s["endurance_hours"]) for s in specs)

    def problem(self, month, vessels, weights=Weights(), *, hard_deadlines=False, deadline_hours=20.,
                max_tasks=None, information_limit=None, noise_multiplier=1., missingness=0., seed=0):
        if month not in range(1, 13):
            raise ValueError("Month must be between January and December.")
        if not 0 <= missingness <= 1 or not np.isfinite(noise_multiplier) or noise_multiplier <= 0:
            raise ValueError("Invalid simulated missingness or noise multiplier.")
        water = self.water
        rng = np.random.default_rng(seed)
        if not isinstance(vessels, tuple) or any(not isinstance(v, Vessel) for v in vessels):
            vessels = self.fleet(vessels)
        records = {k: t.loc[t.month.eq(month)] for k, t in self.tables.items()}
        grouped = records["task_cell_mapping"].loc[lambda x: x.inside_footprint].groupby("task_id")
        task_df = records["patrol_tasks"].sort_values("task_id")
        if information_limit is not None:
            ranked = task_df.loc[task_df.task_type.eq("information")].nlargest(information_limit, "expected_information_gain")
            task_df = task_df.loc[task_df.task_type.ne("information") | task_df.task_id.isin(ranked.task_id)]
        if max_tasks is not None and len(task_df) > max_tasks:
            # Retain priority/mixed tasks first, then sample other tasks deterministically.
            primary = task_df.loc[task_df.task_type.ne("information")].head(max_tasks)
            other = task_df.drop(primary.index)
            sample = rng.choice(other.index.to_numpy(), max_tasks - len(primary), replace=False)
            task_df = task_df.loc[task_df.index.isin([*primary.index, *sample])]
        tasks = tuple(Task(
            row.task_id, water.ids[row.representative_cell_id],
            tuple(sorted(water.ids[c] for c in grouped.get_group(row.task_id).cell_id)),
            float(row.estimated_service_time_hours),
            min(float(row.deadline_hours), deadline_hours) if row.task_type != "information" else float(row.deadline_hours),
            row.task_type != "information", row.task_type,
        ) for row in task_df.itertuples())

        def align(file, columns):
            indexed = records[file].set_index("cell_id")
            if len(indexed) != len(water.nodes) or not indexed.index.is_unique or set(indexed.index) != set(water.ids):
                raise ValueError(f"Inconsistent {file} cell mapping in month {month}.")
            return indexed.reindex(water.nodes.cell_id)[columns].to_numpy(dtype=float, copy=True)

        priority = align("monthly_spi", "spi")
        mean, variance, noise, mc = align("predictive_information", [
            "latent_mean", "prior_variance", "assumed_observation_noise", "predictive_variance",
        ]).T
        uncertainty = align("monthly_uncertainty", "uncertainty")
        masked = rng.random(len(priority)) < missingness
        variance = np.nan_to_num(variance, nan=0.)
        variance[masked] *= 1.5
        uncertainty[masked] = np.minimum(1., uncertainty[masked] + .2)
        noise = np.maximum(1e-6, np.nan_to_num(noise, nan=.02) * noise_multiplier)
        information = .5 * np.log1p(variance / noise)
        return Problem(
            tasks, vessels, water.distance, priority, information, weights, hard_deadlines, month=month,
            mean=np.nan_to_num(mean), variance=variance, noise=noise, observational_uncertainty=uncertainty,
            predictive_variance=np.nan_to_num(mc), persistence=align("temporal_persistence", "persistence"),
            embeddings=np.nan_to_num(align("gat_embeddings", [f"embedding_{i}" for i in range(32)])),
        )


@lru_cache(maxsize=3)
def load_study(directory=DEFAULT_PHASE1):
    return Study(directory)

