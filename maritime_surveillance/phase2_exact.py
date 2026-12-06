"""Arc-based HiGHS MILP and an exhaustive small-instance oracle."""
from itertools import combinations_with_replacement, permutations
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

from .phase2_problem import EPS, evaluate, lateness, ratio


class LinearModel:
    def __init__(self):
        self.cost, self.lower, self.upper, self.integer = [], [], [], []
        self.rows, self.columns, self.values, self.lhs, self.rhs = [], [], [], [], []

    def var(self, cost=0., upper=1., integer=True):
        index = len(self.cost)
        self.cost.append(cost)
        self.lower.append(0.)
        self.upper.append(upper)
        self.integer.append(int(integer))
        return index

    def row(self, pairs, lower=-np.inf, upper=np.inf):
        for x, value in pairs:
            if value:
                self.rows.append(len(self.lhs))
                self.columns.append(x)
                self.values.append(value)
        self.lhs.append(lower)
        self.rhs.append(upper)

    def solve(self, time_limit):
        matrix = coo_array((self.values, (self.rows, self.columns)), shape=(len(self.lhs), len(self.cost))).tocsc()
        return milp(np.asarray(self.cost), integrality=self.integer, bounds=Bounds(self.lower, self.upper),
                    constraints=LinearConstraint(matrix, self.lhs, self.rhs),
                    options={"time_limit": time_limit, "mip_rel_gap": 0.0})


def solve_exact(problem, time_limit=15., *, min_information_nats=None):
    start_time = perf_counter()
    m = LinearModel()
    tasks = problem.tasks
    n = len(tasks)
    active = np.flatnonzero(problem.available).tolist()
    ref, w = problem.reference, problem.weights
    y = {}
    route_arcs = []
    route_start, route_end = n, n + 1
    for k, vessel in enumerate(problem.vessels):
        eligible, outward, _, _ = problem.feasible_moves(vessel, vessel.start, 0., problem.available)
        earliest = {int(i): d / vessel.speed for i, d in zip(eligible, outward)}
        latest = {}
        a, order, x = {}, {}, {}
        for i in eligible:
            task = tasks[i]
            back = problem.distance[task.node, vessel.terminal] / vessel.speed
            latest[i] = max(0., vessel.endurance - back - task.service)
            if problem.hard_deadlines:
                latest[i] = min(latest[i], max(0., task.deadline - vessel.available_at))
            y[k, i] = m.var(cost=-w.lateness / ref.lateness_tasks if task.high else 0.)
            yi = y[k, i]
            a[i] = m.var(upper=latest[i], integer=False)
            order[i] = m.var(upper=n, integer=False)
            m.row([(a[i], 1), (yi, -latest[i])], upper=0.)
            m.row([(a[i], 1), (yi, -earliest[i])], lower=0.)
            if task.high and not problem.hard_deadlines:
                late = m.var(cost=w.lateness / (ref.lateness_tasks * ref.lateness_hours),
                             upper=ref.lateness_hours, integer=False)
                m.row([(a[i], 1), (late, -1), (yi, vessel.available_at - task.deadline)], upper=0.)

        node = {route_start: vessel.start, route_end: vessel.terminal,
                **{int(i): tasks[i].node for i in eligible}}
        endurance_terms = [(y[k, i], tasks[i].service) for i in eligible]
        for i in (route_start, *eligible):
            for j in (*eligible, route_end):
                if i == j:
                    continue
                distance = problem.distance[node[i], node[j]]
                if not np.isfinite(distance):
                    continue
                travel = distance / vessel.speed
                if i != route_start and j != route_end and earliest[i] + tasks[i].service + travel > latest[j] + EPS:
                    continue
                arc = m.var(cost=w.distance * ratio(distance, ref.distance))
                x[i, j] = arc
                endurance_terms.append((arc, travel))
                if i != route_start and j != route_end:
                    transit = travel + tasks[i].service
                    big_m = latest[i] + transit
                    m.row([(a[j], 1), (a[i], -1), (arc, -big_m)], lower=transit - big_m)
                    m.row([(order[j], 1), (order[i], -1), (arc, -(n + 1))], lower=-n)
        for i in (route_start, *eligible):
            terms = [(idx, 1) for (u, _), idx in x.items() if u == i]
            if i != route_start:
                terms.append((y[k, i], -1))
            rhs = int(i == route_start)
            m.row(terms, rhs, rhs)
        for j in (*eligible, route_end):
            terms = [(idx, 1) for (_, v), idx in x.items() if v == j]
            if j != route_end:
                terms.append((y[k, j], -1))
            rhs = int(j == route_end)
            m.row(terms, rhs, rhs)
        m.row(endurance_terms, upper=vessel.endurance)
        route_arcs.append(x)

    for i in active:
        m.row([(idx, 1) for (k, j), idx in y.items() if j == i], upper=1.)
    task_variables = {}
    for (k, i), idx in y.items():
        task_variables.setdefault(i, []).append(idx)
    information_terms = []
    if min_information_nats is not None and (not np.isfinite(min_information_nats) or min_information_nats < 0):
        raise ValueError("The minimum information requirement must be finite and nonnegative.")
    for cell in np.flatnonzero(problem.eligible & ~problem.initial_covered):
        service = [idx for i in np.flatnonzero(problem.footprints[:, cell]) for idx in task_variables.get(i, ())]
        if service:
            reward = (w.priority * ratio(problem.priority[cell], ref.priority)
                      + w.information * ratio(problem.information[cell], ref.information))
            z = m.var(cost=-reward)
            information_terms.append((z,problem.information[cell]))
            m.row([(z, 1), *((idx, -1) for idx in service)], upper=0.)
            for idx in service:
                m.row([(z, 1), (idx, -1)], lower=0.)
    if min_information_nats is not None:
        m.row(information_terms,lower=min_information_nats)
    routes = problem.empty()
    empty = evaluate(problem, routes)
    if not m.cost:
        if min_information_nats is not None and min_information_nats > EPS:
            return routes, empty, {"solver_status": 2, "proven_optimal": False, "upper_bound": None,
                                    "solver_gap": None, "runtime_seconds": perf_counter()-start_time,
                                    "variables": 0, "constraints": len(m.lhs), "milp_incumbent": False}
        return routes, empty, {"solver_status": 0, "proven_optimal": True, "upper_bound": empty.objective,
                                "solver_gap": 0., "runtime_seconds": perf_counter() - start_time,
                                "variables": 0, "constraints": 0, "milp_incumbent": True}
    result = m.solve(time_limit)
    constant = -w.lateness * sum(lateness(problem, i, problem.completed.get(i))
                                 for i in np.flatnonzero(problem.high)) / ref.lateness_tasks
    if result.x is not None:
        assigned = []
        for x in route_arcs:
            chosen = {i: j for (i, j), idx in x.items() if result.x[idx] > .5}
            j = chosen[route_start]
            route = []
            while j != route_end:
                if j in route:
                    raise RuntimeError("MILP incumbent has a subtour.")
                route.append(int(j))
                j = chosen[j]
            assigned.append(tuple(route))
        routes = tuple(assigned)
        outcome = evaluate(problem, routes)
        if outcome.violations or not np.isclose(outcome.objective, -result.fun + constant, atol=1e-6):
            raise RuntimeError(f"MILP/shared evaluator mismatch: {outcome.violations or outcome.metrics}")
    else:
        outcome = empty

    bound = getattr(result, "mip_dual_bound", None)
    gap = getattr(result, "mip_gap", None)
    provenance = {
        "solver_status": int(result.status), "solver_message": result.message,
        "proven_optimal": bool(result.status == 0), "milp_incumbent": result.x is not None,
        "upper_bound": float(-bound + constant) if bound is not None else None,
        "solver_gap": float(gap) if gap is not None else None, "variables": len(m.cost), "constraints": len(m.lhs),
        "runtime_seconds": perf_counter() - start_time,
    }
    return routes, outcome, provenance


def exhaustive(problem):
    active = np.flatnonzero(problem.available).tolist()
    if len(active) > 7:
        raise ValueError("Exhaustive enumeration is reserved for up to seven tasks.")
    best = problem.empty()
    value = evaluate(problem, best)
    k = len(problem.vessels)
    if not k:
        return best, value
    for count in range(1, len(active) + 1):
        for order in permutations(active, count):
            for cuts in combinations_with_replacement(range(count + 1), k - 1):
                positions = (0, *cuts, count)
                routes = tuple(order[i:j] for i, j in zip(positions[:-1], positions[1:]))
                candidate = evaluate(problem, routes)
                if candidate.objective > value.objective + EPS:
                    best, value = routes, candidate
    return best, value

