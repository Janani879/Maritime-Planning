"""Shared-budget ACO baselines, dual pheromones and feasible local improvement."""
from dataclasses import dataclass
from itertools import combinations
from time import perf_counter

import numpy as np

from .phase2_problem import EPS, evaluate, ratio

ALGORITHMS = ("greedy_priority", "traditional_aco", "priority_boosted", "adapted_apb",
              "single_multi", "fixed_dual", "rule_dual", "ppo_dual", "ppo_no_gat")
DUAL = frozenset(ALGORITHMS[5:])


@dataclass(frozen=True)
class Budget:
    iterations: int = 16
    ants: int = 8
    local_evaluations: int = 16
    elite: int = 2
    alpha: float = 1.
    beta: float = 2.
    exploration: float = .08
    reset_after: int = 5
    stop_after: int | None = None
    tau_min: float = .05
    tau_max: float = 4.
    deposit: float = 1.2
    common_elite: float = .2
    history_every: int = 2

    def __post_init__(self):
        if min(self.iterations, self.ants, self.elite, self.history_every) < 1 or self.local_evaluations < 0:
            raise ValueError("Invalid search budget.")
        if not (0 < self.tau_min <= 1 <= self.tau_max) or not (0 <= self.exploration <= 1):
            raise ValueError("Invalid pheromone bounds or exploration rate.")
        if not 0 <= self.common_elite <= 1 or self.deposit < 0 or min(self.alpha, self.beta) < 0:
            raise ValueError("Invalid pheromone or heuristic parameters.")


@dataclass(frozen=True)
class Parameters:
    mixing: float = .55
    priority_evaporation: float = .18
    information_evaporation: float = .20

    def __post_init__(self):
        if any(not np.isfinite(v) or not 0 <= v <= 1 for v in vars(self).values()):
            raise ValueError("Pheromone mixing and evaporation must be within [0, 1].")

    def vector(self):
        return np.array([self.mixing, self.priority_evaporation, self.information_evaporation])


@dataclass
class SearchResult:
    algorithm: str
    routes: tuple
    evaluation: object
    native_objective: float
    evaluations: int
    runtime: float
    convergence: list
    pheromones: list


def transition_probabilities(pheromone, heuristic, alpha=1., beta=2., exploration=.08):
    pheromone, heuristic = np.asarray(pheromone), np.asarray(heuristic)
    if not len(pheromone):
        return np.empty(0)
    if np.any(pheromone <= 0) or np.any(heuristic <= 0) or not np.isfinite(pheromone + heuristic).all():
        raise ValueError("Feasible transitions require positive finite attractiveness and pheromone.")
    logits = alpha * np.log(pheromone) + beta * np.log(heuristic)
    prob = np.exp(logits - logits.max())
    return (1 - exploration) * prob / prob.sum() + exploration / len(prob)


def neighborhoods(routes, available):
    visited = {task for route in routes for task in route}
    remaining = [int(i) for i in np.flatnonzero(available) if i not in visited]
    moves = [[] for _ in range(5)]
    for k, route in enumerate(routes):
        for i, j in combinations(range(len(route)), 2):
            moves[0].append((k, i, j))
        for j in range(len(route)):
            for l, other in enumerate(routes):
                moves[1].extend((k, j, l, end) for end in range(len(other) + int(k != l))
                                if k != l or j != end)
                if k < l:
                    moves[2].extend((k, j, l, end) for end in range(len(other)))
            moves[4].append((k, j, None))
            moves[4].extend((k, j, i) for i in remaining)
        moves[3].extend((k, pos, i) for i in remaining for pos in range(len(route) + 1))
    return moves


def apply_move(routes, kind, move):
    changed = [list(r) for r in routes]
    if kind == 0:
        k, i, j = move
        changed[k][i:j+1] = reversed(changed[k][i:j+1])
    elif kind == 1:
        k, j, l, end = move
        changed[l].insert(end, changed[k].pop(j))
    elif kind == 2:
        k, j, l, end = move
        changed[k][j], changed[l][end] = changed[l][end], changed[k][j]
    elif kind == 3:
        k, pos, i = move
        changed[k].insert(pos, i)
    else:
        k, pos, i = move
        if i is None:
            changed[k].pop(pos)
        else:
            changed[k][pos] = i
    return tuple(tuple(r) for r in changed)


def improve(problem, routes, outcome, count, rng):
    """Round-robin proposals across operators with a strict common-objective gate."""
    attempts = 0
    while attempts < count:
        moves = neighborhoods(routes, problem.available)
        operators = [iter(rng.permutation(len(m))) for m in moves]
        progress = False
        while attempts < count and not progress:
            tested = False
            for kind, source in enumerate(operators):
                selected = next(source, None)
                if selected is None:
                    continue
                tested = True
                updated = apply_move(routes, kind, moves[kind][selected])
                candidate = evaluate(problem, updated)
                attempts += 1
                if candidate.objective > outcome.objective + EPS:
                    routes, outcome = updated, candidate
                    progress = True
                    break
                if attempts >= count:
                    break
            if not tested:
                return routes, outcome, attempts
    return routes, outcome, attempts


class Search:
    def __init__(self, problem, algorithm, budget=Budget(), seed=42, *, capture=True, initial=None):
        if algorithm not in ALGORITHMS:
            raise ValueError(f"Unknown algorithm {algorithm}.")
        self.problem, self.algorithm, self.budget = problem, algorithm, budget
        self.rng = np.random.default_rng(seed)
        self.started = perf_counter()
        self.n = len(problem.tasks)
        self.v = len(problem.vessels)
        self.arc_mask = self._arcs()
        self.tau_p = self.arc_mask.astype(float)
        self.tau_i = self.arc_mask.astype(float) if algorithm in DUAL else None
        self.routes = problem.empty()
        self.best = evaluate(problem, self.routes)
        self.evaluations = 1
        if initial is not None:
            hint = evaluate(problem, initial)
            self.evaluations += 1
            if not hint.violations and self.native(hint) > self.native(self.best) + EPS:
                self.routes, self.best = initial, hint
        self.iteration = self.stagnation = 0
        self.recent_improvement = 0.
        self.last = Parameters()
        self.history, self.snapshots = [], []
        self.capture = capture
        self.apb_prefix = self._priority_prefix() if algorithm == "adapted_apb" else np.zeros(self.n, bool)
        self.solution_diversity = 0.
        self._save_pheromones()

    def _arcs(self):
        p, n = self.problem, self.n
        size = n + 2 * self.v
        mask = np.zeros((size, size), dtype=bool)
        for k, v in enumerate(p.vessels):
            origin, terminal = n + 2*k, n + 2*k + 1
            mask[origin, terminal] = True
            candidates, lead, _, _ = p.feasible_moves(v, v.start, 0., p.available)
            mask[origin, candidates] = True
            mask[candidates, terminal] = True
            nodes = p.nodes[candidates]
            link = p.distance[np.ix_(nodes, nodes)] / v.speed
            ends = p.distance[nodes, v.terminal] / v.speed
            arrival = lead[:, None] / v.speed + p.service[candidates, None] + link
            allowed = arrival + p.service[None, candidates] + ends <= v.endurance + EPS
            if p.hard_deadlines:
                allowed &= arrival + v.available_at <= p.deadline[None, candidates] + EPS
            np.fill_diagonal(allowed, False)
            mask[np.ix_(candidates, candidates)] |= allowed
        return mask

    def _priority_prefix(self):
        p = self.problem
        prefix = p.high.copy()
        for j in np.flatnonzero(p.high):
            neighbors = np.argsort(p.distance[p.nodes[j], p.nodes], kind="stable")
            others = neighbors[neighbors != j][:3]
            prefix[others] = True
        return prefix

    def native(self, outcome):
        m = outcome.metrics
        if m["violations"]:
            return -np.inf
        if self.algorithm == "traditional_aco":
            return ratio(m["serviced_tasks"], max(1, self.n)) - .25*m["operational_cost"]
        if self.algorithm in {"greedy_priority", "priority_boosted"}:
            return m["priority_coverage"] - .10*m["operational_cost"] - .25*m["priority_lateness"]
        if self.algorithm == "adapted_apb":
            return m["priority_coverage"] - .20*m["operational_cost"] - 1.0*m["priority_lateness"]
        return outcome.objective

    def _route(self, params, two_phase=False):
        p, b = self.problem, self.budget
        available = p.available.copy()
        covered = p.initial_covered.copy()
        routes = [() for _ in p.vessels]
        for k in self.rng.permutation(self.v):
            v = p.vessels[k]
            current, trail, elapsed = v.start, self.n + 2*k, 0.
            route = []
            while available.any():
                j, distance, arrival, increment = p.feasible_moves(v, current, elapsed, available)
                if not len(j):
                    break
                refs = p.reference
                dp, di = p.marginal(~covered, j)
                dp = dp / max(refs.priority, EPS)
                di = di / max(refs.information, EPS)
                slack = np.maximum(p.deadline[j] - arrival, 0)
                urgency = p.high[j] / (1 + slack / 6)
                timely = np.maximum(0., 1 - np.maximum(0, arrival - p.deadline[j]) / refs.lateness_hours)
                late_credit = p.weights.lateness * p.high[j] * timely / refs.lateness_tasks
                resource = np.maximum(v.endurance - elapsed, EPS)
                effort = (increment / v.speed + p.service[j]) / resource
                return_burden = p.distance[p.nodes[j], v.terminal] / (v.speed * resource)
                denominator = .03 + effort + .12*return_burden + .10*distance / (v.speed * resource)
                net = p.weights.priority*dp + p.weights.information*di + late_credit - p.weights.distance*increment / max(refs.distance, EPS)
                if self.algorithm == "traditional_aco":
                    keep = (dp + di + timely*p.high[j]) > EPS
                    eta = 1 / denominator
                elif self.algorithm in {"greedy_priority", "priority_boosted", "adapted_apb"}:
                    keep = (dp + timely*p.high[j]) > EPS
                    eta = (.002 + dp + .04*urgency) / denominator
                    if self.algorithm != "greedy_priority":
                        eta *= 1 + 2*p.high[j]
                else:
                    keep = net > EPS
                    eta = (.001 + p.weights.priority*dp + p.weights.information*di + late_credit
                           + .015*urgency) / denominator
                if two_phase and np.any(p.high[j] & keep) and np.any(self.apb_prefix[j] & keep):
                    keep &= self.apb_prefix[j]
                j, eta, distance = j[keep], eta[keep], distance[keep]
                if not len(j):
                    break
                if self.algorithm == "greedy_priority":
                    selected = int(np.argmax(eta))
                else:
                    tau = self.tau_p[trail, j]
                    if self.tau_i is not None:
                        tau = params.mixing*tau + (1-params.mixing)*self.tau_i[trail, j]
                    prob = transition_probabilities(tau, eta, b.alpha, b.beta, b.exploration)
                    selected = self.rng.choice(len(j), p=prob)
                task = int(j[selected])
                route.append(task)
                covered |= p.footprints[task]
                available[task] = False
                elapsed += distance[selected] / v.speed + p.service[task]
                current, trail = p.tasks[task].node, task
            routes[k] = tuple(route)
        return tuple(routes)

    def _quality(self, outcome, mode):
        m = outcome.metrics
        denom = 1 + .6*m["operational_cost"] + .8*m["priority_lateness"]
        reward = (m["priority_coverage"] if mode == "priority" else m["information_coverage"]
                  if mode == "information" else (m["priority_coverage"] + m["information_coverage"]) / 2)
        if mode == "native":
            reward = max(0., self.native(outcome))
        return float(np.clip(reward / denom, 0, 1))

    def _credit(self, outcome, mode):
        p = self.problem
        credits = {}
        for stop in outcome.stops:
            v, j = stop["vessel"], stop["task"]
            dp = ratio(stop["priority_credit"], p.reference.priority)
            di = ratio(stop["information_credit_nats"], p.reference.information)
            credit = dp if mode == "priority" else di if mode == "information" else (dp + di) / 2
            if mode == "native":
                credit = dp if self.algorithm != "traditional_aco" else 1 / max(1, self.n)
            credits.setdefault(v, []).append((j, float(np.clip(credit, 0, 1))))
        for v, visits in credits.items():
            prior = self.n + 2*v
            for j, credit in visits:
                yield prior, j, credit
                prior = j
            yield prior, self.n + 2*v + 1, .1*sum(c for _, c in visits) / len(visits)

    def _reinforce(self, matrix, candidates, evaporation, mode):
        b = self.budget
        common = sorted(candidates, key=lambda item: item[1].objective, reverse=True)[:b.elite]
        specific = sorted(candidates, key=lambda item: self._quality(item[1], mode), reverse=True)[:b.elite]
        matrix[self.arc_mask] *= 1 - evaporation
        for group, strength in ((specific, 1-b.common_elite), (common, b.common_elite)):
            for _, outcome in group:
                quality = self._quality(outcome, mode)
                scale = b.deposit*strength*quality/len(group)
                for i, j, credit in self._credit(outcome, mode):
                    matrix[i, j] += scale*credit
        matrix[self.arc_mask] = np.clip(matrix[self.arc_mask], b.tau_min, b.tau_max)

    def diversity(self, matrix):
        if matrix is None or not self.arc_mask.any():
            return 0.
        z = matrix[self.arc_mask]
        spread = float(z.std())
        return spread / (float(z.mean()) + spread)

    def _save_pheromones(self):
        if self.capture and self.algorithm != "greedy_priority":
            self.snapshots.append((self.iteration, self.tau_p.copy(), None if self.tau_i is None else self.tau_i.copy()))

    def rule(self):
        p = self.problem
        mask = p.eligible & ~self.best.covered
        u = p.observational_uncertainty if p.observational_uncertainty is not None else np.zeros_like(p.priority)
        uncertain = float(u[mask].mean()) if mask.any() else 0.
        priority = ratio(p.priority[mask].sum(), p.reference.priority)
        info = ratio(p.information[mask].sum(), p.reference.information)
        resources = 1 - min(1., ratio(sum(v.endurance*v.speed for v in p.vessels), p.reference.distance))
        stagnation = min(1., self.stagnation / max(1, self.budget.reset_after))
        mixing = np.clip(.55 + .20*(priority-info) - .18*uncertain + .10*resources, .05, .95)
        return Parameters(float(mixing), .12 + .22*stagnation, .15 + .25*stagnation)

    def step(self, parameters=None):
        if self.iteration >= self.budget.iterations:
            raise RuntimeError("Search budget has been exhausted.")
        if self.algorithm == "adapted_apb":
            evaporation = max(.05, .15*np.sqrt(1 - self.iteration / self.budget.iterations))
            self.last = Parameters(.55, evaporation, evaporation)
        else:
            self.last = parameters or (self.rule() if self.algorithm == "rule_dual" else Parameters())
        candidates = []
        old_objective, old_native = self.best.objective, self.native(self.best)
        for ant in range(1 if self.algorithm == "greedy_priority" else self.budget.ants):
            routes = self._route(self.last, two_phase=self.algorithm == "adapted_apb" and (ant+self.iteration) % 2 == 1)
            evaluation = evaluate(self.problem, routes)
            if evaluation.violations:
                raise RuntimeError(f"Ant returned an infeasible solution: {evaluation.violations}")
            candidates.append((routes, evaluation))
        self.evaluations += len(candidates)
        self.solution_diversity = len({routes for routes, _ in candidates}) / len(candidates)
        champion = max(candidates, key=lambda item: self.native(item[1]))
        routes, value, count = improve(self.problem, *champion, self.budget.local_evaluations, self.rng)
        self.evaluations += count
        for options, outcome in (*candidates, (routes, value)):
            if self.native(outcome) > self.native(self.best) + EPS:
                self.routes, self.best = options, outcome
        self.recent_improvement = self.best.objective - old_objective
        self.stagnation = 0 if self.native(self.best) > old_native + EPS else self.stagnation + 1
        if self.algorithm != "greedy_priority":
            if self.tau_i is None:
                mode = "joint" if self.algorithm == "single_multi" else "native"
                self._reinforce(self.tau_p, candidates, self.last.priority_evaporation, mode)
            else:
                self._reinforce(self.tau_p, candidates, self.last.priority_evaporation, "priority")
                self._reinforce(self.tau_i, candidates, self.last.information_evaporation, "information")
            if self.budget.reset_after and self.stagnation and self.stagnation % self.budget.reset_after == 0:
                for matrix in (self.tau_p, self.tau_i):
                    if matrix is not None:
                        matrix[self.arc_mask] = .65*matrix[self.arc_mask] + .35
        self.iteration += 1
        self.history.append({"iteration": self.iteration, "objective": self.best.objective,
                             "native_objective": self.native(self.best), "evaluations": self.evaluations,
                             "stagnation": self.stagnation, "solution_diversity": self.solution_diversity,
                             "priority_diversity": self.diversity(self.tau_p),
                             "information_diversity": self.diversity(self.tau_i) if self.tau_i is not None else None,
                             **vars(self.last)})
        if self.iteration % self.budget.history_every == 0 or self.iteration == self.budget.iterations:
            self._save_pheromones()

    def result(self):
        if self.capture and self.snapshots and self.snapshots[-1][0] != self.iteration:
            self._save_pheromones()
        return SearchResult(self.algorithm, self.routes, self.best, self.native(self.best), self.evaluations,
                            perf_counter()-self.started, self.history, self.snapshots)


def optimize(problem, algorithm="fixed_dual", budget=Budget(), seed=42, *, policy=None,
             interval=3, parameters=None, capture=True, initial=None):
    if interval < 1:
        raise ValueError("Controller interval must be positive.")
    if algorithm.startswith("ppo_") != (policy is not None):
        raise ValueError("Supply a trained controller only for PPO routing.")
    search = Search(problem, algorithm, budget, seed, capture=capture, initial=initial)
    for step in range(1 if algorithm == "greedy_priority" else budget.iterations):
        if policy is not None and step % interval == 0:
            parameters = policy(search)
        search.step(parameters)
        if budget.stop_after and search.stagnation >= budget.stop_after:
            break
    return search.result()

