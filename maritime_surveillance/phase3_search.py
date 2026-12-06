"""Phase 3 search with auditable evaluation checkpoints and overlap credit."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .phase2_problem import EPS, evaluate, ratio
from .phase2_search import ALGORITHMS as LEGACY, Budget, Parameters, Search as LegacySearch
from .phase2_search import SearchResult, apply_move, neighborhoods, transition_probabilities

ALGORITHMS = (*LEGACY, "aligned_apb", "tuned_dual", "random_dual", "ppo_neighbors", "greedy_multi")
SINGLE = {"greedy_priority", "traditional_aco", "priority_boosted", "adapted_apb", "single_multi",
          "aligned_apb", "greedy_multi"}
NATIVE = {"greedy_priority", "traditional_aco", "priority_boosted", "adapted_apb"}
GREEDY = {"greedy_priority", "greedy_multi"}


@dataclass(frozen=True)
class Mechanism:
    split_credit: bool = True
    scaled_deposit: bool = True
    independent_elites: bool = True
    independent_evaporation: bool = True
    marginal: bool = True
    deposit_scale: float = 1.

    def __post_init__(self):
        if not np.isfinite(self.deposit_scale) or not 0 < self.deposit_scale <= 4:
            raise ValueError("Deposit scale must lie in (0, 4].")


def split_task_credit(problem, task_indices):
    """Exact equal split of each newly covered cell's additive reward."""
    footprints = problem.footprints[np.asarray(task_indices, dtype=int)] & ~problem.initial_covered
    counts = footprints.sum(axis=0)
    reward = np.column_stack([problem.priority, problem.information])
    shares = np.divide(reward, counts[:, None], out=np.zeros_like(reward), where=counts[:, None] > 0)
    return footprints @ shares


class Search(LegacySearch):
    def __init__(self, problem, algorithm, budget=Budget(), seed=42, *, capture=True,
                 initial=None, mechanism=Mechanism(), spread=0., heuristic_coefficients=(1.,1.)):
        if algorithm not in ALGORITHMS:
            raise ValueError(f"Unknown algorithm {algorithm}.")
        alias = {"aligned_apb": "single_multi", "tuned_dual": "fixed_dual", "random_dual": "fixed_dual",
                 "ppo_neighbors": "ppo_dual", "greedy_multi": "single_multi"}.get(algorithm, algorithm)
        super().__init__(problem, alias, budget, seed, capture=False, initial=initial)
        self.algorithm, self.mechanism, self.capture = algorithm, mechanism, capture
        self.heuristic_coefficients = heuristic_coefficients
        if algorithm == "aligned_apb":
            self.apb_prefix = self._priority_prefix()
        self.control_rng = np.random.default_rng(np.random.SeedSequence([seed, 91]))
        if spread:
            for matrix in (self.tau_p, self.tau_i):
                if matrix is not None:
                    noise = self.control_rng.uniform(-spread, spread, self.arc_mask.sum())
                    matrix[self.arc_mask] = np.clip(1 + noise, budget.tau_min, budget.tau_max)
        self.record = [(self.evaluations, self.best.objective, self.best.objective)]
        self.best_common = self.best.objective
        self.start_objective = self.best.objective
        self.entropies = []
        self._save_pheromones()

    def _consider(self, routes, value):
        self.evaluations += 1
        if not value.violations:
            if self.native(value) > self.native(self.best) + EPS:
                self.routes, self.best = routes, value
            self.best_common = max(self.best_common, value.objective)
        self.record.append((self.evaluations, self.best.objective, self.best_common))

    def _route(self, params, two_phase=False):
        p, b, ref = self.problem, self.budget, self.problem.reference
        available, covered = p.available.copy(), p.initial_covered.copy()
        routes = [() for _ in p.vessels]
        for k in self.rng.permutation(self.v):
            vessel = p.vessels[k]
            current, trail, elapsed = vessel.start, self.n + 2*k, 0.
            path = []
            while available.any():
                nodes, distance, arrival, increment = p.feasible_moves(vessel, current, elapsed, available)
                if not len(nodes):
                    break
                dp, di = p.marginal(~covered if self.mechanism.marginal else ~p.initial_covered, nodes)
                dp, di = dp / max(ref.priority, EPS), di / max(ref.information, EPS)
                slack = np.maximum(p.deadline[nodes] - arrival, 0)
                urgency = p.high[nodes] / (1 + slack/6)
                timely = np.maximum(0., 1 - np.maximum(0., arrival - p.deadline[nodes])/ref.lateness_hours)
                lcredit = p.weights.lateness * p.high[nodes] * timely/ref.lateness_tasks
                resource = max(vessel.endurance - elapsed, EPS)
                effort = (increment/vessel.speed + p.service[nodes])/resource
                burden = p.distance[p.nodes[nodes], vessel.terminal]/(vessel.speed*resource)
                denom = .03 + effort + .12*burden + .10*distance/(vessel.speed*resource)
                benefit = p.weights.priority*dp + p.weights.information*di + lcredit
                keep = benefit - p.weights.distance*increment/max(ref.distance, EPS) > EPS
                cp, ci = self.heuristic_coefficients
                eta = (.001 + cp*p.weights.priority*dp + ci*p.weights.information*di + lcredit + .015*urgency)/denom
                if self.algorithm == "traditional_aco":
                    keep = dp + di + timely*p.high[nodes] > EPS
                    eta = 1/denom
                elif self.algorithm in NATIVE:
                    keep = dp + timely*p.high[nodes] > EPS
                    eta = (.002+dp+.04*urgency)/denom
                if self.algorithm in {"priority_boosted", "adapted_apb", "aligned_apb"}:
                    eta *= 1 + 2*p.high[nodes]
                if two_phase and np.any(p.high[nodes] & keep):
                    keep &= self.apb_prefix[nodes]
                nodes, eta, distance = nodes[keep], eta[keep], distance[keep]
                if not len(nodes):
                    break
                if self.algorithm in GREEDY:
                    selected = int(np.argmax(eta))
                else:
                    tau = self.tau_p[trail, nodes]
                    if self.tau_i is not None:
                        tau = params.mixing*tau + (1-params.mixing)*self.tau_i[trail, nodes]
                    weights = transition_probabilities(tau, eta, b.alpha, b.beta, b.exploration)
                    if self.capture:
                        entropy = -np.sum(weights*np.log(np.maximum(weights, EPS)))
                        self.entropies.append(ratio(entropy, np.log(len(weights))))
                    selected = self.rng.choice(len(nodes), p=weights)
                task = int(nodes[selected])
                path.append(task)
                covered |= p.footprints[task]
                available[task] = False
                elapsed += distance[selected]/vessel.speed + p.service[task]
                current, trail = p.tasks[task].node, task
            routes[k] = tuple(path)
        return tuple(routes)

    def _credit(self, outcome, mode):
        if not self.mechanism.split_credit or mode == "native":
            yield from super()._credit(outcome, mode)
            return
        visits = outcome.stops
        p = self.problem
        shares = split_task_credit(p, [s["task"] for s in visits])
        per_vessel = {}
        for stop, (dp, di) in zip(visits, shares):
            dp, di = ratio(dp, p.reference.priority), ratio(di, p.reference.information)
            if mode == "priority":
                credit = dp
            elif mode == "information":
                credit = di
            else:
                credit = ratio(p.weights.priority*dp + p.weights.information*di,
                               p.weights.priority + p.weights.information)
            per_vessel.setdefault(stop["vessel"], []).append((stop["task"], credit))
        for vessel, path in per_vessel.items():
            prev = self.n + 2*vessel
            for task, credit in path:
                yield prev, task, credit
                prev = task
            yield prev, self.n + 2*vessel + 1, .1*np.mean([credit for _,credit in path])

    def _update(self, matrix, candidates, rho, mode):
        common = sorted(candidates, key=lambda x: x[1].objective, reverse=True)[:self.budget.elite]
        specific = common
        if self.mechanism.independent_elites and mode in {"priority", "information"}:
            specific = sorted(candidates, key=lambda x: self._quality(x[1], mode), reverse=True)[:self.budget.elite]
        if mode == "native":
            specific = sorted(candidates, key=lambda x: self.native(x[1]), reverse=True)[:self.budget.elite]
        delta = np.zeros_like(matrix)
        for group, portion in ((specific,1-self.budget.common_elite), (common,self.budget.common_elite)):
            for _, outcome in group:
                quality = self._quality(outcome,mode)
                for i,j,credit in self._credit(outcome,mode):
                    delta[i,j] += portion*quality*credit/len(group)
        if self.mechanism.scaled_deposit:
            delta *= ratio(rho*self.mechanism.deposit_scale, float(delta.max(initial=0.)))
        else:
            delta *= self.budget.deposit*self.mechanism.deposit_scale
        mask = self.arc_mask
        evaporation = float((rho*matrix[mask]).sum())
        reinforcement = float(delta[mask].sum())
        matrix[mask] = np.clip((1-rho)*matrix[mask]+delta[mask], self.budget.tau_min, self.budget.tau_max)
        return evaporation, reinforcement, len({r for r,_ in specific})

    def _local(self, routes, value, count):
        attempts = 0
        while attempts < count:
            options = neighborhoods(routes, self.problem.available)
            streams = [iter(self.rng.permutation(len(q))) for q in options]
            improved = False
            while attempts < count and not improved:
                any_move = False
                for kind, stream in enumerate(streams):
                    idx = next(stream, None)
                    if idx is None:
                        continue
                    any_move = True
                    trial = apply_move(routes,kind,options[kind][idx])
                    result = evaluate(self.problem,trial)
                    self._consider(trial,result)
                    attempts += 1
                    if result.objective > value.objective + EPS:
                        routes, value, improved = trial, result, True
                        break
                    if attempts >= count:
                        break
                if not any_move:
                    return
        return

    def step(self, parameters=None, limit=None):
        if self.iteration >= self.budget.iterations:
            raise RuntimeError("Search iteration budget exhausted.")
        room = np.inf if limit is None else max(0, limit-self.evaluations)
        ants = min(1 if self.algorithm in GREEDY else self.budget.ants, room)
        if ants == 0:
            return
        if self.algorithm in {"adapted_apb","aligned_apb"}:
            rho = max(.05, .15*np.sqrt(1-self.iteration/self.budget.iterations))
            self.last = Parameters(.55,rho,rho)
        elif self.algorithm == "rule_dual":
            self.last = self.rule()
        else:
            self.last = parameters or Parameters()
        if self.tau_i is not None and not self.mechanism.independent_evaporation:
            self.last = Parameters(self.last.mixing, self.last.priority_evaporation, self.last.priority_evaporation)
        previous, old_native = self.best.objective, self.native(self.best)
        self.entropies.clear()
        candidates = []
        for ant in range(int(ants)):
            prefix = self.algorithm in {"adapted_apb","aligned_apb"} and (self.iteration+ant)%2 == 1
            routes = self._route(self.last, prefix)
            evaluation = evaluate(self.problem,routes)
            if evaluation.violations:
                raise RuntimeError(f"Infeasible constructed tour: {evaluation.violations}")
            self._consider(routes,evaluation)
            candidates.append((routes,evaluation))
        champion = max(candidates,key=lambda x:self.native(x[1]))
        remaining = self.budget.local_evaluations if limit is None else min(self.budget.local_evaluations,limit-self.evaluations)
        self._local(*champion, remaining)
        self.solution_diversity = len({route for route,_ in candidates})/len(candidates)
        self.recent_improvement = self.best.objective-previous
        self.stagnation = 0 if self.native(self.best)>old_native+EPS else self.stagnation+1
        e_p, d_p, elite_p = 0.,0.,0
        e_i, d_i, elite_i = 0.,0.,0
        if self.algorithm not in GREEDY:
            mode = ("priority" if self.tau_i is not None else "native" if self.algorithm in NATIVE else "joint")
            e_p,d_p,elite_p = self._update(self.tau_p,candidates,self.last.priority_evaporation,mode)
            if self.tau_i is not None:
                e_i,d_i,elite_i = self._update(self.tau_i,candidates,self.last.information_evaporation,"information")
            reset = self.budget.reset_after
            if reset and self.stagnation and self.stagnation%reset == 0:
                for matrix in (self.tau_p,self.tau_i):
                    if matrix is not None:
                        matrix[self.arc_mask] = .65*matrix[self.arc_mask]+.35
        self.iteration += 1
        row = {"iteration":self.iteration, "objective":self.best.objective, "best_common":self.best_common,
               "native_objective":self.native(self.best), "evaluations":self.evaluations,
               "stagnation":self.stagnation, "solution_diversity":self.solution_diversity,
               "priority_diversity":self.diversity(self.tau_p),
               "information_diversity":self.diversity(self.tau_i) if self.tau_i is not None else None,
               **vars(self.last)}
        if self.capture:
            row.update(self.diagnostics(e_p,d_p,e_i,d_i,elite_p,elite_i))
        self.history.append(row)
        if self.iteration%self.budget.history_every == 0 or self.iteration == self.budget.iterations:
            self._save_pheromones()

    def diagnostics(self, e_p,d_p,e_i,d_i,elite_p,elite_i):
        a = self.tau_p[self.arc_mask]
        b = self.tau_i[self.arc_mask] if self.tau_i is not None else np.array([])
        def stats(z,s):
            return {f"mean_{s}": float(z.mean()) if z.size else None,
                    f"max_{s}": float(z.max()) if z.size else None,
                    f"at_min_{s}": float(np.mean(np.isclose(z,self.budget.tau_min))) if z.size else None,
                    f"at_max_{s}": float(np.mean(np.isclose(z,self.budget.tau_max))) if z.size else None}
        return {"evaporation_p":e_p,"reinforcement_p":d_p,"evaporation_i":e_i,"reinforcement_i":d_i,
                "ratio_p":ratio(d_p,e_p),"ratio_i":ratio(d_i,e_i),"elite_p":elite_p,"elite_i":elite_i,
                "divergence":ratio(np.linalg.norm(a-b),np.linalg.norm(a)+np.linalg.norm(b)) if b.size else None,
                "correlation":float(np.corrcoef(a,b)[0,1]) if b.size and a.std()>EPS and b.std()>EPS else None,
                "transition_entropy":float(np.mean(self.entropies)) if self.entropies else None,
                **stats(a,"p"),**stats(b,"i")}


def optimize(problem, algorithm="fixed_dual", budget=Budget(), seed=42, *, evaluation_budget=None,
             policy=None, interval=3, parameters=None, capture=True, initial=None,
             mechanism=Mechanism(), progress=None, cancel=None, heuristic_coefficients=(1.,1.)):
    if interval < 1 or (evaluation_budget is not None and evaluation_budget < 1):
        raise ValueError("Search interval and evaluation budget must be positive.")
    if algorithm.startswith("ppo_") != (policy is not None):
        raise ValueError("Supply a trained policy only for PPO algorithms.")
    search = Search(problem,algorithm,budget,seed,capture=capture,initial=initial,mechanism=mechanism,
                    heuristic_coefficients=heuristic_coefficients)
    iterations = 1 if algorithm in GREEDY else budget.iterations
    for step in range(iterations):
        if cancel is not None and cancel():
            break
        if evaluation_budget is not None and search.evaluations>=evaluation_budget:
            break
        if step%interval == 0:
            if policy is not None:
                parameters = policy(search)
            elif algorithm == "random_dual":
                parameters = Parameters(*search.control_rng.uniform([.05,.02,.02],[.95,.50,.50]))
        search.step(parameters,evaluation_budget)
        if progress is not None:
            progress(min(1., (step+1)/iterations))
        if budget.stop_after and search.stagnation >= budget.stop_after:
            break
    result = search.result()
    result.anytime = search.record
    result.arc_count = int(search.arc_mask.sum())
    return result

