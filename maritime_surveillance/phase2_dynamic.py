"""Rolling-horizon service simulation with immutable executed leg records."""
from dataclasses import dataclass, replace
from itertools import zip_longest
from time import perf_counter

import numpy as np

from .phase2_problem import EPS, Reference, evaluate, lateness, ratio
from .phase2_search import Budget, optimize

SCENARIOS = ("stable", "emerging_priority", "information_deficit", "vessel_unavailable", "reduced_endurance")
STRATEGIES = ("static", "periodic", "adaptive")


@dataclass(frozen=True)
class DynamicSettings:
    max_epochs: int = 6
    event_epoch: int = 1
    periodic_every: int = 2
    trigger_threshold: float = .09
    replanning_cost: float = .004
    priority_increase: float = .45
    variance_increase: float = .02
    urgency_hours: float = 11.
    endurance_factor: float = .65

    def __post_init__(self):
        if not 1 <= self.event_epoch < self.max_epochs or self.periodic_every < 1:
            raise ValueError("The event must follow initial service and occur within the horizon.")
        if min(self.trigger_threshold, self.replanning_cost, self.priority_increase,
               self.variance_increase, self.urgency_hours) < 0 or not 0 <= self.endurance_factor <= 1:
            raise ValueError("Invalid dynamic scenario settings.")


def gaussian_reveal(mean, variance, noise, observed):
    if np.any(np.asarray(variance) < 0) or np.any(np.asarray(noise) <= 0):
        raise ValueError("Gaussian inputs require nonnegative prior and positive observation variance.")
    weight = variance / (variance + noise)
    return mean + weight*(observed-mean), variance*(1-weight)


def _valid_prefix(problem, routes):
    plan = [() for _ in problem.vessels]
    for k, route in enumerate(routes):
        for i in route:
            proposed = plan.copy()
            proposed[k] += (i,)
            if evaluate(problem, proposed).violations:
                break
            plan = proposed
    return tuple(plan)


def _task_for_event(problem, rng, *, priority=False):
    possible = set()
    for vessel in problem.vessels:
        eligible, *_ = problem.feasible_moves(vessel, vessel.start, 0., problem.available)
        possible.update(int(i) for i in eligible)
    if not possible:
        return None
    options = np.array(sorted(possible))
    reward = problem.priority if priority else problem.information
    if priority:
        low = options[~problem.high[options]]
        options = low if len(low) else options
    ranks = np.argsort(problem.footprints[options] @ reward, kind="stable")
    return int(rng.choice(options[ranks[:max(1, len(options)//2)]]))


def simulate(problem, scenario, strategy, *, algorithm="rule_dual", policy=None, seed=42, interval=3,
             budget=Budget(iterations=9, ants=4, local_evaluations=7), settings=DynamicSettings(),
             searcher=optimize, event_hook=None, forced_epochs=(), last_event_epoch=None,
             progress=None, cancel=None, extra_events=1):
    """Execute up to one complete task per vessel between synchronized decisions."""
    if scenario not in SCENARIOS or strategy not in STRATEGIES:
        raise ValueError("Unknown dynamic scenario or planning strategy.")
    if any(getattr(problem, name) is None for name in ("mean", "variance", "noise")):
        raise ValueError("Simulation requires Phase 1 latent mean, variance and observation noise.")
    started = perf_counter()
    rng = np.random.default_rng(seed)
    ref = problem.reference
    # Public bounds common to strategies and scenarios. They bound total reward if a shock occurs.
    max_cells = max((len(t.cells) for t in problem.tasks), default=0)
    max_info_increase = .5*np.log1p(settings.variance_increase/max(problem.noise.min(initial=.02), EPS))
    bounds = Reference(ref.priority + extra_events*max_cells*settings.priority_increase,
                       ref.information + extra_events*max_cells*max_info_increase,
                       ref.distance, max(ref.lateness_hours, settings.max_epochs*ref.lateness_hours),
                       ref.lateness_tasks)
    mean, variance = problem.mean.copy(), problem.variance.copy()
    noise = problem.noise
    latent = mean + rng.normal(size=len(mean))*np.sqrt(variance)
    sensor_noise = rng.normal(size=len(mean))*np.sqrt(noise)
    process_noise = rng.normal(size=len(mean))*np.sqrt(settings.variance_increase)
    priority = problem.priority.copy()
    event_task = _task_for_event(problem, rng, priority=scenario == "emerging_priority")
    outage = int(rng.integers(len(problem.vessels))) if problem.vessels else None
    tasks = problem.tasks
    vessels = problem.vessels
    covered = problem.initial_covered.copy()
    completed = dict(problem.completed)
    elapsed = max((v.available_at for v in vessels), default=0.)
    routes = problem.empty()
    trajectory, executed, observations, plan_history, search_history, epoch_states = [], [], [], [], [], []
    realized_p = realized_i = realized_reduction = distance = travel = service = 0.
    sq_before = sq_after = 0.
    evaluations = replans = changes = 0
    initial_planning_seconds = reoptimization_seconds = 0.
    last_shift = 0.
    event_magnitude = 0.
    initial_plan = None

    def current():
        return replace(problem, tasks=tasks, vessels=vessels, priority=priority, mean=mean, variance=variance,
                       information=.5*np.log1p(variance/noise), initial_covered=covered, completed=completed,
                       reference=bounds)

    def move(k, task, epoch, reason):
        nonlocal vessels, distance, travel, service
        v = vessels[k]
        stop = tasks[task] if task is not None else None
        destination = v.terminal if stop is None else stop.node
        km = float(problem.distance[v.start, destination])
        trip = km / v.speed
        duration = 0. if stop is None else stop.service
        if trip+duration > v.endurance + EPS:
            raise RuntimeError("Execution would exceed remaining vessel endurance.")
        if v.start != destination or task is not None:
            executed.append({"epoch": epoch, "vessel": k, "vessel_name": v.name, "from_node": v.start,
                             "to_node": destination, "task": task, "task_id": stop.name if stop else None,
                             "reason": reason, "depart": v.available_at, "arrival": v.available_at+trip,
                             "finish": v.available_at+trip+duration, "distance_km": km,
                             "travel_hours": trip, "service_hours": duration,
                             "remaining_endurance": max(0., v.endurance-trip-duration)})
        updated = replace(v, start=destination, endurance=max(0., v.endurance-trip-duration),
                          available_at=v.available_at+trip+duration)
        vessels = (*vessels[:k], updated, *vessels[k+1:])
        distance, travel, service = distance+km, travel+trip, service+duration
        return updated.available_at

    def snapshot(epoch, reason, planned):
        plan_history.append({"epoch": epoch, "reason": reason, "routes": planned,
                             "starts": [v.start for v in vessels], "terminals": [v.terminal for v in vessels],
                             "remaining_endurance": [v.endurance for v in vessels], "clock_hours": elapsed})

    def running_metrics():
        w = problem.weights
        cp, ci, cd = ratio(realized_p, bounds.priority), ratio(realized_i, bounds.information), ratio(distance, bounds.distance)
        now = current()
        high = np.flatnonzero(now.high)
        cl = sum(lateness(now, i, completed.get(i)) for i in high)/bounds.lateness_tasks
        on_time = sum(completed.get(i, np.inf) <= now.deadline[i] + EPS for i in high)
        objective = w.priority*cp + w.information*ci - w.distance*cd - w.lateness*cl - settings.replanning_cost*replans
        return {"cumulative_mission_reward": objective, "priority_coverage": cp, "information_coverage": ci,
                "operational_cost": cd, "priority_lateness": cl, "priority_mass": realized_p,
                "information_nats": realized_i, "modeled_variance_reduction": realized_reduction,
                "deadline_compliance": ratio(on_time, len(high)), "high_tasks": len(high), "high_on_time": int(on_time),
                "unique_cells": int((covered & ~problem.initial_covered).sum()), "distance_km": distance,
                "travel_hours": travel, "service_hours": service, "vessel_hours": travel+service,
                "resource_utilization": ratio(travel+service, sum(v.endurance for v in problem.vessels)),
                "serviced_tasks": len(completed)-len(problem.completed),
                "unserviced_tasks": len(tasks)-len(completed),
                "simulated_proxy_rmse_improvement": (
                    np.sqrt(sq_before/max(1, len(observations)))-np.sqrt(sq_after/max(1, len(observations))))}

    for epoch in range(settings.max_epochs):
        if cancel is not None and cancel():
            raise InterruptedError("Simulation cancelled.")
        event_magnitude = 0.
        event_label = scenario if epoch == settings.event_epoch else ""
        affected = []
        if epoch == settings.event_epoch:
            if scenario in {"emerging_priority", "information_deficit"} and event_task is not None:
                affected = np.array(tasks[event_task].cells, dtype=int)
                if scenario == "emerging_priority":
                    boost = np.minimum(1., priority[affected]+settings.priority_increase)-priority[affected]
                    priority[affected] += boost
                    latent[affected] += .5*boost
                    task = replace(tasks[event_task], high=True, deadline=min(tasks[event_task].deadline, elapsed+settings.urgency_hours))
                    tasks = (*tasks[:event_task], task, *tasks[event_task+1:])
                    event_magnitude = float(boost.mean()) if len(boost) else 0.
                else:
                    old = .5*np.log1p(variance[affected]/noise[affected])
                    variance[affected] += settings.variance_increase
                    latent[affected] += process_noise[affected]
                    change = .5*np.log1p(variance[affected]/noise[affected])-old
                    event_magnitude = float(change.mean()) if len(change) else 0.
            elif scenario == "vessel_unavailable" and outage is not None:
                move(outage, None, epoch, "withdrawal_return")
                vessel = replace(vessels[outage], endurance=0.)
                vessels = (*vessels[:outage], vessel, *vessels[outage+1:])
                routes = (*routes[:outage], (), *routes[outage+1:])
                event_magnitude = 1.
            elif scenario == "reduced_endurance":
                trimmed = []
                for v in vessels:
                    return_hours = problem.distance[v.start, v.terminal]/v.speed
                    new_hours = min(v.endurance, max(return_hours, v.endurance*settings.endurance_factor))
                    trimmed.append(replace(v, endurance=new_hours))
                event_magnitude = ratio(sum(v.endurance for v in vessels)-sum(v.endurance for v in trimmed),
                                        sum(v.endurance for v in problem.vessels))
                vessels = tuple(trimmed)

        if event_hook is not None:
            change = event_hook(current(), epoch, elapsed, latent, process_noise, outage)
            if change is not None:
                tasks, vessels, priority, variance = change["tasks"],change["vessels"],change["priority"],change["variance"]
                event_magnitude = max(event_magnitude,change["magnitude"])
                event_label = change["event"]
                affected = change["affected_cells"]
                if (withdraw := change.get("withdraw")) is not None:
                    move(withdraw, None, epoch, "withdrawal_return")
                    vessel = replace(vessels[withdraw], endurance=0.)
                    vessels = (*vessels[:withdraw], vessel, *vessels[withdraw+1:])
                    routes = (*routes[:withdraw], (), *routes[withdraw+1:])
        p = current()
        continuation = evaluate(p, routes)
        invalid = bool(continuation.violations)
        reason = "initial" if epoch == 0 else None
        if epoch and strategy == "periodic" and epoch % settings.periodic_every == 0:
            reason = "scheduled"
        if epoch and strategy == "adaptive":
            if invalid:
                reason = "infeasible_tail"
            elif event_magnitude >= settings.trigger_threshold and event_magnitude > 0:
                reason = "scenario_event"
            elif last_shift >= settings.trigger_threshold and last_shift > 0:
                reason = "observation_feedback"
        if epoch in forced_epochs:
            reason = "manual_replan" if epoch else "initial"
        planning_seconds = 0.
        changed = 0
        planned_score = None
        if reason is not None:
            hint = _valid_prefix(p, routes) if invalid else routes
            tick = perf_counter()
            result = searcher(p, algorithm, budget, seed+997*epoch, policy=policy, interval=interval,
                              capture=False, initial=hint)
            planning_seconds = perf_counter()-tick
            planned_score = result.evaluation.objective
            evaluations += result.evaluations
            changed = sum(a != b for old, new in zip(routes, result.routes) for a,b in zip_longest(old, new))
            routes = result.routes
            snapshot(epoch, reason, routes)
            search_history.extend({"epoch": epoch, "trigger": reason, **record}
                                  for record in result.convergence)
            if epoch:
                reoptimization_seconds += planning_seconds
                replans += 1
                changes += changed
            else:
                initial_planning_seconds = planning_seconds
                initial_plan = result.evaluation.metrics
        elif invalid:
            revised = _valid_prefix(p, routes)
            changed = sum(len(a)-len(b) for a,b in zip(routes, revised))
            routes = revised
            changes += changed
            snapshot(epoch, "safety_truncation", routes)

        front = tuple((r[0],) if r else () for r in routes)
        check = evaluate(p, front)
        if check.violations:
            raise RuntimeError(f"Invalid simulated segment: {check.violations}")
        arrivals = []
        for k, route in enumerate(front):
            end = move(k, route[0] if route else None, epoch, "service" if route else "return")
            if route:
                arrivals.append((end, k, route[0], executed[-1]["arrival"]))
        last_shift = 0.
        for finished, k, i, arrival in sorted(arrivals):
            if i in completed:
                raise RuntimeError("Completed route was altered or serviced twice.")
            completed[i] = arrival
            cells = np.array(tasks[i].cells, dtype=int)
            cells = cells[~covered[cells]]
            if not len(cells):
                continue
            before_mean, before_var = mean[cells].copy(), variance[cells].copy()
            observation = latent[cells] + sensor_noise[cells]
            mean[cells], variance[cells] = gaussian_reveal(before_mean, before_var, noise[cells], observation)
            reward = .5*np.log1p(before_var / noise[cells])
            realized_p += float(priority[cells].sum())
            realized_i += float(reward.sum())
            realized_reduction += float((before_var-variance[cells]).sum())
            last_shift += ratio(float(reward.sum()), bounds.information)
            sq_before += float(np.square(before_mean-latent[cells]).sum())
            sq_after += float(np.square(mean[cells]-latent[cells]).sum())
            covered[cells] = True
            for ix, c in enumerate(cells):
                observations.append({"epoch": epoch, "cell": int(c), "task": i, "vessel": k, "at_hour": finished,
                                     "observation": float(observation[ix]), "prior_mean": float(before_mean[ix]),
                                     "posterior_mean": float(mean[c]), "prior_variance": float(before_var[ix]),
                                     "posterior_variance": float(variance[c]), "information_nats": float(reward[ix])})
        elapsed = max((v.available_at for v in vessels), default=elapsed)
        vessels = tuple(replace(v, available_at=elapsed) for v in vessels)
        routes = tuple(r[1:] for r in routes)
        trajectory.append({"epoch": epoch, "clock_hours": elapsed,
                           "initial_planning_seconds": planning_seconds if epoch == 0 else 0.,
                           "replanning_seconds": planning_seconds if epoch else 0.,
                           "route_changes": changed, "trigger": reason or ("safety_truncation" if invalid else "none"),
                           "event": event_label, "affected_cells": list(affected),
                           "event_magnitude": event_magnitude, "planned_remaining_objective": planned_score,
                           **running_metrics()})
        if event_hook is not None:
            epoch_states.append({"epoch":epoch,"positions":[v.start for v in vessels],
                                 "remaining_endurance":[v.endurance for v in vessels],
                                 "priority":priority.tolist(),"information":(.5*np.log1p(variance/noise)).tolist(),
                                 "covered":np.flatnonzero(covered).tolist(),"remaining":routes})
        if progress is not None:
            progress((epoch+1)/settings.max_epochs)
        pending = settings.event_epoch if last_event_epoch is None else last_event_epoch
        if epoch >= pending and not any(routes) and not any(v.start != v.terminal for v in vessels):
            break

    for k, vessel in enumerate(vessels):
        if vessel.start != vessel.terminal:
            move(k, None, settings.max_epochs, "terminal_return")
    elapsed = max((v.available_at for v in vessels), default=elapsed)
    final = running_metrics()
    terminal_epoch = trajectory[-1]["epoch"]+1
    if event_hook is not None:
        epoch_states.append({"epoch":terminal_epoch,"positions":[v.start for v in vessels],
                             "remaining_endurance":[v.endurance for v in vessels],
                             "priority":priority.tolist(),"information":(.5*np.log1p(variance/noise)).tolist(),
                             "covered":np.flatnonzero(covered).tolist(),"remaining":problem.empty()})
    trajectory.append({"epoch": terminal_epoch, "clock_hours": elapsed, "initial_planning_seconds": 0.,
                       "replanning_seconds": 0.,
                       "route_changes": 0, "trigger": "return_complete", "event": "",
                       "event_magnitude": 0., "planned_remaining_objective": None, **final})
    return {"metrics": {**final, "runtime_seconds": perf_counter()-started,
                        "initial_planning_seconds": initial_planning_seconds,
                        "replanning_seconds": reoptimization_seconds,
                        "mean_replanning_latency_seconds": ratio(reoptimization_seconds, replans),
                        "replans": replans, "route_changes": changes, "evaluations": evaluations, "violations": 0,
                        "heldout_reconstruction_improvement": None, "initial_planned_objective": initial_plan["objective"],
                        "initial_planned_priority_coverage": initial_plan["priority_coverage"],
                        "initial_planned_information_nats": initial_plan["information_nats"]},
            "trajectory": trajectory, "executed": executed, "observations": observations,
            "plans": plan_history, "search_history": search_history, "states":epoch_states,
            "remaining_endurance": [v.endurance for v in vessels], "terminal_nodes": [v.start for v in vessels],
            "event_task": event_task, "scenario": scenario, "strategy": strategy, "seed": seed}

