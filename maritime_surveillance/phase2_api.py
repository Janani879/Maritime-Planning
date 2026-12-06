"""Dashboard-facing entry points for planning and simulation."""
from pathlib import Path

from .phase2_dynamic import DynamicSettings, simulate
from .phase2_exact import solve_exact
from .phase2_problem import DEFAULT_PHASE1, Weights, load_study
from .phase2_search import Budget, optimize


def plan_month(month, fleet, *, algorithm="fixed_dual", weights=Weights(), budget=Budget(), seed=42,
               policy_path=None, use_gat=True, action_bounds=None, interval=3, phase1=DEFAULT_PHASE1,
               hard_deadlines=False, priority_deadline_hours=20.):
    """Return the validated plan plus the data and water graph used by an interactive view."""
    study = load_study(Path(phase1).resolve())
    problem = study.problem(month, fleet, weights, hard_deadlines=hard_deadlines, deadline_hours=priority_deadline_hours)
    if algorithm == "exact":
        return problem, study.water, solve_exact(problem)
    policy = _policy(policy_path, use_gat and algorithm != "ppo_no_gat", action_bounds)
    return problem, study.water, optimize(problem, algorithm, budget, seed, policy=policy, interval=interval)


def simulate_month(month, fleet, *, scenario, strategy="adaptive", algorithm="rule_dual",
                   weights=Weights(), budget=Budget(), settings=DynamicSettings(), seed=42,
                   phase1=DEFAULT_PHASE1, policy_path=None, use_gat=True, action_bounds=None, interval=3,
                   hard_deadlines=False, priority_deadline_hours=20.):
    study = load_study(Path(phase1).resolve())
    problem = study.problem(month, fleet, weights, hard_deadlines=hard_deadlines, deadline_hours=priority_deadline_hours)
    policy = _policy(policy_path, use_gat and algorithm != "ppo_no_gat", action_bounds)
    if algorithm.startswith("ppo_") and policy is None:
        raise ValueError("Provide a trained policy checkpoint for PPO-guided replanning.")
    return problem, study.water, simulate(problem, scenario, strategy, algorithm=algorithm, policy=policy,
                                          seed=seed, budget=budget, settings=settings, interval=interval)


def _policy(path, use_gat, bounds):
    if path is None:
        return None
    from .ppo import ActionBounds, PPO, controller
    return controller(PPO.load(path, device="cpu"), use_gat, bounds or ActionBounds())

