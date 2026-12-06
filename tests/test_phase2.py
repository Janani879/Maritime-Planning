import math

import numpy as np
import pytest

from maritime_surveillance.phase2_dynamic import SCENARIOS, DynamicSettings, gaussian_reveal, simulate
from maritime_surveillance.phase2_exact import exhaustive, solve_exact
from maritime_surveillance.phase2_problem import Problem, Task, Vessel, Weights, evaluate, knots_to_kmh
from maritime_surveillance.phase2_search import ALGORITHMS, Budget, Parameters, Search, improve, optimize, transition_probabilities
from maritime_surveillance.ppo import (
    ActionBounds, SearchEnv, TEST_MONTHS, TRAIN_MONTHS, VALIDATION_MONTHS, controller, train_controller,
)

QUICK = Budget(iterations=4, ants=3, local_evaluations=5, history_every=1)


def simple(*, hard=False, month=2, deadline=2.5, task_count=3, endurance=12.):
    coordinate = np.arange(5.) * 18.52
    distance = np.abs(coordinate[:, None]-coordinate[None, :])
    tasks = (Task("one", 1, (0, 1), 1., deadline, True, "priority"),
             Task("two", 2, (1, 2), 1., 10., False),
             Task("three", 3, (2, 3, 4), .5, 10., False))[:task_count]
    v = (Vessel("A", 0, 0, 10., endurance), Vessel("B", 4, 4, 10., endurance))
    return Problem(tasks, v, distance, np.array([.1,.2,.3,.4,.5]), np.array([.2,.4,.6,.8,1.]),
                   hard_deadlines=hard, month=month, mean=np.linspace(.1,.4,5),
                   variance=np.full(5,.02), noise=np.full(5,.02),
                   embeddings=np.full((5,32),.4), persistence=np.full(5,.2),
                   predictive_variance=np.full(5,.01), observational_uncertainty=np.full(5,.25))


def test_units_continuity_depot_service_and_endurance():
    p = simple()
    result = evaluate(p, ((0,1), (2,)))
    assert knots_to_kmh(10) == pytest.approx(18.52)
    assert result.metrics["travel_hours"] == pytest.approx(6)
    assert result.metrics["service_hours"] == pytest.approx(2.5)
    assert result.metrics["vessel_hours"] == pytest.approx(8.5)
    for k, vessel in enumerate(p.vessels):
        legs = [x for x in result.legs if x["vessel"] == k]
        assert legs[0]["from_node"] == vessel.start
        assert legs[-1]["to_node"] == vessel.terminal
        assert all(a["to_node"] == b["from_node"] for a,b in zip(legs, legs[1:]))
    assert not result.violations
    with pytest.raises(ValueError):
        knots_to_kmh(0)
    assert "endurance exceeded" in evaluate(simple(endurance=2.), ((0,), ())).violations[0]
    assert evaluate(p, ((0,1,0), (1,))).metrics["violations"] >= 2


def test_unique_union_marginal_and_initial_coverage():
    p = simple()
    actual = evaluate(p, ((0,), (1,)))
    assert actual.metrics["unique_cells"] == 3
    assert actual.metrics["priority_mass"] == pytest.approx(.6)
    assert actual.metrics["information_nats"] == pytest.approx(1.2)
    assert actual.stops[1]["new_cells"] == 1
    dp, di = p.marginal(np.array([False,False,True,True,True]), np.array([1]))
    assert dp[0] == pytest.approx(.3)
    assert di[0] == pytest.approx(.6)
    p.initial_covered[0] = True
    assert evaluate(p, ((0,), (1,))).metrics["unique_cells"] == 2


def test_soft_hard_and_unvisited_deadline_cost():
    soft, hard = simple(deadline=.5), simple(hard=True, deadline=.5)
    late = evaluate(soft, ((0,), ()))
    missed = evaluate(soft, soft.empty())
    assert not late.violations and late.metrics["deadline_compliance"] == 0
    assert 0 < late.metrics["priority_lateness"] < missed.metrics["priority_lateness"]
    assert evaluate(hard, ((0,), ())).violations
    options, *_ = hard.feasible_moves(hard.vessels[0], 0, 0, hard.available)
    assert 0 not in options


def test_zero_reward_empty_and_disconnected_tasks():
    p = simple(task_count=0)
    empty = evaluate(p, p.empty())
    assert empty.objective == 0 and empty.metrics["information_coverage"] == 0
    assert solve_exact(p)[1].objective == pytest.approx(0)
    assert optimize(p, "fixed_dual", QUICK).routes == p.empty()
    p = simple(task_count=1)
    p.priority[:] = 0
    p.information[:] = 0
    p.high[:] = False
    assert optimize(p, "fixed_dual", QUICK).routes == p.empty()
    p.distance[:, 1] = p.distance[1, :] = np.inf
    p.distance[1, 1] = 0.
    assert evaluate(p, ((0,), ())).violations
    assert optimize(p, "traditional_aco", QUICK).routes == p.empty()


@pytest.mark.parametrize("hard", [False, True])
def test_milp_matches_enumeration_including_zero_distance_subtours(hard):
    p = simple(hard=hard, deadline=.85)
    _, actual, meta = solve_exact(p)
    _, truth = exhaustive(p)
    assert meta["proven_optimal"] and not actual.violations
    assert actual.objective == pytest.approx(truth.objective)
    assert actual.objective == pytest.approx(meta["upper_bound"])
    p.distance[:] = 0.
    _, actual, meta = solve_exact(p)
    _, truth = exhaustive(p)
    assert meta["proven_optimal"] and actual.objective == pytest.approx(truth.objective)


def test_local_search_respects_complete_objective_and_feasibility():
    p = simple(hard=True, deadline=1.25)
    base = ((0,), ())
    start = evaluate(p, base)
    _, revised, attempts = improve(p, base, start, 20, np.random.default_rng(10))
    assert not revised.violations and revised.objective >= start.objective
    assert 0 < attempts <= 20
    assert revised.metrics["serviced_tasks"] > start.metrics["serviced_tasks"]


def test_independent_evaporation_bounds_and_probabilities():
    search = Search(simple(), "fixed_dual", QUICK, 9)
    search.step(Parameters(.70,.05,.35))
    allowed = search.arc_mask
    assert np.max(np.abs(search.tau_p[allowed]-search.tau_i[allowed])) > .05
    for matrix in (search.tau_p, search.tau_i):
        assert (matrix[~allowed] == 0).all()
        assert matrix[allowed].min() >= QUICK.tau_min
        assert matrix[allowed].max() <= QUICK.tau_max
    probabilities = transition_probabilities([.01,4.,.1], [.1,.2,10.], 3., 2., .10)
    assert math.isclose(probabilities.sum(),1.) and np.all(probabilities >= .1/3)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_every_algorithm_uses_shared_feasibility_and_deterministic_seed(algorithm):
    p = simple()
    policy = (lambda _: Parameters(.6,.1,.25)) if algorithm.startswith("ppo") else None
    a = optimize(p, algorithm, QUICK, 7, policy=policy)
    b = optimize(p, algorithm, QUICK, 7, policy=policy)
    assert a.routes == b.routes and a.evaluation.objective == pytest.approx(b.evaluation.objective)
    assert not evaluate(p, a.routes).violations


def test_real_ppo_updates_actor_and_critic_and_controls_sequential_environment():
    bounds = ActionBounds()
    limits = bounds.map(np.array([-10.,0.,2.]))
    assert limits.mixing == pytest.approx(.05) and limits.information_evaporation == pytest.approx(.5)
    train = [simple(month=2), simple(month=8), simple(month=3)]
    env = SearchEnv(train, QUICK, interval=2)
    state, meta = env.reset(seed=5, options={"scenario": 1})
    assert env.observation_space.contains(state) and state.shape == (83,) and meta["month"] == 8
    first, _, done, truncated, info = env.step(np.zeros(3))
    assert not (done or truncated) and info["iteration"] == 2 and env.observation_space.contains(first)
    *_, done, truncated, _ = env.step(np.ones(3))
    assert done and not truncated
    assert set(TRAIN_MONTHS).isdisjoint(set(VALIDATION_MONTHS + TEST_MONTHS))
    with pytest.raises(ValueError, match="restricted"):
        train_controller([simple(month=11)], QUICK, steps=8, seed=2, use_gat=True, interval=2, rollout=8, batch=4)
    trained, history, record = train_controller(train, QUICK, steps=8, seed=2, use_gat=True,
                                                 interval=2, rollout=8, batch=4)
    assert len(history) == 8 and record["actor_parameter_change"] > 0 and record["critic_parameter_change"] > 0
    result = optimize(simple(month=12), "ppo_dual", QUICK, seed=2,
                      policy=controller(trained), interval=2)
    assert result.evaluation.metrics["violations"] == 0
    assert all(.05 <= row["mixing"] <= .95 for row in result.convergence)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_dynamic_gaussian_updates_and_preserves_legs_and_resources(scenario):
    p = simple()
    result = simulate(p, scenario, "adaptive", budget=QUICK, seed=6,
                      settings=DynamicSettings(max_epochs=4, trigger_threshold=.01))
    assert result["metrics"]["violations"] == 0
    assert result["trajectory"][0]["replanning_seconds"] == 0
    assert result["metrics"]["replanning_seconds"] == pytest.approx(
        sum(row["replanning_seconds"] for row in result["trajectory"][1:]))
    ids = [leg["task_id"] for leg in result["executed"] if leg["task_id"] is not None]
    assert len(ids) == len(set(ids))
    assert result["terminal_nodes"] == [v.terminal for v in p.vessels]
    for k, v in enumerate(p.vessels):
        path = [x for x in result["executed"] if x["vessel"] == k]
        assert all(a["to_node"] == b["from_node"] and a["finish"] <= b["depart"]+1e-8 for a,b in zip(path,path[1:]))
        effort = sum(leg["travel_hours"]+leg["service_hours"] for leg in path)
        assert result["remaining_endurance"][k] <= max(0.,v.endurance-effort)+1e-8
    assert all(x["posterior_variance"] < x["prior_variance"] for x in result["observations"])
    mean, var = gaussian_reveal(np.array([0.]), np.array([.1]), np.array([.1]), np.array([1.]))
    assert mean[0] == pytest.approx(.5) and var[0] == pytest.approx(.05)

