import numpy as np
import pandas as pd
import pytest

from maritime_surveillance.phase2_exact import solve_exact
from maritime_surveillance.phase2_problem import evaluate
from maritime_surveillance.phase2_search import Budget,Parameters
from maritime_surveillance.phase3_benchmarks import SPLITS,build_problem,load_study,scenario
from maritime_surveillance.phase3_dynamic import simulate
from maritime_surveillance.phase3_ppo import TrainingEnv,prepare_state,state
from maritime_surveillance.phase3_search import Mechanism,Search,optimize,split_task_credit
from maritime_surveillance.phase3_statistics import contrast,holm,signflip
from test_phase2 import simple


def test_split_credit_conserves_unique_rewards_when_order_changes():
    p=simple()
    a=split_task_credit(p,[0,1])
    b=split_task_credit(p,[1,0])
    np.testing.assert_allclose(a,b[::-1])
    assert np.allclose(a.sum(axis=0),[.6,1.2])
    assert a[0,0]==pytest.approx(.20)
    assert a[1,0]==pytest.approx(.40)


def test_aligned_algorithms_share_objective_and_exact_budget():
    p=simple()
    b=Budget(iterations=9,ants=3,local_evaluations=2)
    for algo in ("single_multi","fixed_dual","aligned_apb"):
        result=optimize(p,algo,b,seed=42,evaluation_budget=19)
        assert result.evaluations==19
        assert [x[0] for x in result.anytime]==list(range(1,20))
        assert result.evaluation.objective==pytest.approx(evaluate(p,result.routes).objective)
        assert result.native_objective==pytest.approx(result.evaluation.objective)
        assert not result.evaluation.violations


def test_reinforcement_bounded_specialized_and_action_responsive():
    p=simple()
    b=Budget(iterations=4,ants=2,local_evaluations=0)
    first=Search(p,"fixed_dual",b,6)
    second=Search(p,"fixed_dual",b,6)
    first.step(Parameters(.05,.02,.5))
    second.step(Parameters(.95,.5,.02))
    mask=first.arc_mask
    assert np.all(first.tau_p[~mask]==0.)
    assert (first.tau_p[mask]>=b.tau_min).all() and (first.tau_p[mask]<=b.tau_max).all()
    assert not np.allclose(first.tau_p,first.tau_i)
    assert not np.allclose(first.tau_p,second.tau_p)
    assert first.history[0]["reinforcement_p"]>0.
    assert first.history[0]["evaporation_i"]>first.history[0]["evaporation_p"]


def test_benchmarks_reproducible_and_chronological():
    study=load_study()
    a=scenario(study,11,"medium",1)
    assert a==scenario(study,11,"medium",1)
    p=build_problem(a,study)
    options={int(j) for v in p.vessels for j in p.feasible_moves(v,v.start,0,p.available)[0]}
    assert len(options)==len(p.tasks)==22
    assert all(not set(v)&set(w) for i,v in enumerate(SPLITS.values()) for w in list(SPLITS.values())[i+1:])
    with pytest.raises(ValueError,match="February"):
        TrainingEnv([p],"ppo_dual",Mechanism())


def test_spatial_representations_have_same_shape_and_different_values():
    study=load_study()
    p=prepare_state(build_problem(scenario(study,9,"small"),study),study.water)
    engine=Search(p,"fixed_dual",capture=False)
    views=[state(engine,v) for v in ("ppo_dual","ppo_no_gat","ppo_neighbors")]
    assert all(x.shape==(85,) and np.all(np.abs(x)<=1) for x in views)
    np.testing.assert_allclose(views[0][:-34],views[2][:-34])
    assert not np.allclose(views[0],views[1]) and not np.allclose(views[2],views[1])


def test_epsilon_exact_checks_and_infeasibility():
    p=simple()
    _,r,meta=solve_exact(p,min_information_nats=1.2)
    assert meta["proven_optimal"] and r.metrics["information_nats"]>=1.2-1e-8
    _,_,meta=solve_exact(p,min_information_nats=100.)
    assert not meta["milp_incumbent"] and meta["solver_status"]==2


def test_paired_statistics_with_parent_blocks():
    vals=[.001,.03,.015]
    assert np.allclose(holm(vals),[.003,.03,.03])
    assert signflip([1.,1.])==.5
    rows=[{"month":m,"benchmark":str(m),"seed":s,"algorithm":a,"objective":x}
          for m in (11,12) for s in (1,2,3) for a,x in (("A",.2),("B",.1))]
    result=contrast(pd.DataFrame(rows),"A","B")
    assert result["pairs"]==6 and result["blocks"]==2
    assert result["effect_size"]==1 and result["p"]==.5


def test_dynamic_replay_preserves_prefix_and_terminal_states():
    p=simple()
    b=Budget(iterations=4,ants=2,local_evaluations=1)
    initial=simulate(p,"stable","adaptive",seed=3,budget=b)
    updated=simulate(p,"stable","adaptive",seed=3,budget=b,
                     schedule=[{"epoch":1,"scenario":"deadline_change"}],forced_epochs=(1,))
    assert [l for l in initial["executed"] if l["epoch"]<1]==[l for l in updated["executed"] if l["epoch"]<1]
    assert updated["states"][-1]["positions"]==[v.terminal for v in p.vessels]
    assert len({x["cell"] for x in updated["observations"]})==len(updated["observations"])

