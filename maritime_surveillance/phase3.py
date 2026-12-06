"""Final research runner. Experiments resume from individual verified run records."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .phase2 import route_geometry
from .phase2_exact import exhaustive,solve_exact
from .phase2_problem import DEFAULT_PHASE1,Weights,load_study
from .phase2_search import Budget,Parameters
from .phase3_benchmarks import build_problem,describe,freeze,safe_json,scenario
from .phase3_protocol import CHECKPOINTS,select
from .phase3_search import ALGORITHMS,Mechanism,optimize

PROJECT=Path(__file__).resolve().parents[1]
OUTPUT=PROJECT/"outputs"/"phase3"/"v1"
LIMITER=None


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def export(out,name,rows):
    frame=pd.DataFrame(rows)
    frame.to_csv(out/f"{name}.csv",index=False)
    return frame


def _worker_init():
    global LIMITER
    LIMITER=threadpool_limits(1)
    import torch
    torch.set_num_threads(1)


@lru_cache(maxsize=15)
def _policy(out,algorithm,index):
    from .phase3_ppo import load_policy
    return load_policy(Path(out),algorithm,index)


@lru_cache(maxsize=24)
def _problem(case_json,source):
    from .phase3_ppo import prepare_state
    study=load_study(Path(source))
    return prepare_state(build_problem(json.loads(case_json),study),study.water)


def budget_for(cap,local=2,reset=5):
    return Budget(iterations=max(1,int(np.ceil((cap-1)/4))+1),ants=4,
                  local_evaluations=local,reset_after=reset,history_every=2)


def _settings(protocol,algorithm,seed,out):
    policy=None
    trained=None
    if algorithm.startswith("ppo_"):
        policy,trained=_policy(str(out),algorithm,seed%3)
    params=Parameters(**protocol["fixed_parameters"]) if algorithm=="tuned_dual" else None
    return policy,trained,params


def _record_search(problem,algorithm,seed,cap,protocol,out,*,local=2,reset=5,changes=None,capture=False):
    from .phase3_ppo import anytime_auc
    mechanism=Mechanism(**(protocol["mechanism"] | (changes or {})))
    policy,trained,params=_settings(protocol,algorithm,seed,out)
    result=optimize(problem,algorithm,budget_for(cap,local,reset),seed,evaluation_budget=cap,
                    policy=policy,interval=2,parameters=params,capture=capture,mechanism=mechanism)
    actual=result.evaluation.metrics
    if actual["violations"]:
        raise RuntimeError(f"Feasibility check failed: {result.evaluation.violations}")
    return result,{**actual,"native_objective":result.native_objective,"evaluations":result.evaluations,
                   "budget":cap,"anytime_auc":anytime_auc(result.anytime,cap),"runtime_seconds":result.runtime,
                   "best_common_encountered":result.anytime[-1][-1],"feasible_arcs":result.arc_count,
                   "training_seed":trained["seed"] if trained else None}


def _static_worker(args):
    out,source,case,seed,algorithms,cap,trace,protocol=args
    out=Path(out)
    study=load_study(Path(source))
    problem=_problem(json.dumps(case),source)
    written=[]
    for algorithm in algorithms:
        identity={k:case[k] for k in ("benchmark","month","category")} | {"seed":seed,"algorithm":algorithm}
        name=f"{case['benchmark']}-{algorithm}-{seed}"
        file=out/"experiments"/"static"/f"{name}.json"
        if not file.exists():
            z,row=_record_search(problem,algorithm,seed,cap,protocol,out,capture=trace)
            checkpoints=np.array(sorted({*(n for n in CHECKPOINTS if n<=cap),cap,z.evaluations}))
            indices=np.maximum(0,np.searchsorted([x[0] for x in z.anytime],checkpoints,side="right")-1)
            curve=[{**identity,"evaluations":int(n),"actual_evaluations":z.anytime[i][0],
                    "objective":z.anytime[i][1],"best_common":z.anytime[i][2],
                    "within_actual_budget":bool(n<=z.evaluations)} for n,i in zip(checkpoints,indices)]
            selected=list(z.evaluation.stops)
            geometry=route_geometry(problem,study.water,z.evaluation,identity) if trace else []
            payload={"metric":{**identity,**row},"anytime":curve,"routes":geometry,
                     "vessel_routes":z.routes,"serviced":selected if trace else [],
                     "diagnostics":[{**identity,**h} for h in z.convergence] if trace else []}
            if z.pheromones and trace:
                pth=out/"pheromones"/f"{name}.npz"
                arrays={"iterations":[v[0] for v in z.pheromones],"priority":[v[1] for v in z.pheromones],
                        "labels":[*(t.name for t in problem.tasks),*(f"{v.name} {x}" for v in problem.vessels
                                                                   for x in ("start","terminal"))]}
                if z.pheromones[0][2] is not None:
                    arrays["information"]=[v[2] for v in z.pheromones]
                np.savez_compressed(pth,**arrays)
            safe_json(file,payload)
        written.append(file)
    return [str(p) for p in written]


def test_cases(manifest):
    return [c for c in manifest["cases"] if c["split"]=="test"]


def static(out,source,manifest,protocol,workers):
    params=protocol["configuration"]
    algorithms=ALGORITHMS
    (out/"pheromones").mkdir(exist_ok=True)
    jobs=[]
    for case in test_cases(manifest):
        stress=case["category"]=="stress"
        seeds=params["diagnostic_seeds"] if stress else params["seeds"]
        budget=params["stress_budget"] if stress else params["budget"]
        methods=("fixed_dual","single_multi","tuned_dual","ppo_dual") if stress else algorithms
        for seed in seeds:
            jobs.append((str(out),str(source),case,seed,methods,budget,seed==seeds[0],protocol))
    print(f"Static protocol: {len(jobs)} paired jobs / {sum(len(x[4]) for x in jobs)} runs",flush=True)
    files=[]
    if workers>1 and len(jobs)>1:
        with ProcessPoolExecutor(max_workers=workers,initializer=_worker_init) as pool:
            futures=[pool.submit(_static_worker,job) for job in jobs]
            for done,future in enumerate(as_completed(futures),1):
                files.extend(future.result())
                if done%20==0 or done==len(jobs):
                    print(f"Static paired jobs {done}/{len(jobs)}",flush=True)
    else:
        for job in jobs:
            files.extend(_static_worker(job))
    packages=[read(file) for file in sorted(files)]
    export(out,"static",[p["metric"] for p in packages])
    for key,filename in (("anytime","anytime"),("diagnostics","pheromone_diagnostics")):
        export(out,filename,[row for p in packages for row in p[key]])
    safe_json(out/"routes.json",[r for p in packages for r in p["routes"]])
    return packages


def _cached(out,stage,key,worker):
    file=out/"experiments"/stage/f"{key}.json"
    if not file.is_file():
        safe_json(file,worker())
    return read(file)


def _gap(row,score):
    certified=row["proven_optimal"]
    optimum=row["objective"]
    bound=row["upper_bound"]
    return {
        "absolute_gap":max(0.,optimum-score) if certified else None,
        "certified_gap_percent":100*max(0.,optimum-score)/abs(optimum) if certified and abs(optimum)>1e-8 else None,
        "bound_gap_percent":100*max(0.,bound-score)/abs(bound) if not certified and bound is not None and abs(bound)>1e-8 else None,
        "absolute_bound_gap":max(0.,bound-score) if not certified and bound is not None else None,
        "incumbent_difference":optimum-score if row["milp_incumbent"] else None,
    }


def exact(out,study,manifest,protocol,packages):
    cases=[c for c in test_cases(manifest) if c["category"] in {"small","medium"}]
    larger=next((c for c in test_cases(manifest) if c["category"]=="large"),None)
    if larger is not None:
        cases.append(larger)
    rows,geometry=[],[]
    for case in cases:
        p=build_problem(case,study)
        def run():
            routes,z,meta=solve_exact(p,protocol["configuration"]["exact_seconds"])
            check=None
            if case["category"]=="small" and case["month"]==cases[0]["month"]:
                q=replace(p,tasks=p.tasks[:5],reference=None)
                _,validation=exhaustive(q)
                _,exact_five,_=solve_exact(q,3.)
                check={"enumerated":validation.objective,"solver":exact_five.objective}
                if abs(validation.objective-exact_five.objective)>1e-7:
                    raise RuntimeError("Exhaustive and MILP results differ.")
            identity={k:case[k] for k in ("benchmark","month","category")}
            return {"row":{**identity,**z.metrics,**meta,"task_count":len(p.tasks),"enumeration":check},
                    "routes":route_geometry(p,study.water,z,identity|{"algorithm":"highs","seed":0})}
        data=_cached(out,"exact",case["benchmark"],run)
        rows.append(data["row"])
        geometry.extend(data["routes"])
        print(f"Exact {case['benchmark']}: status {data['row']['solver_status']}, bound {data['row']['upper_bound']}",flush=True)
    lookup={r["benchmark"]:r for r in rows}
    comparisons=[]
    for record in packages:
        x=record["metric"]
        solved=lookup.get(x["benchmark"])
        if solved is None:
            continue
        if solved["proven_optimal"] and x["objective"]>solved["objective"]+1e-6:
            raise RuntimeError("Heuristic exceeds certified optimum.")
        comparisons.append({k:x[k] for k in ("benchmark","month","seed","algorithm","objective","runtime_seconds")} |
                           _gap(solved,x["objective"]))
    export(out,"exact",rows)
    export(out,"exact_comparison",comparisons)
    safe_json(out/"routes"/"exact.json",geometry)
    return rows


def ablations(out,study,manifest,protocol):
    case_list=[c for c in test_cases(manifest) if c["category"] in {"small","medium","large"}]
    rngs=protocol["configuration"]["diagnostic_seeds"]
    cap=protocol["configuration"]["budget"]
    settings=[
        ("local_search","none","fixed_dual",0,5,{}),("local_search","limited","fixed_dual",2,5,{}),
        ("local_search","standard","fixed_dual",12,5,{}),("local_search","none","single_multi",0,5,{}),
        ("local_search","limited","single_multi",2,5,{}),("local_search","standard","single_multi",12,5,{}),
        ("mechanism","reference","fixed_dual",2,5,{}),("memory","single","single_multi",2,5,{}),
        ("mechanism","shared_evaporation","fixed_dual",2,5,{"independent_evaporation":False}),
        ("mechanism","common_elites","fixed_dual",2,5,{"independent_elites":False}),
        ("mechanism","naive_marginal","fixed_dual",2,5,{"marginal":False}),
        ("mechanism","order_credit","fixed_dual",2,5,{"split_credit":False}),
        ("mechanism","no_reset","fixed_dual",2,0,{}),
        ("controller","tuned","tuned_dual",2,5,{}),("controller","rules","rule_dual",2,5,{}),
        ("controller","random","random_dual",2,5,{}),("controller","ppo","ppo_dual",2,5,{}),
        ("representation","no_gat","ppo_no_gat",2,5,{}),("representation","neighbors","ppo_neighbors",2,5,{}),
        ("representation","gat","ppo_dual",2,5,{})]
    rows=[]
    for case in case_list:
        problem=_problem(json.dumps(case),str(study.directory))
        identity={k:case[k] for k in ("benchmark","month","category")}
        for seed in rngs:
            for factor,level,algorithm,local,reset,changes in settings:
                def run():
                    _,row=_record_search(problem,algorithm,seed,cap,protocol,out,local=local,reset=reset,changes=changes)
                    return {**identity,"seed":seed,"algorithm":algorithm,"factor":factor,"level":level,**row}
                key=f"{case['benchmark']}-{factor}-{level}-{algorithm}-{seed}"
                rows.append(_cached(out,"ablations",key,run))
    export(out,"ablation",rows)
    return rows


def sensitivity(out,study,manifest,protocol):
    targets=[c for c in test_cases(manifest) if c["category"]=="medium"] or test_cases(manifest)
    cap=protocol["configuration"]["budget"]
    rows=[]
    for case in targets:
        p=build_problem(case,study)
        roles=[]
        for val in (.75,1.,1.30):
            fleet=tuple(replace(v,endurance=v.endurance*val) for v in p.vessels)
            roles.append(("endurance",val,replace(p,vessels=fleet,reference=None)))
        for val in (1,len(p.vessels)):
            roles.append(("fleet_size",val,replace(p,vessels=p.vessels[:val],reference=None)))
        for val in (.70,1.4):
            tasks=tuple(replace(t,service=t.service*val) for t in p.tasks)
            roles.append(("service_time",val,replace(p,tasks=tasks,reference=None)))
        for val in (.55,1.30):
            tasks=tuple(replace(t,deadline=t.deadline*val) if t.high else t for t in p.tasks)
            roles.append(("deadline",val,replace(p,tasks=tasks,reference=None)))
        for val in (.50,1.,2.0):
            noise=p.noise*val
            roles.append(("observation_noise",val,replace(p,noise=noise,information=.5*np.log1p(p.variance/noise),reference=None)))
        for val in (.0,.2,.4):
            rng=np.random.default_rng(871+case["month"])
            mask=rng.random(len(p.priority))<val
            var=p.variance*(1+.5*mask)
            unc=np.minimum(1.,p.observational_uncertainty+.2*mask)
            roles.append(("missingness",val,replace(p,variance=var,observational_uncertainty=unc,
                                                     information=.5*np.log1p(var/p.noise),reference=None)))
        for val in (-1.,0.,1.):
            target=(np.sort(p.information) if val!=0 else p.information.copy())
            if val==-1.:
                target=target[::-1]
            if val!=0.:
                target=target[np.argsort(np.argsort(p.priority,kind="stable"),kind="stable")]
            var=p.noise*np.expm1(2*target)
            roles.append(("conflict",val,replace(p,information=target,variance=var,reference=None)))
        for factor,level,problem in roles:
            diag=describe(case,problem)
            for seed in protocol["configuration"]["diagnostic_seeds"]:
                for algorithm in ("single_multi","tuned_dual"):
                    def run():
                        _,row=_record_search(problem,algorithm,seed,cap,protocol,out)
                        return {**diag,"seed":seed,"algorithm":algorithm,"factor":factor,"level":level,**row}
                    rows.append(_cached(out,"sensitivity",f"{case['benchmark']}-{factor}-{level}-{algorithm}-{seed}",run))
    export(out,"sensitivity",rows)
    return rows

def nondominated(points):
    values=np.asarray(points,float)
    return np.array([not np.any(np.all(values>=p-1e-10,axis=1)&np.any(values>p+1e-10,axis=1)) for p in values])


def pareto(out,study,manifest,protocol):
    cases=test_cases(manifest)
    case=next((c for c in reversed(cases) if c["category"]=="medium"),cases[-1])
    small=next(c for c in cases if c["category"]=="small")
    p=build_problem(case,study)
    rows,geometry=[],[]
    for share in np.linspace(.05,.95,9):
        q=replace(p,weights=replace(p.weights,priority=.90*share,information=.90*(1-share)))
        for algorithm in ("single_multi","tuned_dual"):
            result,row=_record_search(q,algorithm,711,protocol["configuration"]["budget"],protocol,out)
            tag={"benchmark":case["benchmark"],"month":case["month"],"algorithm":algorithm,
                 "seed":711,"priority_share":float(share),"solution_type":"empirical_sweep"}
            rows.append({**tag,**row})
            if share<.06 or share>.94:
                geometry.extend(route_geometry(q,study.water,result.evaluation,tag))
    p=build_problem(small,study)
    info_only=replace(p,weights=Weights(priority=0.,information=1.,distance=0.,lateness=0.))
    _,max_i,status=solve_exact(info_only,3.)
    for fraction in (.30,.60,.85):
        threshold=max_i.metrics["information_nats"]*fraction
        q=replace(p,weights=Weights(priority=.75,information=0.,distance=.15,lateness=.10))
        x,z,details=solve_exact(q,3.,min_information_nats=threshold)
        tag={"benchmark":small["benchmark"],"month":small["month"],"algorithm":"highs_epsilon",
             "epsilon_nats":threshold,"epsilon_fraction":fraction,"priority_share":None,
             "solution_type":"certified_epsilon_objective" if details["proven_optimal"] else "epsilon_incumbent",
             "proven_optimal":details["proven_optimal"],"milp_incumbent":details["milp_incumbent"],
             "solver_status":details["solver_status"],"epsilon_reference_proven":status["proven_optimal"]}
        rows.append({**tag,**z.metrics})
    for key in {r["benchmark"] for r in rows}:
        relevant=[r for r in rows if r["benchmark"]==key and r.get("milp_incumbent",True)]
        flags=nondominated([[r["priority_coverage"],r["information_coverage"],-r["distance_km"],
                             -r["priority_lateness"]] for r in relevant])
        for row,flag in zip(relevant,flags):
            row["nondominated"]=bool(flag)
    export(out,"pareto",rows)
    safe_json(out/"routes"/"pareto.json",geometry)
    return rows


def dynamic(out,study,manifest,protocol):
    from .phase2_dynamic import STRATEGIES
    from .phase3_dynamic import SCENARIOS,simulate
    cases=test_cases(manifest)
    case=next((c for c in reversed(cases) if c["category"]=="medium"),cases[-1])
    problem=build_problem(case,study)
    profile=manifest["profile"]
    seeds=protocol["configuration"]["diagnostic_seeds"]
    scenarios=SCENARIOS if profile!="smoke" else ("emerging_priority",)
    engine=Mechanism(**protocol["mechanism"])
    jobs=[("replanning",scenario,strategy,"ppo_dual",seed) for scenario in scenarios for strategy in STRATEGIES for seed in seeds]
    if profile!="smoke":
        jobs.extend(("optimizer",scenario,"adaptive",algorithm,seed)
                    for scenario in ("emerging_priority","information_deficit","reduced_endurance")
                    for algorithm in ("single_multi","tuned_dual","rule_dual","ppo_no_gat","ppo_neighbors")
                    for seed in seeds)
    cap=min(61,protocol["configuration"]["budget"])
    data,curves,plans,executed,observations,events,controller_history=[],[],[],[],[],[],[]
    for index,(group,event,strategy,algorithm,seed) in enumerate(jobs):
        identity={"benchmark":case["benchmark"],"month":case["month"],"study":group,
                  "scenario":event,"strategy":strategy,"algorithm":algorithm,"seed":seed}
        def run():
            policy,train_meta,params=_settings(protocol,algorithm,seed,out)
            z=simulate(problem,event,strategy,algorithm=algorithm,policy=policy,seed=seed,
                       mechanism=engine,parameters=params,water=study.water,evaluation_budget=cap,
                       budget=budget_for(cap))
            records=[]
            for item in z["plans"]:
                points=[]
                for line,start,terminal in zip(item["routes"],item["starts"],item["terminals"]):
                    actual=[study.water.coords[start].tolist()]
                    current=start
                    for stop in [*(problem.tasks[i].node for i in line),terminal]:
                        track=study.water.path(current,stop)
                        actual.extend(study.water.coords[track[1:]].tolist())
                        current=stop
                    points.append(actual)
                records.append({**identity,**item,"path_lonlat":points})
            legs=[]
            for item in z["executed"]:
                nodes=study.water.path(item["from_node"],item["to_node"])
                legs.append({**identity,**item,"path_nodes":nodes,"path_lonlat":study.water.coords[nodes].tolist()})
            for k,terminal in enumerate(z["terminal_nodes"]):
                if terminal!=problem.vessels[k].terminal:
                    raise RuntimeError("Simulation failed to return a vessel to its terminal.")
            if len({obs["cell"] for obs in z["observations"]})!=len(z["observations"]):
                raise RuntimeError("Simulation reused an observation reward.")
            return {"metrics":{**identity,**z["metrics"],"training_seed":None if train_meta is None else train_meta["seed"]},
                    "trajectory":[{**identity,**x} for x in z["trajectory"]],"plans":records,"executed":legs,
                    "events":[{**identity,**x} for x in z["events"]],
                    "controller":[{**identity,**x} for x in z["search_history"]],
                    "observations":[{**identity,**x,"cell_id":study.water.nodes.iloc[x["cell"]].cell_id,
                                    "latitude":study.water.nodes.iloc[x["cell"]].latitude,
                                    "longitude":study.water.nodes.iloc[x["cell"]].longitude} for x in z["observations"]]}
        key=f"{group}-{event}-{strategy}-{algorithm}-{seed}"
        row=_cached(out,"dynamic",key,run)
        data.append(row["metrics"])
        for seq,key in [(curves,"trajectory"),(plans,"plans"),(executed,"executed"),(observations,"observations"),
                        (events,"events"),(controller_history,"controller")]:
            seq.extend(row[key])
        if (index+1)%30==0 or index+1==len(jobs):
            print(f"Dynamic {index+1}/{len(jobs)}",flush=True)
    export(out,"dynamic",data)
    export(out,"mission_trajectories",curves)
    export(out,"observation_updates",observations)
    export(out,"dynamic_controller_history",controller_history)
    safe_json(out/"dynamic_plans.json",plans)
    safe_json(out/"executed_routes.json",executed)
    safe_json(out/"dynamic_events.json",events)
    return data


def run(args):
    out=args.output.resolve()/args.profile
    out.mkdir(parents=True,exist_ok=True)
    if args.stage=="figures":
        from .phase3_figures import generate
        files=generate(out)
        print(f"Generated {len(files)} figure groups in {out/'figures'}",flush=True)
        return
    begin=perf_counter()
    from .phase3_ppo import train
    source=args.phase1.resolve()
    study=load_study(source)
    manifest=freeze(out,args.profile,study)
    protocol=select(out,manifest,study)
    all_descriptions=[]
    for case in manifest["cases"]:
        base=build_problem(case,study)
        all_descriptions.append(describe(case,base))
    export(out,"benchmarks",all_descriptions)
    tick=perf_counter()
    policies=train(out,manifest,study,Mechanism(**protocol["mechanism"]),args.profile)
    times={"policy_stage_seconds":perf_counter()-tick}
    if args.stage=="train":
        return
    safe_json(out/"manifests"/"frozen_configuration.json",{
        **protocol,"sources":manifest["sources"],"policy_checkpoints":[
            {"variant":x["variant"],"seed":x["seed"],"checkpoint":x["checkpoint"],"selected_steps":x["selected_steps"]}
            for x in policies]})
    tick=perf_counter()
    benchmarks=static(out,source,manifest,protocol,args.workers or protocol["configuration"]["workers"])
    times["static_seconds"]=perf_counter()-tick
    tick=perf_counter()
    exact_runs=exact(out,study,manifest,protocol,benchmarks)
    timings_exact=perf_counter()-tick
    tick=perf_counter()
    a=ablations(out,study,manifest,protocol)
    b=sensitivity(out,study,manifest,protocol)
    tradeoffs=pareto(out,study,manifest,protocol)
    times.update(exact_seconds=timings_exact,secondary_seconds=perf_counter()-tick)
    tick=perf_counter()
    missions=dynamic(out,study,manifest,protocol)
    times["dynamic_seconds"]=perf_counter()-tick
    from .phase3_statistics import analyze
    results=analyze(out)
    if args.stage=="all":
        from .phase3_figures import generate
        tick=perf_counter()
        files=generate(out)
        times["figure_seconds"]=perf_counter()-tick
    else:
        files=[]
    times["total_seconds"]=perf_counter()-begin
    info={
        "profile":args.profile,"benchmark_count":len(manifest["cases"]),
        "heldout_benchmarks":len(test_cases(manifest)),"static_runs":len(benchmarks),
        "evaluation_seeds":protocol["configuration"]["seeds"], "diagnostic_seeds":protocol["configuration"]["diagnostic_seeds"],
        "training_seeds":sorted({r["seed"] for r in policies}),"policies":len(policies),
        "ppo_transitions":sum(r["steps"] for r in policies),"ppo_training_seconds":sum(r["seconds"] for r in policies),
        "exact_cases":len(exact_runs),"exact_proven":sum(x["proven_optimal"] for x in exact_runs),
        "ablation_runs":len(a),"sensitivity_runs":len(b),"pareto_runs":len(tradeoffs),"dynamic_runs":len(missions),
        "statistical_comparisons":len(results),
        "violations":sum(x["violations"] for x in [*[j["metric"] for j in benchmarks],
                                                    *exact_runs,*a,*b,*tradeoffs,*missions]),
        "figures":len(files),"times":times}
    safe_json(out/"run_summary.json",info)
    print(json.dumps(info,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("all","train","evaluate","figures"),nargs="?",default="all")
    parser.add_argument("--profile",choices=("smoke","research","extended"),default="research")
    parser.add_argument("--output",type=Path,default=OUTPUT)
    parser.add_argument("--phase1",type=Path,default=DEFAULT_PHASE1)
    parser.add_argument("--workers",type=int,choices=range(1,9))
    with threadpool_limits(1):
        run(parser.parse_args())


if __name__=="__main__":
    main()

