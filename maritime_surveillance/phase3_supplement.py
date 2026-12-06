"""Source, hyperparameter and complete operational sensitivity experiments."""
from dataclasses import asdict, replace
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics.pairwise import haversine_distances
from threadpoolctl import threadpool_limits

from spatial_intelligence.phase1_tasks import TaskSettings,generate_month_tasks
from .phase2_problem import Task,Weights,evaluate,load_study
from .phase2_search import Budget,Parameters
from .phase3 import OUTPUT,_cached,export
from .phase3_benchmarks import build_problem,safe_json
from .phase3_search import Mechanism,optimize


def diagnostics(p):
    pools=[p.feasible_moves(v,v.start,0.,p.available)[0] for v in p.vessels]
    return {"tasks":len(p.tasks),"reachable":len({int(i) for pool in pools for i in pool}),
            "priority_tasks":sum(t.category=="priority" for t in p.tasks),
            "information_tasks":sum(t.category=="information" for t in p.tasks),
            "mixed_tasks":sum(t.category=="mixed" for t in p.tasks),
            "actual_priority_ratio":float(p.high.mean()) if len(p.high) else 0.,
            "vessels":len(p.vessels),"endurance_hours":sum(v.endurance for v in p.vessels)}


def rebuild(p,study,distance,priority,settings):
    grid=study.water.nodes
    tasks,mapping=generate_month_tasks(grid,distance,p.month,priority,p.observational_uncertainty,
                                      p.persistence,p.variance,p.predictive_variance,p.noise,settings)
    groups=mapping.loc[mapping.inside_footprint.eq(True)].groupby("task_id")
    made=tuple(Task(t.task_id,study.water.ids[t.representative_cell_id],
                    tuple(study.water.ids[c] for c in groups.get_group(t.task_id).cell_id),
                    t.estimated_service_time_hours,20. if t.task_type!="information" else t.deadline_hours,
                    t.task_type!="information",t.task_type) for t in tasks.itertuples())
    return replace(p,tasks=made,priority=priority,reference=None)


def execute(out):
    started=perf_counter()
    study=load_study()
    manifest=json.loads((out/"manifests/benchmarks.json").read_text(encoding="utf-8"))
    protocol=json.loads((out/"manifests/protocol.json").read_text(encoding="utf-8"))
    cases=[c for c in manifest["cases"] if c["split"]=="test" and c["category"]=="medium"]
    cases=cases or [c for c in manifest["cases"] if c["split"]=="test"]
    smaller=manifest["profile"]=="smoke"
    seeds=protocol["configuration"]["diagnostic_seeds"]
    cap=protocol["configuration"]["budget"]
    original=Parameters(**protocol["fixed_parameters"])
    engine=Mechanism(**protocol["mechanism"])
    budget=Budget(iterations=cap,ants=4,local_evaluations=2)
    distance=6371.0088*haversine_distances(np.deg2rad(study.water.coords[:,::-1]))
    cfg=json.loads((study.directory/"model_config.json").read_text(encoding="utf-8"))["settings"]
    task_config=TaskSettings(**cfg["tasks"])
    descriptions={"source_layers":{"full":[.4,.4,.2],"without_ais":[0,.4,.2],"without_sar":[.4,0,.2],
                                    "without_encounters":[.4,.4,0],"ais_only":[1,0,0]},
                 "source_scope":"Recombine saved causal normalized SPI layers. EIG, uncertainty and spatial representations stay fixed.",
                 "paired_evaluation_seeds":seeds,"matched_evaluation_budget":cap,"months":[c["month"] for c in cases]}
    safe_json(out/"manifests"/"supplement.json",descriptions)

    def solve(p,seed,algo="tuned_dual",params=original,b=budget,mechanism=engine,coeff=(1.,1.)):
        z=optimize(p,algo,b,seed,parameters=params,evaluation_budget=cap,capture=False,
                   mechanism=mechanism,heuristic_coefficients=coeff)
        loads=np.array([sum(l["travel_hours"] for l in z.evaluation.legs if l["vessel"]==k)
                        +sum(s["service_hours"] for s in z.evaluation.stops if s["vessel"]==k)
                        for k in range(len(p.vessels))])
        return z,{**z.evaluation.metrics,"runtime_seconds":z.runtime,"evaluations":z.evaluations,
                  "workload_sd_hours":float(loads.std()) if len(loads) else 0.}

    source,aco,urgency,task_rows,weights,extra=[],[],[],[],[],[]
    for case in cases:
        p=build_problem(case,study)
        month=p.month
        tag={"benchmark":case["benchmark"],"month":month}
        spatial=study.tables["monthly_spi"].loc[lambda x:x.month.eq(month)].set_index("cell_id").reindex(study.water.nodes.cell_id)
        layers=spatial[["normalized_fishing","normalized_sar","normalized_encounters"]].to_numpy()
        for label,original_weights in descriptions["source_layers"].items():
            w=np.asarray(original_weights)/sum(original_weights)
            priority=layers@w
            regenerated=rebuild(p,study,distance,priority,task_config)
            matched=replace(p,priority=priority,reference=None)
            spearman=spearmanr(priority,p.priority).statistic if np.ptp(priority)>0 else None
            for seed in seeds:
                def run():
                    z, metrics=solve(matched,seed)
                    common=evaluate(p,z.routes).metrics
                    _, generated=solve(regenerated,seed)
                    return {**tag,"source_configuration":label,"seed":seed,**diagnostics(regenerated),
                            "spi_mean":float(priority.mean()),"spi_at_least_030":int((priority>=.30).sum()),
                            "priority_rank_correlation":spearman,
                            "common_objective":common["objective"],"common_priority_coverage":common["priority_coverage"],
                            "common_information_nats":common["information_nats"],"common_distance_km":common["distance_km"],
                            "regenerated_objective":generated["objective"],
                            "regenerated_information_nats":generated["information_nats"],
                            "regenerated_violations":generated["violations"],**metrics}
                source.append(_cached(out,"source_ablation",f"{case['benchmark']}-{label}-{seed}",run))
        aco_levels={
            "ants":[2,4,8],"beta":[1.,2.,3.],"mixing":[.30,.55,.80],
            "priority_evaporation":[.08,.18,.36],"information_evaporation":[.08,.20,.36],
            "deposit_scale":[.65,1.,1.45],
        }
        for factor,levels in aco_levels.items():
            for level in levels:
                for seed in seeds:
                    def run():
                        b=replace(budget,**{factor:level}) if factor in {"ants","beta"} else budget
                        params=replace(original,**{factor:level}) if factor in vars(original) else original
                        mode=replace(engine,deposit_scale=level) if factor=="deposit_scale" else engine
                        _,row=solve(p,seed,params=params,b=b,mechanism=mode)
                        return {**tag,"seed":seed,"factor":factor,"level":level,**row}
                    aco.append(_cached(out,"aco_sensitivity",f"{case['benchmark']}-{factor}-{level}-{seed}",run))
        score=p.footprints@p.priority
        ranked=np.argsort(-score,kind="stable")
        for ratio in (.02,.05,.10,.15,.20):
            count=max(1,round(ratio*len(p.tasks)))
            selected=set(ranked[:count])
            tasks=tuple(replace(t,high=j in selected,deadline=16. if j in selected else 168.,
                                category="priority" if j in selected else "information") for j,t in enumerate(p.tasks))
            q=replace(p,tasks=tasks,reference=None)
            for seed in seeds:
                def run():
                    _,row=solve(q,seed)
                    return {**tag,"seed":seed,"nominal_priority_ratio":ratio,"high_count":count,**diagnostics(q),**row}
                urgency.append(_cached(out,"urgency",f"{case['benchmark']}-{ratio}-{seed}",run))
        task_levels={"priority_threshold":[.22,.30,.38],"eps_km":[60.,80.,100.],"min_samples":[2,3,4],
                     "gain_threshold":[.03,.05,.10],"information_candidate_limit":[15,30,60],
                     "observation_radius_km":[50.,75.,100.]}
        for factor,levels in task_levels.items():
            for level in levels:
                q=rebuild(p,study,distance,p.priority,replace(task_config,**{factor:level}))
                for seed in seeds:
                    def run():
                        _,row=solve(q,seed)
                        return {**tag,"seed":seed,"factor":factor,"level":level,**diagnostics(q),**row}
                    task_rows.append(_cached(out,"task_sensitivity",f"{case['benchmark']}-{factor}-{level}-{seed}",run))
        for label,weights_object in {
            "balanced":p.weights,"priority":Weights(.70,.20,.10,.18),"information":Weights(.20,.70,.10,.18),
            "distance":Weights(.46,.44,.30,.18),"deadline":Weights(.46,.44,.10,.45),
        }.items():
            q=replace(p,weights=weights_object)
            for seed in seeds:
                for algo in ("tuned_dual","single_multi"):
                    def run():
                        z,row=solve(q,seed,algo)
                        return {**tag,"seed":seed,"configuration":label,"algorithm":algo,
                                "reference_objective":evaluate(p,z.routes).objective,
                                **{f"weight_{k}":v for k,v in asdict(weights_object).items()},**row}
                    weights.append(_cached(out,"weight_sensitivity",f"{case['benchmark']}-{label}-{algo}-{seed}",run))
        variants={"full_heuristic":(p,(1.,1.)),"without_priority_heuristic":(p,(0.,1.)),
                  "without_information_heuristic":(p,(1.,0.))}
        rng=np.random.default_rng(month*1917)
        anchor=int(rng.choice(p.nodes))
        independent=rng.random(len(p.priority))<.20
        contiguous=np.zeros(len(independent),bool)
        contiguous[np.argsort(distance[anchor])[:max(1,round(.20*len(contiguous)))]]=True
        for name,mask in (("random_missingness",independent),("clustered_missingness",contiguous)):
            var=p.variance*(1+.5*mask)
            q=replace(p,variance=var,information=.5*np.log1p(var/p.noise),
                      observational_uncertainty=np.minimum(1.,p.observational_uncertainty+.2*mask),reference=None)
            variants[name]=(q,(1.,1.))
        var=p.variance*1.5
        variants["higher_predictive_variance"]=(replace(p,variance=var,information=.5*np.log1p(var/p.noise),reference=None),(1.,1.))
        for label,(q,coeff) in variants.items():
            for seed in seeds:
                def run():
                    _,row=solve(q,seed,coeff=coeff)
                    return {**tag,"seed":seed,"configuration":label,**diagnostics(q),**row}
                extra.append(_cached(out,"extra_robustness",f"{case['benchmark']}-{label}-{seed}",run))
    records={"source_ablation":source,"aco_sensitivity":aco,"priority_ratio":urgency,
             "task_generation_sensitivity":task_rows,"objective_weight_sensitivity":weights,"extra_robustness":extra}
    for key,values in records.items():
        export(out,key,values)
    result={"counts":{k:len(v) for k,v in records.items()},"seconds":perf_counter()-started,
            "violations":sum(r["violations"]+r.get("regenerated_violations",0) for v in records.values() for r in v)}
    safe_json(out/"supplement_summary.json",result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile",choices=("smoke","research","extended"),default="research")
    parser.add_argument("--output",type=Path,default=OUTPUT)
    with threadpool_limits(1):
        args=parser.parse_args()
        execute(args.output.resolve()/args.profile)

