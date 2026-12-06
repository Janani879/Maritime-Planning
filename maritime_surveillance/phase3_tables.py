"""Generate the fifteen manuscript tables from saved configuration and results."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .phase3 import OUTPUT,PROJECT
from .phase3_benchmarks import DEFAULT_PHASE1,build_problem,load_study
from .phase3_search import ALGORITHMS, Budget


def markdown(frame):
    def fmt(x):
        if pd.isna(x):
            return "—"
        if isinstance(x,(float,np.floating)):
            return f"{x:.5g}"
        return str(x).replace("|",r"\|").replace("\n"," ")
    header=[str(x).replace("_"," ").title() for x in frame.columns]
    return "\n".join(["| "+" | ".join(header)+" |","| "+" | ".join("---" for _ in header)+" |",
                      *["| "+" | ".join(map(fmt,row))+" |" for row in frame.itertuples(index=False,name=None)]])


def pair_diagnostics(problem):
    n=len(problem.tasks)
    pair=np.zeros((n,n),bool)
    prior=[]
    nodes=problem.nodes
    for vessel in problem.vessels:
        options,_,_,_=problem.feasible_moves(vessel,vessel.start,0.,problem.available)
        eligible=np.isin(np.arange(n),options)
        first=problem.distance[vessel.start,nodes]/vessel.speed
        second=first[:,None]+problem.service[:,None]+problem.distance[np.ix_(nodes,nodes)]/vessel.speed
        returned=second+problem.service[None,:]+problem.distance[nodes,vessel.terminal]/vessel.speed
        ordered=eligible[:,None]&(returned<=vessel.endurance+1e-8)
        if problem.hard_deadlines:
            ordered&=second+vessel.available_at<=problem.deadline[None,:]+1e-8
        pair|=ordered|ordered.T
        for other in prior:
            separated=other[:,None]&eligible[None,:]
            pair|=separated|separated.T
        prior.append(eligible)
    total=n*(n-1)//2
    distances=problem.distance[np.ix_(nodes,nodes)][np.triu_indices(n,k=1)]
    finite=distances[np.isfinite(distances)]
    count=int(np.triu(pair,k=1).sum())
    return {"jointly_feasible_task_pairs":count,"possible_task_pairs":total,
            "joint_pair_fraction":count/max(1,total),
            "median_water_separation_km":float(np.median(finite)) if len(finite) else None}


def generate(out,doc=None):
    out=Path(out)
    directory=out/"tables"
    directory.mkdir(exist_ok=True)
    def read(name):
        path=out/f"{name}.csv"
        return pd.read_csv(path) if path.exists() else pd.DataFrame()
    def json_at(path):
        return json.loads(path.read_text(encoding="utf-8"))
    def config(rows):
        return pd.DataFrame(rows,columns=["symbol_or_parameter","setting","units_or_context"])
    def means(x,groups,fields):
        cols=[c for c in fields if c in x]
        return x.groupby(groups,dropna=False)[cols].mean().reset_index() if not x.empty else pd.DataFrame()

    source=DEFAULT_PHASE1
    annual=pd.read_csv(source/"annual_spi_baseline.csv")
    spi=pd.read_csv(source/"monthly_spi.csv")
    audited=json_at(source/"data_audit.json")
    settings=json_at(source/"model_config.json")["settings"]
    protocol=json_at(out/"manifests/protocol.json")
    instances=json_at(out/"manifests/benchmarks.json")
    policy=json_at(out/"policy_manifest.json")
    bmarks=read("benchmarks").query("split == 'test'").copy()
    byid={c["benchmark"]:c for c in instances["cases"]}
    bmarks["priority_tasks"]=bmarks.benchmark.map(lambda k:sum(t["high"] for t in byid[k]["tasks"]))
    bmarks["priority_ratio"]=bmarks.priority_tasks/bmarks.tasks
    bmarks["seeds"]=bmarks.category.map(lambda x:len(protocol["configuration"]["diagnostic_seeds" if x=="stress" else "seeds"]))
    study=load_study(source)
    pairs=pd.DataFrame([{"benchmark":key,**pair_diagnostics(build_problem(byid[key],study))}
                        for key in bmarks.benchmark])
    bmarks=bmarks.merge(pairs,on="benchmark",validate="one_to_one")
    bmarks.to_csv(out/"benchmark_complexity.csv",index=False)
    static=read("static").query("category != 'stress'")
    all_static=read("static")
    byalgorithm=static.groupby("algorithm")
    actual=byalgorithm.agg(n=("objective","size"),objective=("objective","mean"),sd=("objective","std"),
                         priority=("priority_coverage","mean"),nats=("information_nats","mean"),
                         km=("distance_km","mean"),on_time=("deadline_compliance","mean"),
                         seconds=("runtime_seconds","mean"),violations=("violations","sum")).reset_index()
    counts=audited.get("counts",{})
    datasets=pd.DataFrame([
        ("AIS apparent effort",12,f"{spi.fishing_hours.sum():.3f} marine hours","Hours aggregated to grid","Transmitter availability unknown"),
        ("SAR vessel detections",12,f"{int(spi.unmatched_sar_count.sum()):,} unmatched marine detections","Matched/unmatched audit and marine filtering","No footprint coverage data"),
        ("Vessel encounters",1,f"{int(spi.encounter_count.sum()):,} marine unique events","Deduplicated participant IDs","Uneven observation availability"),
    ],columns=["source","input_files","count_or_mass","preprocessing","coverage_limit"]).assign(period="2022-01 to 2022-12",resolution="0.5°")
    tsettings=settings["tasks"]
    b=Budget()
    s=protocol["fixed_parameters"]
    acfg=config([("Ants",4,"principal population"),("Evaluation budget",protocol["configuration"]["budget"],"complete objective calls"),
                 ("Alpha",b.alpha,"pheromone exponent"),("Beta",b.beta,"heuristic exponent"),
                 ("Exploration",b.exploration,"uniform probability mixture"),("Bounds",f"{b.tau_min}–{b.tau_max}","pheromone units"),
                 ("Lambda",s["mixing"],"tuned fixed"),("Priority evaporation",s["priority_evaporation"],"tuned fixed"),
                 ("Information evaporation",s["information_evaporation"],"tuned fixed"),
                 ("Deposit multiplier",protocol["mechanism"]["deposit_scale"],"peak deposit relative to evaporation"),
                 ("Local evaluations",2,"per principal iteration"),("Reset interval",b.reset_after,"stagnant iterations")])
    phase_cfg=config([("GATv2","2 × 16 heads + 16 hidden decoder","spatial encoder"),("GAT dropout",.15,"dimensionless"),
                      ("Policy","32 × 32 actor and critic","85 features"),("Adam learning rate",.0005,"PPO"),
                      ("Gamma, GAE, clipping",".97, .95, .20","PPO"),("Mixing / evaporation",".05–.95 / .02–.50","continuous"),
                      ("Training episodes","4, 6 or 8 iterations with two ants","interval two"),("Final training steps",sum(r["steps"] for r in policy),"aggregate"),
                      ("Training seeds",", ".join(map(str,sorted({r["seed"] for r in policy}))),"independent policy fit"),
                      ("Splits","February–August / September–October / November–December","train / validation / test")])
    exact=read("exact")
    compare=read("exact_comparison")
    exact_stats=compare.loc[compare.algorithm.eq("ppo_dual")].groupby("benchmark").agg(
        heuristic_mean=("objective","mean"),mean_absolute_gap=("absolute_gap","mean"),
        mean_bound_gap_percent=("bound_gap_percent","mean")).reset_index()
    solver=exact[["benchmark","task_count","proven_optimal","objective","upper_bound","solver_status","solver_gap","runtime_seconds"]].merge(exact_stats,on="benchmark")
    ablation=means(read("ablation"),["factor","level","algorithm"],
                   ["objective","priority_coverage","information_nats","distance_km","runtime_seconds"])
    source_rows=means(read("source_ablation"),["source_configuration"],
                      ["tasks","reachable","spi_mean","spi_at_least_030","priority_rank_correlation","common_objective",
                       "common_priority_coverage","common_information_nats","common_distance_km","regenerated_objective"])
    sensitivity=pd.concat([read("aco_sensitivity").assign(study="ACO"),read("task_generation_sensitivity").assign(study="task generation")])
    sensitivity=means(sensitivity,["study","factor","level"],["tasks","reachable","objective","priority_coverage","information_nats","runtime_seconds"])
    scales=all_static.merge(bmarks[["benchmark","tasks","reachable","vessels","resource_tightness","priority_ratio"]],on="benchmark")
    scales=scales.loc[scales.algorithm.isin(["single_multi","tuned_dual","ppo_dual"])]
    scales=means(scales,["category","algorithm"],["tasks","reachable","vessels","resource_tightness","priority_ratio","objective","runtime_seconds","deadline_compliance"])
    comparisons=read("statistics")
    weights=means(read("objective_weight_sensitivity"),["configuration","algorithm"],
                  ["weight_priority","weight_information","weight_distance","weight_lateness",
                   "priority_coverage","information_nats","distance_km","priority_lateness","reference_objective"])
    dynamic=means(read("dynamic"),["study","scenario","strategy","algorithm"],
                  ["priority_coverage","information_nats","cumulative_mission_reward","distance_km","replans",
                   "mean_replanning_latency_seconds","deadline_compliance","violations"])
    tables=[
        ("Dataset summary",datasets),
        ("Study region and task generation",config([("Grid dimensions",f"{annual.grid_row.nunique()} × {annual.grid_col.nunique()}","latitude × longitude"),
            ("Marine cells",spi.cell_id.nunique(),"grid centers"),("SPI weights",".40 / .40 / .20","AIS / SAR / encounters"),
            *[(k,v,"Phase 1 setting") for k,v in tsettings.items()]])),
        ("Mathematical and operating configuration",config([("C_P, C_I","Unique covered priority / information","fraction"),
            ("D","Fleet water-path distance","km"),("T_k","Available active endurance","hours"),
            ("q_i, b_i","Service duration and service-start deadline","hours"),("x, y, z","Arc, assignment and cell decisions","binary"),
            ("Priority / information / distance / lateness",".46 / .44 / .10 / .18","fixed common weights"),
            ("Simulated vessels",f"{bmarks.vessels.min()}–{bmarks.vessels.max()}","per test case"),
            ("Simulated endurance per vessel",f"{min(v['endurance'] for c in byid.values() for v in c['fleet']):.1f}–{max(v['endurance'] for c in byid.values() for v in c['fleet']):.1f}","hours")])),
        ("ACO and pheromone hyperparameters",acfg),("GAT and PPO configuration",phase_cfg),
        ("Benchmark characteristics",bmarks[["benchmark","tasks","reachable","priority_ratio","vessels","overlap","resource_tightness","conflict","jointly_feasible_task_pairs","joint_pair_fraction","median_water_separation_km","seeds"]]),
        ("Overall algorithm comparison",actual),
        ("Paired tests and effects",comparisons[["comparison","metric","blocks","mean_difference","ci_low","ci_high",
                                               "effect_size","p_holm","wins","ties","losses"]]),
        ("Exact optimization and heuristic gaps",solver),("Component ablation",ablation),
        ("Data-source ablation",source_rows),("Hyperparameter and task-generation sensitivity",sensitivity),
        ("Scalability and resource sensitivity",scales),("Objective-weight sensitivity",weights),
        ("Dynamic mission performance",dynamic),
    ]
    chunks=["# Final scientific tables\n\nThe tables are generated from saved Phase 1 evidence and Phase 3 run files. An em dash denotes an unavailable or inapplicable statistic. Reported objective averages are specific to the corresponding frozen configuration."]
    for j,(title,frame) in enumerate(tables,1):
        stem=f"{j:02d}_{title.lower().replace(' ','_').replace('-','_')}"
        frame.to_csv(directory/f"{stem}.csv",index=False)
        (directory/f"{stem}.tex").write_text(frame.to_latex(index=False,escape=True,float_format=lambda x:f"{x:.5g}"),encoding="utf-8")
        chunks.extend([f"\n## Table {j}. {title}\n",markdown(frame) if not frame.empty else "No completed run file is available for this table."])
    if doc:
        Path(doc).write_text("\n".join(chunks)+"\n",encoding="utf-8")
    manifest_file=out/"figure_manifest.json"
    if manifest_file.exists():
        figures=json_at(manifest_file)
        if isinstance(figures,dict):
            figures=figures.get("figures",[])
        pd.json_normalize(figures).to_csv(out/"FIGURE_MANIFEST.csv",index=False)
        if doc:
            pd.json_normalize(figures).to_csv(Path(doc).parent/"FIGURE_MANIFEST.csv",index=False)
    print(f"Generated {len(tables)} manuscript tables under {directory}.",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--profile",choices=("smoke","research","extended"),default="research")
    cli.add_argument("--output",type=Path,default=OUTPUT)
    args=cli.parse_args()
    generate(args.output.resolve()/args.profile,PROJECT/"FINAL_TABLES.md" if args.profile=="research" else None)

