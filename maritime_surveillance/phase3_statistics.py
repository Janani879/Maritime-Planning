"""Matched analyses with scenario-level aggregation and parent-month blocking."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

MAIN=("traditional_aco","adapted_apb","aligned_apb","single_multi","fixed_dual",
      "tuned_dual","rule_dual","random_dual","ppo_no_gat","ppo_neighbors")


def holm(p):
    p=np.asarray(p,float)
    order=np.argsort(p,kind="stable")
    values=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    adjusted=np.empty_like(values)
    adjusted[order]=values
    return adjusted


def signflip(values,seed=225):
    values=np.asarray(values,float)
    if not len(values):
        return np.nan
    observed=abs(values.mean())
    if len(values)<=16:
        signs=np.array(list(product((-1,1),repeat=len(values))),dtype=np.int8)
    else:
        signs=np.random.default_rng(seed).choice((-1,1),size=(9999,len(values)))
    null=np.abs(signs@values/len(values))
    extreme=int((null>=observed-1e-12).sum())
    return (extreme+1)/(len(null)+1) if len(values)>16 else extreme/len(null)


def block_interval(values,seed=1273):
    values=np.asarray(values,float)
    if len(values)<=1:
        return None,None
    rng=np.random.default_rng(seed)
    simulated=rng.choice(values,size=(8000,len(values)),replace=True).mean(axis=1)
    return tuple(map(float,np.quantile(simulated,[.025,.975])))


def contrast(frame, variant, reference, *, value="objective", group="algorithm", parent="month",
             instance="benchmark", family="static"):
    selected=frame.loc[frame[group].isin([variant,reference])]
    if variant==reference or not {variant,reference}.issubset(set(selected[group])):
        return None
    columns=list(dict.fromkeys([parent,instance,"seed"]))
    paired=selected.pivot_table(index=columns,columns=group,values=value,aggfunc="first").dropna(subset=[variant,reference])
    if paired.empty:
        return None
    delta=paired[variant]-paired[reference]
    unit=delta.groupby(level=instance).mean()
    parent_means=delta.groupby(level=parent).mean()
    lo,hi=block_interval(parent_means.to_numpy())
    nonzero=unit[np.abs(unit)>1e-9]
    weights=rankdata(nonzero.abs())
    effect=float(np.dot(weights,np.sign(nonzero))/weights.sum()) if len(nonzero) else 0.
    absolute=float(delta.mean())
    base=float(paired[reference].mean())
    return {"comparison":f"{variant} vs {reference}","variant":variant,"reference":reference,"metric":value,
            "family":family,"parent_block":parent,"blocks":len(parent_means),"instances":len(unit),"pairs":len(delta),
            "mean_difference":absolute,"median_difference":float(delta.median()),
            "sd_paired_difference":float(delta.std()) if len(delta)>1 else None,
            "iqr_difference":float(delta.quantile(.75)-delta.quantile(.25)),
            "relative_percent":100*absolute/abs(base) if abs(base)>1e-8 else None,
            "ci_low":lo,"ci_high":hi,"effect_size":effect,"effect_type":"instance_rank_biserial",
            "wins":int((delta>1e-9).sum()),"ties":int((np.abs(delta)<=1e-9).sum()),
            "losses":int((delta<-1e-9).sum()),"p":signflip(parent_means.to_numpy())}


def _algorithm_summary(static):
    records=[]
    for algo,rows in static.groupby("algorithm"):
        for metric in ("objective","priority_coverage","information_coverage","distance_km","deadline_compliance",
                       "vessel_hours","unique_cells","runtime_seconds","anytime_auc"):
            vals=rows[metric]
            lo,hi=block_interval(rows.groupby("month")[metric].mean())
            records.append({"algorithm":algo,"metric":metric,"n":len(rows),"mean":vals.mean(),
                            "median":vals.median(),"std":vals.std(),"q1":vals.quantile(.25),
                            "q3":vals.quantile(.75),"iqr":vals.quantile(.75)-vals.quantile(.25),
                            "ci_low":lo,"ci_high":hi})
    return pd.DataFrame(records)


def analyze(out):
    out=Path(out)
    static=pd.read_csv(out/"static.csv").query("category != 'stress'")
    summary=_algorithm_summary(static)
    summary.to_csv(out/"summary_statistics.csv",index=False)
    contrasts=[]
    for variant,ref in [*(("ppo_dual",r) for r in MAIN),("tuned_dual","single_multi"),
                        ("fixed_dual","single_multi")]:
        for metric in ("objective","anytime_auc"):
            row=contrast(static,variant,ref,value=metric,family=f"static_{metric}")
            if row is not None:
                contrasts.append(row)
    ablation=pd.read_csv(out/"ablation.csv")
    mechanisms=ablation.query("factor == 'mechanism'").copy()
    mechanisms["control"]=mechanisms.level
    for level in mechanisms.control.unique():
        if level=="reference":
            continue
        row=contrast(mechanisms,"reference",level,group="control",family="ablations")
        if row is not None:
            contrasts.append(row)
    local=ablation.query("factor == 'local_search' and algorithm == 'fixed_dual'")
    for level in ("none","standard"):
        row=contrast(local,"limited",level,group="level",family="ablations")
        if row is not None:
            contrasts.append(row)
    dynamic=pd.read_csv(out/"dynamic.csv").query("study == 'replanning'")
    for left,right in (("adaptive","static"),("periodic","static"),("adaptive","periodic")):
        for metric in ("cumulative_mission_reward","information_nats","modeled_variance_reduction"):
            row=contrast(dynamic,left,right,value=metric,group="strategy",parent="scenario",instance="scenario",
                         family=f"dynamic_simulated_{metric}")
            if row is not None:
                contrasts.append(row)
    results=pd.DataFrame(contrasts)
    results["p_holm"]=results.groupby("family")["p"].transform(holm)
    results.to_csv(out/"statistics.csv",index=False)
    directory=out/"tables"
    directory.mkdir(exist_ok=True)
    names={"baseline":summary.query("metric in ['objective','priority_coverage','information_coverage','distance_km','deadline_compliance']").pivot(
                index="algorithm",columns="metric",values="mean").reset_index(),
           "exact":pd.read_csv(out/"exact.csv").drop(columns=["enumeration"],errors="ignore"),
           "paired":results,
           "dynamic":dynamic.pivot_table(index="scenario",columns="strategy",values="cumulative_mission_reward").reset_index(),
           "benchmarks":pd.read_csv(out/"benchmarks.csv").query("split == 'test'")}
    for name,table in names.items():
        table.to_csv(directory/f"{name}.csv",index=False)
        (directory/f"{name}.tex").write_text(table.to_latex(index=False,escape=True,float_format=lambda x:f"{x:.5g}"),
                                            encoding="utf-8")
    action=pd.read_csv(out/"pheromone_diagnostics.csv")
    action=action[action.algorithm.str.startswith("ppo_")]
    columns=["mixing","priority_evaporation","information_evaporation"]
    action.groupby(["category","algorithm"])[columns].agg(["mean","std","min","max"]).to_csv(out/"ppo_action_summary.csv")
    return results

