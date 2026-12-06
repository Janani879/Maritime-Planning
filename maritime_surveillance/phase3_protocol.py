"""Predeclared validation-only experiment selection and execution profiles."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from .phase2_search import Budget,Parameters
from .phase3_benchmarks import build_problem,safe_json
from .phase3_ppo import anytime_auc
from .phase3_search import Mechanism,optimize

PROFILES={
    "smoke":{"seeds":[710],"diagnostic_seeds":[710],"budget":31,"stress_budget":61,"workers":1,"exact_seconds":1.},
    "research":{"seeds":list(range(710,730)),"diagnostic_seeds":[710,711,712],"budget":101,
                "stress_budget":251,"workers":4,"exact_seconds":3.},
    "extended":{"seeds":list(range(710,750)),"diagnostic_seeds":list(range(710,716)),"budget":251,
                "stress_budget":501,"workers":4,"exact_seconds":15.},
}

CHECKPOINTS=(5,10,20,31,50,75,100,101,150,250,251,500,501,1000)


def _validation(problem, algorithm, parameters, mechanism, seed, budget=51):
    search=Budget(iterations=13,ants=4,local_evaluations=1)
    r=optimize(problem,algorithm,search,seed,parameters=parameters,capture=True,
               mechanism=mechanism,evaluation_budget=budget)
    return {"objective":r.evaluation.objective,"anytime_auc":anytime_auc(r.anytime,budget),
            "ratio_p":float(np.mean([h["ratio_p"] for h in r.convergence])),
            "divergence":float(np.mean([h["divergence"] or 0 for h in r.convergence])),
            "evaluations":r.evaluations,"seconds":r.runtime}


def select(out,manifest,study):
    file=Path(out)/"manifests"/"protocol.json"
    if file.exists():
        return json.loads(file.read_text(encoding="utf-8"))
    cases=[c for c in manifest["cases"] if c["split"]=="validation" and c["category"]!="stress"]
    ps=[(c,build_problem(c,study)) for c in cases]
    rows=[]
    mechanism_cases={
        "legacy_credit_deposit":Mechanism(split_credit=False,scaled_deposit=False),
        "split_legacy_deposit":Mechanism(scaled_deposit=False),
        "split_normalized_low":Mechanism(deposit_scale=.65),
        "split_normalized":Mechanism(),
        "split_normalized_high":Mechanism(deposit_scale=1.45),
    }
    for name, mechanism in mechanism_cases.items():
        for case,p in ps:
            for seed in (71,97):
                rows.append({"group":"mechanism","setting":name,"benchmark":case["benchmark"],
                             "month":case["month"],"seed":seed,**_validation(p,"fixed_dual",None,mechanism,seed)})
    table=pd.DataFrame(rows)
    stats=table.groupby("setting").anytime_auc.mean()
    # Equal overlap sharing is retained as a correctness refinement under every final configuration.
    selected=max((n for n in mechanism_cases if mechanism_cases[n].split_credit),
                 key=lambda n:(round(float(stats[n]),6),n=="split_normalized",-abs(mechanism_cases[n].deposit_scale-1)))
    mechanism=mechanism_cases[selected]
    fixed_grid={
        "reference":Parameters(),"equal_low":Parameters(.5,.10,.10),"priority":Parameters(.70,.16,.26),
        "information":Parameters(.30,.26,.16),"independent":Parameters(.5,.10,.32),
        "equal_high":Parameters(.5,.32,.32),
    }
    for name,params in fixed_grid.items():
        for case,p in ps:
            for seed in (71,97):
                rows.append({"group":"fixed_parameters","setting":name,"benchmark":case["benchmark"],
                             "month":case["month"],"seed":seed,**_validation(p,"tuned_dual",params,mechanism,seed)})
    for case,p in ps:
        if case["category"]=="large":
            continue
        for name,action in (("low",Parameters(.05,.02,.02)),("high",Parameters(.95,.50,.50)),
                            ("priority_evaporation",Parameters(.55,.5,.02)),
                            ("information_evaporation",Parameters(.55,.02,.5))):
            for seed in (71,97):
                rows.append({"group":"intervention","setting":name,"benchmark":case["benchmark"],
                             "month":case["month"],"seed":seed,**_validation(p,"fixed_dual",action,mechanism,seed)})
    table=pd.DataFrame(rows)
    table.to_csv(Path(out)/"validation_tuning.csv",index=False)
    values=table.query("group == 'fixed_parameters'").groupby("setting").anytime_auc.mean()
    choice=max(fixed_grid,key=lambda k:(round(float(values[k]),6),k=="reference"))
    result={"profile":manifest["profile"],"configuration":PROFILES[manifest["profile"]],
            "selection_rule":"Highest rounded mean validation anytime score; predeclared reference on exact tie",
            "mechanism":vars(mechanism),"selected_mechanism":selected,"fixed_parameters":vars(fixed_grid[choice]),
            "selected_fixed_parameters":choice,"validation_months":[9,10],"test_months":[11,12],
            "checkpoints":CHECKPOINTS,"principal_categories":["small","medium","large"],
            "planning_units":"Paired optimization seeds within benchmarks; instances within two parent historical months."}
    safe_json(file,result)
    return result

