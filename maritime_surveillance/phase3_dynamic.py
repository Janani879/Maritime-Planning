"""Expanded controlled event schedules for the shared execution simulator."""
from dataclasses import replace
import numpy as np

from .phase2_dynamic import DynamicSettings, STRATEGIES, simulate as run_phase2
from .phase2_search import Budget
from .phase3_ppo import prepare_state
from .phase3_search import Mechanism,optimize

SCENARIOS=("stable","emerging_priority","multiple_hotspots","shifting_hotspot","increasing_uncertainty",
           "information_deficit","sequential_changes","vessel_unavailable","reduced_endurance",
           "service_duration","deadline_change","delayed_vessel")
EVENTS=frozenset(SCENARIOS)


def default_schedule(scenario, epoch):
    if scenario=="stable":
        return []
    if scenario=="sequential_changes":
        return [{"epoch":epoch,"scenario":"emerging_priority"},
                {"epoch":epoch+1,"scenario":"information_deficit"}]
    return [{"epoch":0 if scenario=="delayed_vessel" else epoch,"scenario":scenario}]


def simulate(problem,scenario,strategy,*,algorithm="rule_dual",policy=None,seed=42,interval=2,
             budget=Budget(iterations=8,ants=4,local_evaluations=2),settings=DynamicSettings(),
             schedule=None,forced_epochs=(),water=None,mechanism=Mechanism(),parameters=None,
             progress=None,cancel=None,evaluation_budget=None):
    if scenario not in SCENARIOS or strategy not in STRATEGIES:
        raise ValueError("Unknown dynamic scenario or replanning strategy.")
    deck=default_schedule(scenario,settings.event_epoch) if schedule is None else list(schedule)
    if len(deck)>3 or any(e["scenario"] not in EVENTS or not 0<=e["epoch"]<settings.max_epochs for e in deck):
        raise ValueError("Use at most three valid events within the mission horizon.")
    if any(not 0<=epoch<settings.max_epochs for epoch in forced_epochs):
        raise ValueError("Replan epoch lies outside the mission horizon.")
    rng=np.random.default_rng(np.random.SeedSequence([seed,117]))
    targets=np.arange(len(problem.tasks))
    rng.shuffle(targets)
    task_rank=np.r_[targets[~problem.high[targets]],targets[problem.high[targets]]].astype(int)
    affected_history=[]

    def hook(p,epoch,elapsed,latent,process_noise,outage):
        today=[e["scenario"] for e in deck if e["epoch"]==epoch]
        tasks=list(p.tasks)
        vessels=list(p.vessels)
        priority=p.priority.copy()
        variance=p.variance.copy()
        changed=set()
        amount=0.
        withdraw=None
        offset=sum(e["epoch"]<epoch for e in deck)
        for index,event in enumerate(today):
            target=int(task_rank[(offset+index)%len(task_rank)]) if len(task_rank) else None
            ids=[] if target is None else [target]
            if event=="multiple_hotspots" and len(task_rank)>1:
                ids.append(int(task_rank[(offset+index+max(1,len(task_rank)//2))%len(task_rank)]))
            cells=np.array(sorted({c for j in ids for c in tasks[j].cells}),dtype=int)
            if event in {"emerging_priority","multiple_hotspots","shifting_hotspot"}:
                if event=="shifting_hotspot" and len(task_rank)>1:
                    origin=int(task_rank[-1])
                    old=np.asarray(tasks[origin].cells,dtype=int)
                    change=.35*priority[old]
                    priority[old]-=change
                    latent[old]-=.5*change
                    changed.update(old)
                boost=np.minimum(1.,priority[cells]+settings.priority_increase)-priority[cells]
                priority[cells]+=boost
                latent[cells]+=.5*boost
                amount=max(amount,float(boost.mean()) if len(boost) else 0.)
                for j in ids:
                    if j not in p.completed:
                        tasks[j]=replace(tasks[j],high=True,deadline=min(tasks[j].deadline,elapsed+settings.urgency_hours))
                changed.update(cells)
            elif event in {"increasing_uncertainty","information_deficit"}:
                if event=="increasing_uncertainty" and target is not None:
                    nearby=np.argsort(p.distance[tasks[target].node,p.nodes],kind="stable")[:3]
                    cells=np.array(sorted({c for j in nearby for c in tasks[j].cells}),dtype=int)
                old=.5*np.log1p(variance[cells]/p.noise[cells])
                increment=settings.variance_increase*(.55 if event=="increasing_uncertainty" else 1.)
                variance[cells]+=increment
                latent[cells]+=process_noise[cells]
                new=.5*np.log1p(variance[cells]/p.noise[cells])
                amount=max(amount,float((new-old).mean()) if len(cells) else 0.)
                changed.update(cells)
            elif event=="vessel_unavailable":
                if outage is not None and vessels[outage].endurance>0:
                    withdraw=outage
                    amount=max(amount,1.)
            elif event=="reduced_endurance":
                before=sum(v.endurance for v in vessels)
                vessels=[replace(v,endurance=min(v.endurance,max(p.distance[v.start,v.terminal]/v.speed,
                                                                 v.endurance*settings.endurance_factor))) for v in vessels]
                amount=max(amount,(before-sum(v.endurance for v in vessels))/max(1.,before))
            elif event in {"deadline_change","service_duration"}:
                for j in ids:
                    if j not in p.completed:
                        if event=="deadline_change":
                            tasks[j]=replace(tasks[j],high=True,deadline=min(tasks[j].deadline,elapsed+5.))
                        else:
                            tasks[j]=replace(tasks[j],service=tasks[j].service+2.5)
                        changed.update(tasks[j].cells)
                        amount=max(amount,.25)
            elif event=="delayed_vessel" and outage is not None:
                vessels[outage]=replace(vessels[outage],available_at=vessels[outage].available_at+8.)
                amount=max(amount,.25)
        if today:
            affected_history.append({"epoch":epoch,"scenarios":today,"affected_cells":sorted(map(int,changed)),
                                     "magnitude":amount,"withdrawn_vessel":withdraw})
        return {"tasks":tuple(tasks),"vessels":tuple(vessels),"priority":priority,"variance":variance,
                "event":" + ".join(today),"affected_cells":sorted(map(int,changed)),
                "magnitude":amount,"withdraw":withdraw} if today else None

    def planner(p,algo,b,seed,**kwargs):
        if water is not None:
            prepare_state(p,water)
        return optimize(p,algo,b,seed,mechanism=mechanism,parameters=parameters,
                        evaluation_budget=evaluation_budget,cancel=cancel,**kwargs)
    result=run_phase2(problem,"stable",strategy,algorithm=algorithm,policy=policy,seed=seed,interval=interval,
                      budget=budget,settings=settings,event_hook=hook,forced_epochs=forced_epochs,
                      last_event_epoch=max([settings.event_epoch,*forced_epochs,*(e["epoch"] for e in deck)]),
                      searcher=planner,extra_events=9,progress=progress,cancel=cancel)
    result.update(scenario=scenario,events=affected_history,schedule=deck)
    result["metrics"]["unserved_priority_tasks"]=result["metrics"]["high_tasks"]-result["metrics"]["high_on_time"]
    result["metrics"]["reoptimization_cost"]=settings.replanning_cost*result["metrics"]["replans"]
    return result

