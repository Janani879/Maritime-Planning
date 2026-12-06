"""Chronologically validated PPO search control and matched state ablations."""
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import json

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from .phase2_search import Budget
from .ppo import ActionBounds, encode_state as original_state
from .phase3_benchmarks import SPLITS, build_problem, safe_json
from .phase3_search import Search, Mechanism, optimize

VARIANTS=("ppo_dual","ppo_no_gat","ppo_neighbors")


def prepare_state(problem, water):
    j=np.arange(len(problem.tasks))
    p,i=problem.marginal(~problem.initial_covered,j)
    relation=float(np.corrcoef(p,i)[0,1]) if len(p)>1 and p.std()>1e-9 and i.std()>1e-9 else 0.
    factor=1-problem.eligible.sum()/max(1,problem.footprints.sum())
    problem.feature_context=np.array([relation,factor],dtype=np.float32)
    signals=np.column_stack([problem.priority,problem.information,np.sqrt(problem.predictive_variance),
                             problem.observational_uncertainty,problem.persistence,problem.mean,
                             np.sqrt(problem.variance),problem.footprints.any(axis=0)])
    weights=water.graph.copy()
    weights.data=1/weights.data
    numerator=weights@signals
    den=np.asarray(weights.sum(axis=1)).ravel()
    neighborhood=np.divide(numerator,den[:,None],out=np.zeros_like(numerator),where=den[:,None]>0)
    mask=problem.eligible
    neighborhood=neighborhood[mask] if mask.any() else neighborhood
    problem.neighbor_state=np.tanh(np.stack([neighborhood.mean(axis=0),neighborhood.std(axis=0),
                                         np.quantile(neighborhood,.25,axis=0),np.quantile(neighborhood,.75,axis=0)]).ravel())
    return problem


def state(search,variant):
    problem=search.problem
    values=original_state(search,use_gat=variant=="ppo_dual")
    if variant=="ppo_neighbors":
        values[-32:]=getattr(problem,"neighbor_state",np.zeros(32))
    return np.r_[values,getattr(problem,"feature_context",np.zeros(2))].astype(np.float32)


def controller(model, variant):
    if variant not in VARIANTS:
        raise ValueError("Unknown policy representation.")
    def select(search):
        raw,_=model.predict(state(search,variant),deterministic=True)
        return ActionBounds().map(raw)
    return select


def load_policy(root,variant,seed=None):
    root=Path(root)
    rows=json.loads((root/"policy_manifest.json").read_text(encoding="utf-8"))
    selected=sorted((r for r in rows if r["variant"]==variant),key=lambda r:r["seed"])
    if not selected:
        raise ValueError(f"No saved {variant} policy in this profile.")
    row=selected[0] if seed is None else selected[int(seed)%len(selected)]
    model=PPO.load(root/row["checkpoint"],device="cpu")
    return controller(model,variant),row


def anytime_auc(record, budget):
    values=np.asarray(record,dtype=float)
    ticks=np.arange(1,budget+1)
    idx=np.maximum(0,np.searchsorted(values[:,0],ticks,side="right")-1)
    return float(values[idx,1].mean())


class TrainingEnv(gym.Env):
    def __init__(self, problems, variant, mechanism):
        if not problems or any(p.month not in SPLITS["training"] for p in problems):
            raise ValueError("Training environment accepts only February–August scenarios.")
        self.problems,self.variant,self.mechanism=problems,variant,mechanism
        self.observation_space=gym.spaces.Box(-1,1,(85,),np.float32)
        self.action_space=gym.spaces.Box(-1,1,(3,),np.float32)
        self.search=None

    def reset(self, *,seed=None,options=None):
        super().reset(seed=seed)
        p=self.problems[int(self.np_random.integers(len(self.problems)))]
        budget=Budget(iterations=int(self.np_random.choice([4,6,8])),ants=2,local_evaluations=0)
        self.search=Search(p,self.variant,budget,int(self.np_random.integers(2**31)),capture=False,
                           mechanism=self.mechanism,spread=float(self.np_random.choice([0.,.1,.25])))
        return state(self.search,self.variant),{"month":p.month}

    def step(self,action):
        s=self.search
        if s is None or s.iteration>=s.budget.iterations:
            raise RuntimeError("Reset before stepping.")
        params=ActionBounds().map(action)
        old,count=s.best.objective,s.evaluations
        for _ in range(min(2,s.budget.iterations-s.iteration)):
            s.step(params)
        finished=s.iteration==s.budget.iterations
        block=np.mean([r[1] for r in s.record if r[0]>count])
        horizon=s.budget.ants*s.budget.iterations
        reward=.8*(s.best.objective-old)+.15*block*(s.evaluations-count)/horizon
        reward+=.15*s.best.objective*finished-.002*(s.evaluations-count)/horizon
        info={"objective":s.best.objective,"improvement":s.best.objective-old,"month":s.problem.month,
              "iteration":s.iteration,"evaluations":s.evaluations-count,**vars(params)}
        return state(s,self.variant),float(reward),finished,False,info


class History(BaseCallback):
    def __init__(self):
        super().__init__()
        self.actions,self.losses=[],[]

    def _on_step(self):
        info={k:v for k,v in self.locals["infos"][0].items() if k in
              {"objective","improvement","month","iteration","evaluations","mixing",
               "priority_evaporation","information_evaporation"}}
        self.actions.append({"step":self.num_timesteps,"reward":float(self.locals["rewards"][0]),**info,
                             "episode_end":bool(self.locals["dones"][0])})
        return True

    def _record(self):
        keys={"actor_loss":"policy_gradient_loss","critic_loss":"value_loss","entropy":"entropy_loss",
              "approx_kl":"approx_kl","explained_variance":"explained_variance"}
        values=self.model.logger.name_to_value
        if "train/approx_kl" in values and (not self.losses or self.losses[-1]["step"]!=self.model.num_timesteps):
            self.losses.append({"step":self.model.num_timesteps,**{
                name:float((-1 if name=="entropy" else 1)*values["train/"+key])
                for name,key in keys.items() if np.isfinite(values.get("train/"+key,np.nan))}})

    def _on_rollout_start(self):
        self._record()

    def _on_training_end(self):
        self._record()


def validation(model, variant, cases, seed, mechanism, step):
    budget=Budget(iterations=14,ants=4,local_evaluations=1)
    rows=[]
    for case,p in cases:
        result=optimize(p,variant,budget,seed,policy=controller(model,variant),interval=2,
                        evaluation_budget=61,capture=False,mechanism=mechanism)
        rows.append({"benchmark":case["benchmark"],"month":p.month,"variant":variant,"seed":seed,
                    "step":step,"objective":result.evaluation.objective,"anytime_auc":anytime_auc(result.anytime,61)})
    return rows


def train(out,manifest,study,mechanism,profile,*,seeds=None):
    out=Path(out)
    policies=out/"policies"
    policies.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    seeds=seeds or ([42] if profile=="smoke" else [42,133,251])
    stages=([64,128] if profile=="smoke" else [512,2048,8192] if profile=="extended" else [512,2048])
    spec=manifest["cases"]
    training=[]
    validate=[]
    for case in spec:
        if case["split"]=="test":
            continue
        if case["split"]=="validation" and case["category"]!="stress":
            validate.append((case,prepare_state(build_problem(case,study),study.water)))
        if case["split"]=="training" and (case["category"]!="large" or case["month"] in {3,6,8}):
            p=build_problem(case,study)
            if len(p.tasks)>22:
                # Fixed resource-scarce subset, selected without validation scores.
                rng=np.random.default_rng(100+case["month"])
                selected=sorted(rng.choice(len(p.tasks),22,replace=False).tolist())
                p=replace(p,tasks=tuple(p.tasks[i] for i in selected),reference=None)
            training.append(prepare_state(p,study.water))
    refs=[]
    for case,p in validate:
        for algorithm in ("tuned_dual","rule_dual"):
            result=optimize(p,algorithm,Budget(iterations=14,ants=4,local_evaluations=1),42,
                            evaluation_budget=61,capture=False,mechanism=mechanism)
            refs.append({"benchmark":case["benchmark"],"month":p.month,"variant":algorithm,"seed":42,"step":0,
                         "objective":result.evaluation.objective,"anytime_auc":anytime_auc(result.anytime,61)})
    metadata,actions,losses,valid=[],[],[],refs
    for variant in VARIANTS:
        for seed in seeds:
            key=f"{variant}-{seed}"
            file=policies/f"{key}.json"
            if file.is_file():
                old=json.loads(file.read_text(encoding="utf-8"))
                if old.get("stages")==stages and old.get("mechanism")==vars(mechanism):
                    metadata.append(old)
                    actions.extend(pd.read_csv(policies/f"{key}-actions.csv").to_dict("records"))
                    losses.extend(pd.read_csv(policies/f"{key}-losses.csv").replace({np.nan:None}).to_dict("records"))
                    valid.extend(pd.read_csv(policies/f"{key}-validation.csv").to_dict("records"))
                    print(f"Resumed policy {key}",flush=True)
                    continue
            elapsed=perf_counter()
            env=TrainingEnv(training,variant,mechanism)
            model=PPO("MlpPolicy",env,n_steps=64,batch_size=32,n_epochs=4,learning_rate=.0005,
                      gamma=.97,gae_lambda=.95,clip_range=.20,ent_coef=.015,
                      policy_kwargs={"net_arch":{"pi":[32,32],"vf":[32,32]}},device="cpu",seed=seed,verbose=0)
            callback=History()
            initial={k:v.detach().clone() for k,v in model.policy.named_parameters()}
            current=0
            best=-np.inf
            records=[]
            chosen=0
            for stop in stages:
                if stop>2048 and (len(records)<2*len(validate) or
                        np.mean([r["anytime_auc"] for r in records[-len(validate):]]) -
                        np.mean([r["anytime_auc"] for r in records[-2*len(validate):-len(validate)]])<.002):
                    break
                model.learn(total_timesteps=stop-current,callback=callback,reset_num_timesteps=False)
                current=model.num_timesteps
                saved=policies/f"{key}-{current}.zip"
                model.save(saved)
                rows=validation(model,variant,validate,seed,mechanism,current)
                records.extend(rows)
                actual=np.mean([x["anytime_auc"] for x in rows])
                if actual>best+1e-10:
                    best,chosen,snapshot=float(actual),current,saved
                print(f"{key}: {current} steps, validation anytime {actual:.5f}",flush=True)
            diff={name:float((value.detach()-initial[name]).norm()) for name,value in model.policy.named_parameters()}
            actor=sum(v for k,v in diff.items() if "policy_net" in k or "action_net" in k or k=="log_std")
            critic=sum(v for k,v in diff.items() if "value_net" in k)
            record={"variant":variant,"seed":seed,"checkpoint":snapshot.relative_to(out).as_posix(),
                    "steps":current,"selected_steps":chosen,"validation_anytime":best,"seconds":perf_counter()-elapsed,
                    "actor_parameter_change":actor,"critic_parameter_change":critic,"stages":stages,
                    "mechanism":vars(mechanism),"training_months":sorted({p.month for p in training})}
            added=[{"variant":variant,"seed":seed,**v} for v in callback.actions]
            log=[{"variant":variant,"seed":seed,**v} for v in callback.losses]
            pd.DataFrame(added).to_csv(policies/f"{key}-actions.csv",index=False)
            pd.DataFrame(log).to_csv(policies/f"{key}-losses.csv",index=False)
            pd.DataFrame(records).to_csv(policies/f"{key}-validation.csv",index=False)
            safe_json(file,record)
            actions.extend(added)
            losses.extend(log)
            valid.extend(records)
            metadata.append(record)
    safe_json(out/"policy_manifest.json",metadata)
    pd.DataFrame(actions).to_csv(out/"ppo_training.csv",index=False)
    pd.DataFrame(losses).to_csv(out/"ppo_losses.csv",index=False)
    pd.DataFrame(valid).to_csv(out/"ppo_validation.csv",index=False)
    return metadata

