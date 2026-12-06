"""Frozen, chronologically split real-data-derived fleet scenarios."""
from dataclasses import asdict, replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

from .phase2_problem import DEFAULT_PHASE1, Task, Vessel, Weights, load_study
from .phase3_search import Search

PHASE2 = Path(__file__).resolve().parents[1] / "outputs/phase2/v1/research"
SPLITS = {"training": tuple(range(2,9)), "validation": (9,10), "test": (11,12)}
CATEGORIES = {"small": (8,1,31.), "medium": (22,2,32.), "large": (42,3,38.), "stress": (72,4,44.)}
ANCHORS = [(14.5,69.0),(18.5,71.5),(10.5,71.),(20.5,67.),(12.,66.0)]


def safe_json(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(value,indent=2,allow_nan=False,
                               default=lambda x:x.tolist() if isinstance(x,(np.ndarray,np.generic)) else str(x)),
                    encoding="utf-8")
    temp.replace(path)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes(phase1=DEFAULT_PHASE1):
    root = Path(phase1)
    return {
        "phase1": {name:file_hash(root/name) for name in (
            "patrol_tasks.csv","task_cell_mapping.csv","monthly_spi.csv","predictive_information.csv",
            "graph_nodes.csv","graph_edges.csv","gat_embeddings.csv","temporal_persistence.csv",
            "monthly_uncertainty.csv","task_sensitivity.csv","deployment_models.json")},
        "phase2": {name:file_hash(PHASE2/name) for name in ("model_config.json","static_comparison.csv",
                   "dynamic_comparison.csv","convergence.csv","exact_benchmarks.csv")},
        "phase2_config": file_hash(Path(__file__).with_name("phase2_config.json")),
    }


def _normalize(v):
    return v/max(float(v.max(initial=0)),1e-9)


def _fleet(study, count, endurance, rng, variant):
    coordinates=study.water.coords
    result=[]
    for k,(lat,lon) in enumerate(ANCHORS[:count]):
        target = np.array([lon,lat])+rng.uniform(-.65,.65,2) if variant else (lon,lat)
        start = int(np.argmin(np.square(coordinates-target).sum(axis=1)))
        speed=float([13.,14.,12.,15.,13.][k]+rng.uniform(-1,1))
        result.append(Vessel(f"Vessel {k+1}",start,start,speed,float(endurance*rng.uniform(.93,1.07))))
    return tuple(result)


def scenario(study, month, category, variant=0, *, size=None, augmentation=True):
    split = next(name for name,months in SPLITS.items() if month in months)
    target,count,endurance=CATEGORIES[category]
    target=size or target
    rng=np.random.default_rng(90210+1009*month+31*variant+sum(map(ord,category)))
    fleet=_fleet(study,count,endurance*(.87 if variant%3==1 else 1.07 if variant%3==2 else 1.),rng,variant)
    noise=float([.7,1.,1.6][variant%3]) if augmentation else 1.
    missing=float([0.,.10,.22][variant%3]) if augmentation else 0.
    hard=bool(variant%3==2)
    priority_deadline=float([14.,18.,12.][variant%3])
    base=study.problem(month,fleet,hard_deadlines=hard,deadline_hours=priority_deadline,
                       noise_multiplier=noise,missingness=missing,seed=month*8191+variant)
    dist=base.distance
    hours=np.array([(dist[v.start]+dist[:,v.terminal])/v.speed for v in fleet])
    remaining=np.max(np.array([v.endurance for v in fleet])[:,None]-hours,axis=0)
    core={t.node:t for t in base.tasks}
    eligible=np.flatnonzero(remaining>=1.9)
    priority_cut=float(np.clip(np.quantile(base.priority[eligible],.88),.03,.30)) if len(eligible) else .30
    gain_cut=.05
    # Phase 1 sensitivity examined information shortlist settings through 60 and no cap.
    # Ranked center candidates expand that screened set while preserving imported footprints.
    scores=_normalize(base.priority)+_normalize(base.information)
    ranked_p=eligible[np.argsort(-base.priority[eligible],kind="stable")]
    ranked_i=eligible[np.argsort(-base.information[eligible],kind="stable")]
    ranked_c=eligible[np.argsort(-scores[eligible],kind="stable")]
    stock=sorted(set(eligible).intersection(core), key=lambda i: (-scores[i],i))
    shortlist=np.unique(np.r_[ranked_p[:target],ranked_i[:max(60,target)],ranked_c[:target],stock]).astype(int)
    permutation=rng.permutation(shortlist)
    candidate_order=list(dict.fromkeys([*stock[:max(2,target//3)],
                                      *ranked_p[:max(2,target//5)],*ranked_i[:max(2,target//4)],
                                      *permutation,*eligible]))
    tasks=[]
    for node in candidate_order:
        node=int(node)
        if len(tasks)==target:
            break
        imported=core.get(node)
        high=bool(base.priority[node]>=priority_cut or imported and imported.high)
        category_name=("mixed" if high and base.information[node]>=gain_cut else "priority" if high else "information")
        service=float(np.round(rng.uniform(1.1,2.6)*[1.,1.16,.88][variant%3],3))
        deadline=priority_deadline+float(rng.uniform(-2,2)) if high else 168.
        reachable=any(
            hours[k,node]+service <= v.endurance and
            (not hard or dist[v.start,node]/v.speed<=deadline)
            for k,v in enumerate(fleet)
        )
        if not reachable:
            continue
        footprint=imported.cells if imported else ()
        # Added footprints use the Phase 1 spherical radius, independent of travel routing.
        if imported is None:
            delta=np.deg2rad(study.water.coords-study.water.coords[node])
            phi=np.deg2rad(study.water.coords[:,1])
            x=np.sin(delta[:,1]/2)**2+np.cos(phi)*np.cos(phi[node])*np.sin(delta[:,0]/2)**2
            km=2*6371.0088*np.arcsin(np.sqrt(np.clip(x,0,1)))
            footprint=tuple(np.flatnonzero(km<=75.+1e-9).tolist())
        tasks.append(Task(imported.name if imported else f"{month:02d}-candidate-{study.water.nodes.iloc[node].cell_id}",
                          node,footprint,service,deadline,high,category_name))
    case={"benchmark":f"m{month:02d}-{category}-{variant}", "month":month,"category":category,
          "split":split,"variant":variant,"target":target,"noise":noise,"missingness":missing,
          "hard":hard,"fleet":[asdict(v) for v in fleet],"tasks":[asdict(t) for t in tasks]}
    return case


def build_problem(case, study=None):
    study=study or load_study()
    fleet=tuple(Vessel(**v) for v in case["fleet"])
    base=study.problem(case["month"],fleet,hard_deadlines=case["hard"],
                       noise_multiplier=case["noise"],missingness=case["missingness"],
                       seed=case["month"]*8191+case["variant"])
    tasks=tuple(Task(**{**t,"cells":tuple(t["cells"])}) for t in case["tasks"])
    return replace(base,tasks=tasks,reference=None)


def describe(case, problem):
    ref=problem.reference
    search=Search(problem,"fixed_dual",capture=False)
    options=[problem.feasible_moves(v,v.start,0.,problem.available)[0] for v in problem.vessels]
    reach=set(int(i) for q in options for i in q)
    p,i=problem.marginal(~problem.initial_covered,np.arange(len(problem.tasks)))
    correlation=float(np.corrcoef(p,i)[0,1]) if len(p)>1 and p.std()>1e-12 and i.std()>1e-12 else None
    overlap=sum(len(t.cells) for t in problem.tasks)
    connected=sum(len(q)*(len(q)-1) for q in options)
    backlog=0.
    pairs=0
    for k,v in enumerate(problem.vessels):
        service=problem.service[options[k]]
        arrivals=problem.distance[v.start,problem.nodes[options[k]]]/v.speed
        backlog+=sum(arrivals+service)
        pairs+=int(np.count_nonzero(search.arc_mask[np.ix_(options[k],options[k])]))
    return {**{key:case[key] for key in ("benchmark","month","category","split","variant","target","noise","missingness","hard")},
            "tasks":len(problem.tasks),"reachable":len(reach),"vessels":len(problem.vessels),
            "arcs":int(search.arc_mask.sum()),"density":float(search.arc_mask.mean()),
            "overlap":1-float(problem.eligible.sum())/max(1,overlap),"conflict": None if correlation is None else 1-correlation,
            "priority_information_correlation":correlation,
            "endurance":sum(v.endurance for v in problem.vessels),
            "resource_tightness":backlog/max(1,sum(v.endurance for v in problem.vessels)),
            "deadline_tightness":float(np.median(problem.deadline[problem.high]/ref.lateness_hours)) if problem.high.any() else None,
            "pair_transition_fraction":pairs/max(1,connected),
            "reachable_assignment_options":sum(len(q) for q in options),
            "priority_reference":ref.priority,"information_reference":ref.information}


def freeze(out, profile, study=None):
    study=study or load_study()
    path=out/"manifests"/"benchmarks.json"
    hashes=source_hashes(study.directory)
    if path.exists():
        previous=json.loads(path.read_text(encoding="utf-8"))
        if previous["sources"]!=hashes:
            raise ValueError("The frozen benchmark inputs have changed; use a new output version.")
        return previous
    cases=[]
    categories=("small",) if profile=="smoke" else tuple(CATEGORIES)
    for split,months in SPLITS.items():
        for month in months:
            for j,category in enumerate(categories):
                if split=="training" and category=="stress":
                    continue
                if profile=="smoke" and month not in {2,3,9,11}:
                    continue
                variants=(0,1) if split=="training" and profile!="smoke" else (j%3,)
                cases.extend(scenario(study,month,category,v) for v in variants)
    result={"profile":profile,"sources":hashes,"cases":cases,"splits":SPLITS,
            "weights":asdict(Weights()),"protocol_seed":90210}
    safe_json(path,result)
    return result


def load_benchmark(name, root, study=None):
    path=Path(root)/"manifests/benchmarks.json"
    manifest=json.loads(path.read_text(encoding="utf-8"))
    case=next((c for c in manifest["cases"] if c["benchmark"]==name),None)
    if case is None:
        raise ValueError(f"Unknown benchmark {name}")
    return build_problem(case,study)

