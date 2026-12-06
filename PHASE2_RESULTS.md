# Phase 2 execution report

Phase 2 consumed the saved Arabian Sea research exports from Phase 1. It produced a shared fleet problem and validator, a HiGHS benchmark, nine static algorithm configurations, genuine PPO policies with and without GAT inputs, and a rolling-horizon Gaussian observation simulator. The route geometry uses 3,732 water-graph arcs. The land intersection check excluded 16 of the 3,748 Phase 1 adjacency arcs. All paths are simulated at 0.5° resolution.

## Common objective and coverage validation

The common objective maximizes normalized priority and information coverage, less normalized distance and high-priority lateness. The fixed weights are 0.46 priority, 0.44 information, 0.10 distance cost and 0.18 lateness. Fleet-wide union coverage credits each eligible cell once. A vessel's feasible plan includes its travel time, service hours and required return leg. The overlap test had a naive sum of 8 priority units and 0.8 nats. The union correctly yielded 6 priority units and 0.6 nats over three cells. See equations 20–32 for the MILP, ACO, PPO and dynamic update formulations. [Methodology](METHODOLOGY.md), [overlap validation](outputs/phase2/v1/research/overlap_validation.json)

## Exact benchmarks

HiGHS proved the optimum on all four December instances. The five-task solution also matched exhaustive enumeration. The experiment retained individually reachable candidates. Eight individually reachable December tasks were available to the first vessel, so the 10- and 12-task benchmarks use both vessels.

| Tasks | Vessels | Optimal objective | Certified bound | Solver gap |
| --- | ---: | ---: | ---: | ---: |
| 5 | 2 | 0.646620 | 0.646620 | 0% |
| 8 | 1 | 0.339604 | 0.339604 | 0% |
| 10 | 2 | 0.341985 | 0.341985 | 0% |
| 12 | 2 | 0.348537 | 0.348537 | 0% |

Fixed dual, rule dual and single-pheromone multi-objective ACO matched all four optima at the reference seed. Both PPO variants matched three and had a 3.12% gap on the 12-task case. Each small instance has its own reward denominator and resource setting. [Exact runs](outputs/phase2/v1/research/exact_benchmarks.csv), [heuristic gaps](outputs/phase2/v1/research/exact_comparison.csv)

## Static comparison and controller ablation

Each row averages both November–December scenarios and three seeds. The eight ACO variants used 15 iterations, six ants and the same local improvement allowance, with a mean 271 evaluated routes per run. Greedy had one construction pass and one improvement allowance. Each algorithm's native ranking and fixed common evaluation are recorded separately.

| Algorithm | Mean common objective | Priority coverage | Information coverage | Distance (km) |
| --- | ---: | ---: | ---: | ---: |
| Greedy priority | 0.05530 | 0.1925 | 0.1300 | 1,395.8 |
| Traditional ACO | 0.01423 | 0.0519 | 0.1105 | 806.3 |
| Priority-boosted ACO | 0.06693 | 0.1920 | 0.1319 | 1,206.4 |
| Adapted APB-ACO | 0.06772 | 0.1906 | 0.1401 | 1,244.4 |
| Single-pheromone multi-objective ACO | 0.07638 | 0.1835 | 0.1129 | 833.4 |
| Fixed dual | 0.07638 | 0.1835 | 0.1129 | 833.4 |
| Rule-based dual | 0.07638 | 0.1835 | 0.1129 | 833.4 |
| PPO dual with GAT | 0.07638 | 0.1835 | 0.1129 | 833.4 |
| PPO dual without GAT | 0.07638 | 0.1835 | 0.1129 | 833.4 |

The common-objective methods tied in every held-out case. An additional API check certified both full instances at the tied values of 0.05908 in November and 0.09369 in December. Although the full instances have 30 and 28 tasks respectively, only 12 are individually reachable in each month with the declared fleet. The experiment provides no evidence of an incremental objective benefit from dual memory, PPO control, or GAT conditioning on this fleet configuration. Both PPO variants also tied fixed and rule-based dual in the September–October validation scenarios. The trade-off sweep varies declared weights and reports the plans found under a finite search budget. It provides no Pareto-optimality certificate. [Static comparison](outputs/phase2/v1/research/static_comparison.csv), [validation](outputs/phase2/v1/research/ppo_validation.csv), [weight sweep](outputs/phase2/v1/research/tradeoff.csv)

## Genuine policy training

The research profile trained an actor–critic PPO policy for each combination of seeds 42, 133 and 251 with GAT and without GAT. Each used 256 environment transitions and the same training augmentation protocol. The total was **1,536 policy transitions**, taking 12.55 seconds in the six learning calls. Actor and critic parameters changed in every run. The controller set mixing and independent evaporation over sequential ACO blocks. The checkpoint manifest links the six policies, scenario manifests and training histories. [PPO metadata](outputs/phase2/v1/research/ppo_training.json), [training traces](outputs/phase2/v1/research/ppo_history.csv)

## Dynamic replanning

All three strategies used the same trained-controller optimizer, event seed, initial objective and scenario realization. The table reports mean final simulated mission reward across three seeds for each December condition, inclusive of the reoptimization charge.

| Condition | Static | Periodic | Adaptive |
| --- | ---: | ---: | ---: |
| Stable | 0.06410 | 0.06010 | 0.06410 |
| Emerging priority | 0.05767 | 0.14534 | 0.14702 |
| Information deficit | 0.08386 | 0.09815 | 0.09577 |
| Vessel unavailable | 0.04078 | 0.03811 | 0.03678 |
| Reduced endurance | −0.00587 | −0.00587 | −0.00987 |
| Overall mean | 0.04811 | 0.06717 | 0.06676 |

Periodic and adaptive planning improved outcomes in the priority and information shocks. The relative ranking varied by condition. Adaptive planning acquired 0.9244 modeled nats per mission on average, periodic 0.8145, and static 0.5807. Average simulated posterior variance reductions were 0.01408, 0.01018 and 0.00565, respectively. Adaptive made 15 replans at a mean 50.8 ms per replan. Periodic made 13 at a mean 39.1 ms. These timings exclude initial planning. Route-change counts describe changes to the active suffix from optimization or safety truncation. Withdrawal legs and the associated cancellations are recorded separately in the executed route and scenario traces. These outcomes use synthetic Gaussian observations on the surveillance activity proxy. Held-out Phase 1 source values do not identify the dynamic latent state. [Dynamic metrics](outputs/phase2/v1/research/dynamic_comparison.csv), [mission trajectories](outputs/phase2/v1/research/mission_trajectories.csv), [posterior updates](outputs/phase2/v1/research/observation_updates.csv)

## Outputs, tests and reproduction

The main implementation is in `maritime_surveillance/phase2*.py`, `phase2_config.json` and the revised `maritime_surveillance/ppo.py`. New tests are in `tests/test_phase2.py`. Phase 1's configuration accepts an explicit raw data path for its original data tests. The original route runner and Phase 1 results remain available.

Outputs are versioned in `outputs/phase2/v1/` with separate smoke and research profiles. Research includes exact certificates, 54 held-out static evaluations, 24 validation cases, 36 heuristic comparisons against the exact benchmarks, five weight-sweep points and 45 dynamic missions. There were zero constraint violations in the completed plans and missions. Figures are saved as ten 300 DPI PNG and vector PDF pairs. [Research figure captions](FIGURE_CAPTIONS.md), [run summary](outputs/phase2/v1/research/run_summary.json), [route geometry](outputs/phase2/v1/research/routes.json), [task assignments](outputs/phase2/v1/research/task_assignments.csv), [dynamic plans](outputs/phase2/v1/research/dynamic_plans.json)

Smoke completed in **18.9 seconds** and research in **49.6 seconds**, for 68.5 seconds of measured profile runtime. Research spent 17.5 seconds preparing scenarios, fitting and saving PPO policies, 3.3 seconds on exact benchmarks and comparisons, 9.5 seconds on static and trade-off experiments, 4.4 seconds on dynamic simulation and 10.9 seconds on figures. The CPU run used Python 3.14.4, SciPy 1.17.1, Gymnasium 1.2.3 and Stable-Baselines3 2.7.0.

All **43 tests passed**, including the 20 existing tests. The suite reported two upstream PyTorch JIT deprecation warnings. The artifact check validated finite water-graph legs, preserved executed-route continuity, distinct credit, Gaussian variance reductions, 48 pheromone archives, six learned checkpoints and ten figure pairs. Both dashboard-facing Python interfaces were exercised with a saved PPO policy.

~~~powershell
python -m pip install -r requirements.txt
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m maritime_surveillance.phase2 all --profile smoke
python -m maritime_surveillance.phase2 all --profile research
python -m maritime_surveillance.phase2 figures --profile research
$env:MARITIME_RAW_ROOT = (Resolve-Path '../maritime project/Arabian_Sea_SPI').Path
$phase2TestDir = Join-Path (Resolve-Path outputs).Path ('pytest-phase2-' + [guid]::NewGuid().ToString('N'))
python -m pytest -q --basetemp $phase2TestDir
~~~

## Phase 3 readiness

The CLI and Python planning and simulation interfaces are ready for the integrated dashboard and expanded experiments. A convincing controller comparison needs harder, independently varied instances, including alternate vessel availability and broader fleet reach. Expanded statistical validation, operational nautical data, and calibrated observations are still required before drawing field conclusions. The benchmark and static and dynamic tables can be reused directly for the next phase.

