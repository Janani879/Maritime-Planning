# Final project execution report

## Resumed work and delivered implementation

The workspace already contained the finished Phase 1 and Phase 2 products, Phase 3 benchmark and search modules, nine complete policy fits, and a completed Phase 3 smoke evaluation. The folder had no Git metadata, so the audit used the actual source tree, manifests, per-case artifacts and original source hashes. The resumed run loaded all nine policies and preserved the earlier research profiles.

Phase 3 produced the shared feasible ACO and exact evaluation suite, independent overlapping-footprint trail credit, matched baselines, a replayable dynamic simulator, supplementary source and sensitivity runs, an offline React/TypeScript dashboard with a typed FastAPI backend, and a manuscript collection. Mathematical details, algorithm operations and proven constraints are documented separately. [Audit](PHASE3_AUDIT.md) · [Final methodology](FINAL_METHODOLOGY.md) · [Pseudocode](ALGORITHMS.md)

## What ran

| Completed workload | Count |
| --- | ---: |
| Frozen scenarios across all splits | 58 |
| Held-out benchmarks | 8 |
| Static evaluations | 1,704 |
| Principal seeds per benchmark | 20 |
| Diagnostic and stress seeds per benchmark | 3 |
| Exact benchmark instances / certified instances | 5 / 4 |
| Component ablations | 360 |
| Resource and uncertainty sensitivity evaluations | 216 |
| Pareto and epsilon-constraint cases | 21 |
| Dynamic missions | 153 |
| Supplementary source, ACO, urgency, task, weight and robustness evaluations | 372 |
| Policies / independent training seeds / training transitions | 9 / 3 / 18,432 |
| Reported route or mission constraint violations | 0 |

The supplementary total contains 30 source, 108 ACO hyperparameter, 30 priority-ratio, 108 task-generation, 60 weight and 36 additional robustness evaluations. Source evaluations each score a fixed landscape and a regenerated landscape. The exact benchmark and paired comparison CSVs retain individual results. [Run summary](outputs/phase3/v1/research/run_summary.json) · [Supplementary totals](outputs/phase3/v1/research/supplement_summary.json)

## Findings and answers

1. **Traditional ACO and adapted APB.** GAT–PPO averaged 0.32792 versus 0.25475 and 0.32094, respectively. Its average was only 0.00122 above the objective-aligned APB control. Routes were longer on average than both native baselines on these benchmarks. The static month-block tests did not establish statistical superiority.
2. **Dual versus single memory.** Tuned dual averaged 0.32770 and matched single 0.32798. PPO dual changed time-dependent search parameters and recorded distinct trail patterns, with no reliable independent final-score gain.
3. **Learned control and GAT.** PPO–GAT differed from tuned fixed by +0.00022 and rules by +0.00002. Random control averaged 0.32835, PPO without GAT 0.32817, and neighborhood PPO 0.32850. These small differences, together with the earlier reconstruction evidence, support treating GAT and PPO as evaluated options.
4. **Dynamic replanning.** Adaptive, periodic and static averaged 0.02822, 0.02126 and 0.01192 over twelve shared simulated event groups. Adaptive improved on static by 0.01630 (Holm p=.00781) and on periodic by 0.00696 (p=.00293) in that cohort. Adaptive used fewer replans than periodic and had lower mean deadline compliance. Stable and delayed-vessel cases tied static, periodic led for sequential changes, and static was marginally ahead following vessel withdrawal.
5. **Exact validation.** HiGHS certified both 8- and both 22-task cases. PPO–GAT matched the two small optima and was 2.63% and 3.15% below the two certified medium optima on average. In the 42-task time-limited case the incumbent was 0.24140 and the bound 0.30983. The full optimum there remains unresolved.
6. **Statistical scope.** The static family has two parent historical months. All primary static objective differences had Holm-adjusted p=1.00. The dynamic p-values are conditional on the simulated event library. The strongest supported contributions are the independent-of-order union-credit design, comparable exact and heuristic validation, traceable observation feedback, and demonstrated simulation rather than field superiority.

[Full findings and effect sizes](FINAL_EXPERIMENTAL_RESULTS.md) · [Paper draft](PAPER_DRAFT.md) · [Supported contributions](RESEARCH_CONTRIBUTIONS.md)

## Figures, tables and prototype

The publication pack contains 18 main and four supplementary groups at 300 DPI, PDF exports, two SVG diagrams, 15 numbered tables in Markdown/CSV/LaTeX, source-linked figure manifests and four formal algorithms. Actual route map, dynamic paths and empirical diagnostic evidence were regenerated from saved data.

MARIS includes mission overview, maritime layers, fleet planning, algorithm comparison, pheromone inspection, controller diagnostics, dynamic simulation, research analytics, and methodology. Optimization uses the server-side evaluator. Search and simulation use pollable jobs. The offline map uses real marine cells, coastline geometry and graph paths.

[Figure inventory](FIGURE_MANIFEST.csv) · [Captions](FINAL_FIGURE_CAPTIONS.md) · [Publication tables](FINAL_TABLES.md)

## Runtime, verification and reproducibility

The resumed research run took **327.9 seconds**, including all core static, exact, secondary, dynamic and first-pass figure stages. Previously completed policy fits account for **216.0 seconds** in recorded per-policy training and validation times and were loaded during the resumed run. The completed smoke evaluation reported **48.5 seconds** and supplementary evaluations took **56.4 seconds**. These measurements cover different execution segments. Work overlapped during development.

The full Python suite passed **62 tests**. Four frontend unit tests passed and the production TypeScript/Vite build completed. API tests exercised actual dual-pheromone and exact requests, replay, event and replan continuity, invalid input, cancellation and artifact download. The production app returned HTTP 200. A local Edge run checked all navigation modules and exercised actual optimization, event branching, replanning, playback and PDF download. Interactive server state is local to the running process. [Overview](outputs/phase3/v1/research/reports/maris_overview.png) · [Mission planning](outputs/phase3/v1/research/reports/maris_planner.png) · [Dynamic replanning](outputs/phase3/v1/research/reports/maris_simulation.png)

The project is ready for manuscript preparation as a controlled single-region case study. The recommended title is **Coverage-Aware Fleet Patrol Optimization with Uncertainty and Dynamic Replanning: An Arabian Sea Study**. Broader conclusions need independent regions or years, real patrol outcomes, calibrated sensor footprints and navigational constraints. [Data limitations](DATA_LIMITATIONS.md)

~~~powershell
python -m pip install -r requirements.txt
python -m maritime_surveillance.phase3 all --profile smoke
python -m maritime_surveillance.phase3 all --profile research
python -m maritime_surveillance.phase3_supplement --profile research
python -m maritime_surveillance.phase3_figures --output outputs/phase3/v1/research --write-captions
python -m maritime_surveillance.phase3_tables --profile research
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
python -m uvicorn maritime_surveillance.phase3_api:app --host 127.0.0.1 --port 8000
~~~

Open http://127.0.0.1:8000. Rerunning the experiment commands reuses the frozen manifests and individual completed records. [Full launch, resume and test commands](REPRODUCIBILITY.md)

