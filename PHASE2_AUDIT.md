# Phase 2 audit

The completed Phase 1 research profile provides 505 aligned marine nodes, 306 tasks over February–December, physical footprint rows, cell-month SPI and predictive information, causal embeddings, and checkpoint manifests. Its reported reconstruction and observation-reveal results are retained. Phase 2 reads the derived tables and does not need to rerun source preprocessing. The raw source tree is currently one folder above the workspace. The original validation tests can read it through an explicit data-root setting.

| Existing component | Phase 2 implementation |
| --- | --- |
| `maritime_surveillance/routing.py` | The legacy solver uses straight-line distance budgets, fixed depot coordinates, task sums, and distance-only 2-opt. The research solver shares a marine-graph problem, full fleet evaluator and route validator across all algorithms. |
| `maritime_surveillance/ppo.py` | The former adapter applied a bounded random perturbation. The Phase 2 module uses a Gymnasium environment and Stable-Baselines3 actor-critic PPO. |
| `run_experiment.py` and prior CSVs | Preserve the historical entry point. Add a dedicated reproducible Phase 2 runner and versioned artifacts. |
| Task and cell exports | Use `inside_footprint` for overlapping coverage, `representative_cell_id` for location and cell-level SPI and Gaussian priors for rewards. The static `reward_eligible` owner is not a routing constraint. |
| Phase 1 spatial graph | Filter segments against Natural Earth land geometry and compute water-graph shortest paths. Retain the graph's simulation scope and check both travel and service endurance. |
| APB-ACO reference | Adapt the published priority-boost, high-priority prefix with nearby candidates, adaptive evaporation and native fitness selection to optional fleet service and shared feasible arcs. The Western Pacific mandatory-tour setup and post-hoc communication repairs differ from this problem. [Hu et al.](https://www.mdpi.com/2077-1312/14/10/878) |

Implementation proceeds from the shared mathematical model and a HiGHS exact oracle to the static comparisons, dual pheromones, PPO and closed-loop simulation. Phase 1 preserves the original raw-data findings and checkpoints. Phase 2 checkpoints, scenarios, figure data and route assignments go under `outputs/phase2/v1/`.

Simulated depots are marine grid centers. Vessel capabilities, deadlines, service footprints, observation noise and mission shocks are configurable research assumptions. GAT features come from exported causal monthly embeddings. PPO fits on February–August, checks September–October, and evaluates on November–December. January has no Phase 1 model prior or task candidates.

