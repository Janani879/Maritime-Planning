# Phase 1 figure captions

Figures are generated from each profile's saved tables. Each figure has a 300 DPI PNG and a vector PDF under `spatial_intelligence/outputs/phase1/<profile>/figures/`. Research figures use three seeds for the comparative and simulation panels where applicable. Smoke figures show one seed.

1. **Study region and grid** (`01_study_region`). The 0.5° Arabian Sea lattice and Natural Earth 1:10m coastline show the marine-center and land-center cells in the 8–22°N, 65–76°E study region.
2. **Multi-source activity** (`02_source_activity`). Corrected marine-cell annual AIS apparent fishing hours, raw unmatched SAR detection counts and deduplicated encounter counts. Each panel uses source-specific units and scales.
3. **Surveillance priority** (`03_surveillance_priority`). The preserved annual SPI and the June and December past-scaled scores share a dimensionless \([0,1]\) scale. Annual and monthly computations use different normalization windows.
4. **Observational uncertainty** (`04_observational_uncertainty`). The December map displays the composite uncertainty. Monthly component means use only cells for which that component is supported.
5. **Hotspot evolution** (`05_hotspot_evolution`). June and December past-only persistence and fixed-threshold classifications distinguish persistent, emerging, declining, intermittent, inactive and insufficient-evidence cells.
6. **Priority and uncertainty** (`06_priority_uncertainty`). December marine cells are positioned by causal priority and observational uncertainty. Guides show SPI 0.30 and that month's uncertainty median.
7. **Spatial graph and attention** (`07_graph_attention`). The eight-neighbor spatial graph and a subset of the strongest incoming non-self attention edges in December. The subset shows up to 42 distinct receiving nodes, based on the mean across heads. Gray spatial links indicate statistical adjacency.
8. **GATv2 reconstruction** (`08_gat_reconstruction`). Training and validation masked MSE, held-out observed versus reconstructed source values, and spatial mean absolute reconstruction error on tested cells for the reference seed. Source activity uses frozen training scales.
9. **Spatial reconstruction comparison** (`09_model_comparison`). Test MAE and RMSE under common masks. Dots show individual seeds and error bars show sample standard deviations.
10. **Missing-observation robustness** (`10_missingness_robustness`). Test RMSE as the fraction of masked valid observations increases, split by random, contiguous and source-specific patterns. Bands show one standard deviation across seeds.
11. **Retrained model ablations** (`11_ablation_analysis`). GATv2 feature variants and the node-wise encoder are trained independently and evaluated on the same held-out targets.
12. **Expected information gain** (`12_expected_information`). December gain in nats under the assumed Gaussian patrol model, shown geographically and alongside observational uncertainty and SPI.
13. **Observation acquisition** (`13_observation_reveal`). Equal-budget simulations compare realized proxy reconstruction improvement and analytical variance reduction. Bands combine the November and December simulations across seeds.
14. **Surveillance tasks** (`14_surveillance_tasks`). December candidate cells and marine task representatives use colors for merged task categories. Representative markers may serve a smaller footprint than their cluster.
15. **Sensitivity and reliability** (`15_sensitivity_reliability`). Task count by physical DBSCAN epsilon, source-specific test error across uncertainty bins, and model-based gain over assumed patrol noise.

## Phase 2 preliminary figures

Each group has a 300 DPI PNG and vector PDF under `outputs/phase2/v1/<profile>/figures/`. Figures read recorded output and may be regenerated without rerunning any optimizer.

1. **Algorithm architecture** (`01_algorithm_architecture`). Evidence, fleet constraints, PPO search control, independent dual pheromones, shared evaluation and Gaussian feedback in the implemented pipeline.
2. **Comparative patrol routes** (`02_patrol_routes`). Water-graph paths for the greedy, fixed-dual and GAT-conditioned PPO plans in the last test month and reference seed. Squares mark starts, crosses mark designated terminals and small points show serviced tasks.
3. **ACO convergence** (`03_aco_convergence`). Mean incumbent common objective across held-out scenarios and seeds. Shading for the fixed and PPO dual methods shows one descriptive sample standard deviation.
4. **Multi-objective comparison** (`04_multiobjective_comparison`). Mean priority coverage, information coverage and distance by algorithm. Error bars show held-out scenario and seed variability.
5. **Exact benchmarks** (`05_exact_benchmarks`). HiGHS incumbent and best bound for small instances, alongside heuristic gaps where the solver established optimality and the optimal objective was nonzero.
6. **Priority–information trade-off** (`06_priority_information_tradeoff`). Coverage under a fixed-dual alternative-weight sweep with a fixed distance and lateness penalty. Points show the plans found under the search budget.
7. **Independent pheromones** (`07_independent_pheromones`). Priority and information trail snapshots at the initial, middle and final available iterations. Masked entries are outside the feasible arc set.
8. **PPO training and actions** (`08_ppo_training_actions`). Running mean of episodic training rewards across seeds and held-out mixing and separate evaporation trajectories at the reference seed.
9. **Dynamic replanning** (`09_dynamic_replanning`). The initial plan and the actual remaining plan after the first recorded adaptive replan in the selected emerging-priority scenario. The second map starts at the simulated current vessel positions.
10. **Dynamic mission performance** (`10_dynamic_mission_performance`). Cumulative realized objective by decision epoch and replanning strategy in each scenario. Finished missions retain their terminal value for the remaining plotted epochs.

