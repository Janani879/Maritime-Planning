# Final figure captions

The final atlas contains 18 main groups and four supplementary groups. PNG files are 300 DPI.
Each group has a PDF, and the architecture diagrams also have SVG files. The figure manifest records
source files, saved configurations and any unavailable panels for the selected execution profile.

## Main manuscript figures

### 1. Causal evidence, fleet optimization and mission feedback

AIS fishing effort, unmatched SAR detections and vessel encounters inform causal monthly spatial intelligence. The optimizer evaluates shared fleet coverage over a water graph. Executed route segments update the simulated observation state and resource budgets before replanning.

**Research questions** RQ1, RQ5. **File** `01_research_architecture`.

### 2. Arabian Sea study extent and maritime observations

The 0.5° grid spans 65–76° E and 8–22° N. The other panels sum 2022 AIS fishing hours, unmatched SAR detections and encounter counts over marine cells. Log-transformed color scales are source-specific and the coastline and study boundary are shown for reference.

**Research questions** RQ1, RQ4. **File** `02_study_area_maritime_data`.

### 3. Retrospective, causal and persistent surveillance priority

Annual retrospective SPI and June and December causal SPI share the 0–1 scale. The lower panels show December persistence and the monthly median and 90th-percentile SPI over marine cells. The band marks the interval between those descriptive quantiles.

**Research questions** RQ1, RQ4. **File** `03_spatiotemporal_priority`.

### 4. Predictive uncertainty and expected information gain

December predictive variance, recorded modality count and Gaussian expected information gain are shown across the marine grid. Scatter points are cells and lines mark the marginal 80th percentiles. Availability tracks the supporting records available to the study, while physical sensor coverage remains unknown.

**Research questions** RQ4, RQ6. **File** `04_uncertainty_information`.

### 5. Held-out spatial models and missingness

Phase 1 pooled reconstruction RMSE compares historical mean, neighborhood mean, IDW, GCN and GATv2. Points and bars represent seeds and their descriptive standard deviation. Curves show contiguous missingness and empirical coverage by uncertainty bin against the nominal 90% interval. Neighborhood averaging yielded the smallest mean held-out RMSE.

**Research questions** RQ4. **File** `05_spatial_model_evaluation`.

### 6. DBSCAN candidates, task locations and service overlap

December candidate cells display DBSCAN task membership and associated reward types. Representative locations and counts of modeled task footprints per marine cell show why selected tasks can overlap. The sensitivity panel summarizes the mean and standard deviation of monthly task counts across DBSCAN radii.

**Research questions** RQ1, RQ6. **File** `06_task_generation`.

### 7. Dual-pheromone ACO transition and reinforcement

Separate priority and information memories feed the feasible transition rule with a coverage-aware heuristic. Fixed, rule-based, or PPO actions control mixing and evaporation. Independent elites reinforce their corresponding memory after feasible solution construction and local search.

**Research questions** RQ2, RQ3. **File** `07_dual_pheromone_mechanism`.

### 8. Comparative patrol routes at matched scenario and seed

Routes use common geography and an underlying causal SPI layer. Color distinguishes vessels, arrows give travel direction, and numeric labels give task visit order. Squares mark starting depots and crosses mark terminals. Where Phase 1 task IDs match, highlighted cells mark served modeled footprints. Distances follow the water graph.

**Research questions** RQ1, RQ2. **File** `08_comparative_patrol_routes`.

### 9. Anytime performance by reachable-task complexity

Best common objectives are plotted on the overlapping recorded evaluation window. Values are held at the last recorded evaluation; seeds are averaged within each instance before resampling instances for descriptive percentile intervals. Categories with one recorded instance have no bootstrap band.

**Research questions** RQ1, RQ2, RQ3. **File** `09_matched_anytime_performance`.

### 10. Static performance and computational cost

Each point is a benchmark mean over its evaluation seeds. Larger markers show the mean over benchmarks, with descriptive 95% instance-bootstrap intervals where multiple benchmarks exist. Coverage and compliance are fractions, while distance and runtime use kilometers and seconds.

**Research questions** RQ1, RQ2, RQ3. **File** `10_static_baseline_performance`.

### 11. HiGHS incumbent, bound and heuristic gap

Incumbents, upper bounds, absolute differences, relative gaps and solver runtime use the saved final benchmark records. Relative certified gaps are plotted with circles and time-limited bound-based gaps with crosses. The solver log identifies the certified status of each instance.

**Research questions** RQ1, RQ6. **File** `11_exact_optimality`.

### 12. Empirical priority, information and distance trade-offs

Saved weighted-sum runs are projected onto paired objective axes and colored by their priority weight share. Outlined points are nondominated among the evaluated routes under all recorded dominance directions. This finite candidate set offers an empirical trade-off comparison.

**Research questions** RQ2, RQ6. **File** `12_empirical_tradeoffs`.

### 13. Independent pheromone memory and deposit behavior

Final priority and information matrices share an intensity scale. The signed difference masks inactive arcs. Diagnostic traces display matrix divergence, distinct-route fraction and reinforcement relative to evaporation. The selected arc has the largest absolute final trail difference in the illustrated archive.

**Research questions** RQ2, RQ3. **File** `13_pheromone_specialization`.

### 14. PPO learning, validation and held-out actions

Training reward uses a 32-transition moving mean across seeds. Validation means and descriptive seed variation assess staged checkpoints. A representative held-out run shows the three action parameters. The final panel compares fixed, rule-based, random and learned controllers where evaluated.

**Research questions** RQ3, RQ4. **File** `14_ppo_learning_adaptation`.

### 15. Paired statistics and controlled component interventions

Paired objective differences retain their recorded effect sizes, multiplicity-adjusted p-values and confidence intervals. Ablation markers summarize case means and descriptive case-bootstrap intervals. The comparisons are conditional on the simulated benchmark library.

**Research questions** RQ2, RQ3, RQ4. **File** `15_statistics_ablation`.

### 16. Reachable-task scalability and sensitivity

Objective and runtime summarize seed averages for each benchmark by the effective reachable-task count. Remaining panels show the saved sensitivity treatments for the fleet and surveillance evidence. The sensitivity records identify scenario settings and unit scales.

**Research questions** RQ6. **File** `16_robustness_scalability`.

### 17. Mission route changes after a scenario event

The sequence presents recorded initial and later plans plus executed route segments. Dashed lines are planned, solid lines are executed and squares show revealed cells in the final panel. The left background is causal SPI, and the middle background is initial modeled information gain. The simulation records specify the event, observation and posterior updates.

**Research questions** RQ5. **File** `17_dynamic_replanning_map`.

### 18. Cumulative surveillance and dynamic strategy outcomes

The trajectory panel shows mean cumulative mission reward and descriptive seed variation for one illustrated event. Endpoint panels compare scenario means and standard deviations for mission reward, information, variance reduction, deadline compliance and replanning latency. Initial optimization time is excluded from replanning latency.

**Research questions** RQ5. **File** `18_dynamic_mission_performance`.

## Supplementary figures

### S01. Effective task counts and benchmark difficulty

The manifest distinguishes total tasks and individually reachable tasks and reports feasible arc counts, priority–information conflict and footprint overlap by complexity class.

**Research questions** RQ6. **File** `S01_benchmark_difficulty`.

### S02. Supplementary PPO losses and action distributions

Saved actor and critic losses, entropy, approximate KL and explained variance show training diagnostics. Held-out mixing distributions summarize observed actions by instance category.

**Research questions** RQ3, RQ4. **File** `S02_ppo_diagnostics`.

### S03. Pheromone bounds and search diagnostics

Recorded lower- and upper-bound trail fractions and optimization diagnostics reveal saturation or stagnation. A panel is unavailable if the execution profile did not save the corresponding series.

**Research questions** RQ2, RQ6. **File** `S03_pheromone_bounds`.

### S04. Source, workload and ant population sensitivity

Source-fusion ablations share a fixed full-source scoring landscape. The priority ratio is the realized integer fraction of tasks. Ant populations are compared at an equal objective-evaluation budget, with standard deviations across the recorded case and seed combinations.

**Research questions** RQ1, RQ6. **File** `S04_source_and_hyperparameter_sensitivity`.
