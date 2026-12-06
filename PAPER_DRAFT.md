# Coverage-Aware Fleet Patrol Optimization with Uncertainty and Dynamic Replanning: An Arabian Sea Study

## Abstract

Maritime patrol planning combines heterogeneous and incomplete observations, spatially overlapping service footprints, and constrained vessel resources. We formulate a multi-vessel orienteering problem that credits each serviced cell once and jointly evaluates surveillance priority, modeled information acquisition, distance and deadline lateness. A water-graph MILP provides certificates for tractable cases, and a coverage-aware ant colony search evaluates independent pheromone memories with fixed, rule-based and learned control. Experiments use 2022 Arabian Sea AIS, SAR and encounter exports, with eight held-out simulated fleet cases containing 8 to 72 reachable tasks. PPO with GAT averaged 0.32792 on six principal cases, versus 0.25475 for traditional ACO and 0.32798 for matched single-pheromone ACO. Four small and medium MILPs were solved to proven optimality. In a twelve-event simulated cohort, adaptive, periodic and static planning averaged 0.02822, 0.02126 and 0.01192. These results support a coverage-aware integrated framework and conditional benefits of replanning. The data provide no reliable independent gain from learned adaptation or GAT conditioning.

## I. Introduction

Patrol crews must allocate a limited observation budget across maritime activity and poorly observed locations. A high priority proxy can guide task selection, while observations of uncertain cells have a distinct value. Coastal routing, vessel endurance, deadlines and overlapping footprints constrain the acquisition of both forms of reward. We test routing methods under common mathematical and computational conditions, and we distinguish diagnostic evidence of algorithmic specialization from improvement in the final objective.

## II. Motivation and related work

Hu et al. developed a Western Pacific surveillance-priority and deadline-aware APB-ACO framework using multisource maritime observations [1]. This work adapts the high-priority prefix strategy and evaporation schedule to optional fleet orienteering in the Arabian Sea and reports native and objective-aligned variants. The two studies use different locations, candidate sets and operational assumptions. GATv2 [2] is used as a contextual spatial representation and PPO [3] is applied to search-parameter control. The baseline suite tests whether either learned component adds value beyond matched simpler alternatives.

## III. Research gap and contributions

The formulated problem values unique footprint coverage, treats modeled information independently of priority, validates route heuristics against a sparse exact formulation, and tests simulated observation feedback over already executed missions. Split edge credit distributes each marginal overlapping-cell reward among the selected covering tasks. This construction preserves total credit and removes the arbitrary vessel-order effect. The evaluation separates a feasible routing and credit mechanism from claims about reinforcement or policy superiority.

## IV. Dataset and geographic domain

The 0.5° Arabian Sea grid covers 8–22° N and 65–76° E and includes 505 marine-center cells out of 616. The 2022 archive has 12 AIS files, 12 SAR workbooks and 292 distinct regional encounters. The raw audit identified 28,167 regional unmatched SAR detections. The causal monthly pipeline builds SPI from normalized apparent effort, smoothed unmatched counts and encounter intensity. Observation availability cannot establish physical coverage. The water graph removes land-intersecting segments using Natural Earth geometry [4]. Synthetic offshore staging, vessel speeds, endurance, service times and deadlines define the optimization instances.

## V. Mathematical formulation

For unique covered cells, normalized priority and information are C_P and C_I. Let C_D denote normalized travel and C_L normalized lateness including missed high-priority tasks. The common objective uses fixed weights J = 0.46 C_P + 0.44 C_I − 0.10 C_D − 0.18 C_L. Binary arc, visit and cell variables enforce continuity, fleet-wide unique task assignment, service timing, terminal reserve and cell coverage. Sequence constraints exclude subtours. A hard mode prohibits arrivals beyond configured deadlines. A soft mode evaluates positive lateness and unserviced urgent tasks in the weighted objective. The exact solver returns a verified incumbent and its bound or certificate.

## VI. Proposed methodology

One feasible ACO candidate is evaluated per counted objective call. It considers prospective marginal reward from as-yet-unobserved cells and reserved travel and service resources. The dual variant combines independent priority and information pheromones at each transition. Reinforcement shares each visited cell's reward among its covering tasks, uses separate elite rankings and scales peak deposits relative to evaporation. The PPO state includes maritime summaries, remaining resources, search state, and one of three spatial representation blocks. Its bounded actions affect mixing and both evaporation rates. Common objective weights remain fixed. The dynamic simulator supports static, periodic and adaptive replanning with deterministic event schedules and synthetic Gaussian observations. Bayesian updates retain executed decisions and consumed endurance.

## VII. Experimental setup

The workflow freezes February–August training, September–October validation and November–December testing. It uses 20 paired optimization seeds on six principal cases and three on targeted diagnostics and stress cases. Nine actor–critic policies were trained across three representations and three seeds. Validation selects checkpoints before final evaluation. Primary comparisons block by parent historical month. Dynamic tests block by the predefined simulated event cohorts. Four exact certificates and a time-limited large problem provide references. Source ablations perturb SPI fusion with fixed information priors, using common and regenerated task landscapes.

## VIII. Results

The mean PPO–GAT objective exceeded traditional ACO by 0.07317 and native adapted APB by 0.00698. Against objective-aligned APB the difference was 0.00122. The matched single trail performed similarly to dual and learned controls, and the GAT controller did not improve on simpler representations. Two 8-task cases were reached optimally and the two certified medium cases gave average PPO–GAT gaps of 2.63% and 3.15%. The 42-task bound remained uncertified.

Adaptive replanning improved the simulated mean over static by 0.01630 and over periodic by 0.00696. It used fewer additional solves than periodic and lower average on-time deadline compliance. Source recombination found lower common routing scores for SAR removal and AIS-only on the shared landscape. Removing other channels did not uniformly reduce the objective. Full numeric tables and uncertainty are in [FINAL_TABLES.md](FINAL_TABLES.md).

## IX. Discussion

The traditional comparison measures the consequence of a different construction and ranking criterion under common external scoring. Its advantage in fewer traveled kilometers coincided with lower priority coverage. Native and objective-aligned APB comparisons separate part of the objective alignment effect. The trail divergences establish distinct learned edge weights but do not demonstrate a reliable final-score gain. The synthetic dynamic findings motivate evaluation of replanning at event boundaries. The advantage depends on the event and on how planning cost, deadlines and information are weighted.

## X. Limitations

Held-out evidence spans two historical months in a single geographic region. Repeated random seeds do not increase the temporal sample size. The objective credits modeled marine footprints with additive information under conditional independence. It excludes operational bathymetry, weather, communication, fuel and repeat sensing. Source training records and simulated patrol observations play different roles. Historical surveillance priority is a proxy and unmatched detections do not prove illegal fishing. The final statistics support conditional conclusions rather than operational detection performance.

## XI. Conclusion and future work

Coverage-aware patrol planning provides an auditable way to compare historically grounded mission scenarios under common exact constraints. The strongest comparative result is conditional improvement from dynamic replanning in the tested event library. A simpler objective-aligned optimizer often matched more complex mechanisms. Subsequent work should evaluate independent years and regions, calibrated acquisition models and feasible vessel operations before drawing broader conclusions.

## XII. Data and code availability

Research fixtures, source hashes, checkpoints, scripts and figure inputs are versioned in the project workspace. Source data use Global Fishing Watch products [5]. Availability and any distribution terms for original inputs are governed by their providers. [Reproduction commands](REPRODUCIBILITY.md)

## References

1. Hu et al., “A Risk-Driven Maritime Patrol Route Optimization Framework for IUU Fishing Surveillance Using Multi-Source AIS and SAR Data Fusion,” *Journal of Marine Science and Engineering*, 14(10), 878, 2026. [Publisher](https://doi.org/10.3390/jmse14100878)
2. S. Brody, U. Alon and E. Yahav, “How Attentive are Graph Attention Networks?” 2021. [Preprint](https://arxiv.org/abs/2105.14491)
3. J. Schulman et al., “Proximal Policy Optimization Algorithms,” 2017. [Preprint](https://arxiv.org/abs/1707.06347)
4. Natural Earth, 1:10m physical vectors. [Dataset](https://www.naturalearthdata.com/downloads/10m-physical-vectors/)
5. Global Fishing Watch, apparent fishing effort and vessel-detection dataset descriptions. [Fishing effort](https://globalfishingwatch.org/dataset-and-code-fishing-activity/) · [Dataset versions](https://api-doc.globalfishingwatch.org/our-apis/documentation/docs/v3/general-api-doc/key-concepts/)

