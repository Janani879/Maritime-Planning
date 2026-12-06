# Uncertainty-Aware Maritime Surveillance via Coverage-Aware Fleet Optimization and Adaptive Dynamic Replanning

[AUTHOR INPUT REQUIRED — author names and order]

[AUTHOR INPUT REQUIRED — numbered affiliations and locations]

Corresponding author: [AUTHOR INPUT REQUIRED — name and email]

Funding: [AUTHOR INPUT REQUIRED — funder and grant numbers, or confirmation of no funding]

**Abstract—**Maritime patrols must allocate scarce vessel hours across spatially heterogeneous activity, incomplete observations, and changing mission conditions. Static risk-oriented routing leaves the value of resolving uncertainty implicit and can retain plans after their operational assumptions change. This paper presents a framework that integrates 2022 automatic identification system fishing effort, unmatched Sentinel-1 radar detections, and vessel encounters in the Arabian Sea. It constructs causal monthly priorities and Gaussian information rewards, allocates patrols through coverage-aware fleet orienteering with overlapping service footprints, and updates plans as simulated observations and operational changes arrive. We evaluated 1,704 static searches and 153 simulated missions, with zero recorded violations of implemented route constraints. HiGHS certified four of five benchmarks. The proximal-policy-optimization controller using graph attention averaged 0.32792 on the common static objective, compared with 0.25475 for traditional ant colony optimization, 0.32094 for adapted priority-boosted ant colony optimization, and 0.32798 for a matched single-pheromone control. The static differences among matched controls were small and inconclusive. Within the simulated event library, static, periodic, and event-triggered planning averaged 0.01192, 0.02126, and 0.02822, respectively. Both adaptive contrasts remained significant after multiplicity adjustment, although adaptive planning met fewer priority deadlines. The Maritime Adaptive Reconnaissance and Intelligence System (MARIS) integrates evidence inspection, fleet planning, and mission replay to support review of these trade-offs.

**Index Terms—**Adaptive replanning, ant colony optimization, information gain, maritime surveillance, multi-objective optimization, reinforcement learning, uncertainty quantification, vehicle routing.

## I. Introduction

Illegal, unreported and unregulated (IUU) fishing includes activity that contravenes applicable measures, omits or misstates required reporting, or takes place outside applicable management arrangements in a manner inconsistent with conservation responsibilities. These practices undermine stock management and can erode the revenue and livelihoods of lawful fishing operators [1]. A surveillance team normally encounters an evidence problem before it encounters an enforcement problem. A conspicuous concentration of fishing effort may warrant attention because activity creates inspection demand, while a sparsely observed area can warrant attention because its apparent inactivity is poorly supported. Both situations compete for the same vessel hours.

Automatic identification system (AIS) messages provide a wide-area record of transmitting vessels. Inferred fishing effort estimates activity from those tracks while legality requires separate evidence [2]. Synthetic aperture radar (SAR) detects some vessels independently of transmissions and extends visibility into parts of the fleet absent from AIS records [3]. A radar return may be unmatched because of missing or delayed position messages, matching ambiguity, coverage and detection conditions, or a vessel that does not transmit. An encounter describes observed proximity according to provider rules and can have routine operational explanations. The three channels therefore contribute distinct evidence. An inspection target can be supported by concurrence among them, by high activity in one channel, or by uncertainty requiring investigation.

An integrated patrol plan must translate these signals into feasible services over water. Candidate locations can overlap spatially and their rewards can double-count the same cells. Travel, service time, terminal return, and deadlines restrict how much of the apparent opportunity can be reached. A risk-driven route can also remain feasible while its relevance deteriorates after an information deficit, a changed deadline, or reduced vessel availability. The risk-driven AIS–SAR approach of Hu et al. [4] establishes a relevant task-to-route design and brings adaptive search parameters into patrol planning. This work extends the planning question to cell-level unique information rewards and policy comparisons during simulated mission execution.

The study asks six questions. RQ1 concerns whether multi-source evidence and explicit footprint unions support feasible fleet plans. RQ2 asks what independent trail memories change under matched evaluation budgets. RQ3 asks whether learned parameter control improves search over fixed, rule-based, and random control. RQ4 examines spatial reconstruction and whether its representations help downstream routing. RQ5 compares replanning policies after simulated changes. RQ6 asks how exact certificates, source perturbations and sensitivity studies delimit the observed effects. The main contributions are a causal evidence-to-task pipeline with separate priority and information rewards, an independently checkable footprint-union fleet formulation, controlled static search comparisons, a closed-loop mission evaluation, and an interface for inspecting evidence, plans and executed prefixes. Demonstrated improvements are stated at the level of the relevant experimental comparison.

Section II positions the work. Sections III and IV present the data and spatial methodology. Sections V and VI develop the optimization and control models. Sections VII and VIII describe the experimental design and results. Sections IX–XI present MARIS, limitations, and conclusions.

## II. Literature Survey

### A. Maritime surveillance and IUU fishing monitoring

The FAO framework [1] treats IUU fishing through monitoring, control, surveillance and broader governance. Surveillance prioritization addresses the allocation of finite attention within that system. Compliance judgments also require legal context and corroboration. Global AIS analyses such as Kroodsma et al. [2] establish the value of estimating industrial fishing effort from tracking, with spatial inference limited by vessel carriage, transmission and reception. The present study uses effort as a planning signal and separates it from any enforcement label.

### B. AIS and SAR data fusion

Paolo et al. [3] used satellite imagery and tracking to characterize maritime activity outside tracking coverage. Hu et al. [4] linked heterogeneous signals to risk-driven maritime tasks. These studies motivate complementary use of detected activity and tracking. The observation process matters locally because a cell with no record can represent either low activity or missing coverage. We preserve record-support flags and summarize detection confidence only where the source carries it. Estimating local detection rates would require exposure denominators unavailable in the supplied exports.

### C. Risk-based maritime patrol optimization

Hu et al. [4] connect AIS–SAR evidence, risk-based tasks, an adaptive priority-boosted ant search, and deep Q-network control. Their treatment of task construction and search motivates the native and objective-aligned APB comparisons in the present study. We adapt the baseline under our geometry, budgets and objective and report its native and aligned scoring separately. Our question is whether the value of previously unobserved cells and congestion among overlapping modeled service opportunities alter the fleet plan.

### D. Vehicle routing, orienteering, and prize-collecting optimization

The orienteering literature summarized by Vansteenwegen et al. [5] formalizes selecting rewarded visits under resource constraints. Multiple routes and deadlines extend this trade-off across vehicles and time. Here the prize belongs to spatial cells and a task activates a footprint. The objective is therefore generally non-additive over visited tasks and additive over the union of newly covered cells. The mixed-integer model makes this distinction explicit and allows a direct comparison with the feasible heuristic outputs.

### E. Ant colony optimization and adaptive pheromone strategies

Ant System and Ant Colony System [6], [7] formalize stochastic construction guided by trail memory and local desirability. They motivate a useful distinction between the information used to construct an ant’s solution, the score used to retain an incumbent, and the signal used for reinforcement. Independent trails let priority and information maintain different edge memories. Matched single and dual variants are needed because a native-objective baseline also differs in what it rewards during search.

### F. Reinforcement-learning-assisted metaheuristics

Learned attention can construct tours in routing settings [8]. PPO limits updates to the policy ratio used in its surrogate objective [9]. Hu et al. [4] use learned control in a maritime search setting. In the present study, PPO is a parameter controller, while feasible routing and candidate evaluation remain the responsibility of ACO. Downstream comparisons with fixed, randomized and rule-based controls determine whether the learned policy adds value given the same underlying search.

### G. Graph-based spatial intelligence

Graph convolution [10] aggregates normalized neighborhood signals and GATv2 [11] learns a receiving-node-dependent weighting of neighbor messages. A maritime grid provides a clear spatial adjacency, but the useful degree of model complexity depends on observations, masking, temporal transfer and local dependence. Including direct neighborhood and distance-weighted averages distinguishes a benefit of graph locality from a benefit of supervised attention. Association on the spatial graph is also distinct from a passable water link.

### H. Uncertainty quantification and information-driven planning

Monte Carlo dropout supplies stochastic predictive draws [12]. Information-based sensor placement formalizes the value of reducing uncertainty about a spatial process [13]. Our approximate Gaussian prior uses validation residuals as well as dropout dispersion, and our cellwise reward follows the entropy reduction under a stated observation noise. Spatial correlation of posterior information is omitted by the diagonal model. A controlled hide-and-reveal analysis compares modeled variance reduction and observed-proxy reconstruction error as distinct endpoints.

### I. Dynamic vehicle routing and rolling-horizon optimization

Dynamic routing distinguishes information arrival from the commitment to service already underway [14]. A rolling horizon permits the unexecuted suffix to change while the executed route remains fixed. In surveillance an observation can simultaneously decrease local uncertainty and change the marginal value of nearby future services under the reward model. Comparing periodic and event-triggered policies under the same event library and optimizer isolates the timing rule within the simulator.

### J. Research gap and study positioning

Table I compares the relevant capabilities and scope. This study integrates causal source processing, uncertainty-based optional service, shared footprint rewards, exact checks and closed-loop replay in one decision pipeline. The contribution is the formulation and evaluation of how these components interact, including cases where simple controls perform comparably to learned controls and where mission objectives diverge from deadline attainment.

**Table I. Research positioning across surveillance, routing and learning**

| Reference | Problem | Method | Data | Uncertainty | Information | Replanning | Scope limit |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Kroodsma et al. [2] | Fishing footprint | Track classification | AIS | Coverage caveats | — | — | Transmitting data |
| Paolo et al. [3] | Maritime activity | Imagery and tracking | SAR and AIS | Visibility differences | — | — | Activity assessment |
| Hu et al. [4] | IUU patrol | SPI, APB, DQN | AIS, SAR, encounters | Risk evidence | Risk reward | Search parameter control | Different task and route objective |
| Vansteenwegen et al. [5] | Optional services | Orienteering survey | Benchmark literature | Varies by variant | Prize collection | Varies by variant | No maritime exposure model |
| Kool et al. [8] | Routing | Learned construction | Routing instances | Instance variation | Task reward where applicable | — | Routing benchmarks |
| Brody et al. [11] | Representation | Dynamic graph attention | Graph benchmarks | — | — | — | Node prediction work |
| Krause et al. [13] | Sensor placement | Gaussian-process mutual information | Spatial measurements | Spatial dependence | Information criterion | Sensor placement | Different resource model |
| Pillac et al. [14] | Dynamic routing | Review of information arrival and decisions | Routing literature | Information arrival | Varies by variant | Rolling decisions | Survey scope |
| This work | Surveillance fleet | Union MILP, ACO, PPO and replay | AIS, SAR, encounters | Record and Gaussian indices | Unique cell gain | Static, periodic, adaptive | One region and simulated missions |

## III. Study Area and Data Sources

The study covers the half-open region [8°, 22°) N and [65°, 76°) E over January–December 2022. A row-major half-degree grid contains 616 cells. The Natural Earth 1:10m land geometry [15] marks a cell as marine when its center is outside land, retaining 505 cells. The records are treated as geographic coordinates compatible with WGS84. The supplied export tables lack explicit CRS metadata. The center rule approximates coastal membership and whole-cell spherical area supplies the denominator for area-based descriptive coverage. UTC months define the calendar bins. Twelve months by 505 marine cells produce 6,060 cell-month entries.

AIS apparent fishing effort from Global Fishing Watch (GFW) [16] is provided on a 0.1° lower-left grid with effort in hours and vessel groups such as flag and gear. Valid rows are aggregated without merging distinct analytical groups. The retained marine total is 608,678.08 fishing hours out of 647,718.16 in the regional bounds. Sentinel-1 SAR detections [17] are geolocated point records. Of 37,801 regional detections, 28,167 are provider-classified unmatched, 9,611 are classified matched and 23 remain unresolved. The marine grid retains 26,134 unmatched detections. The 584 regional encounter participant records resolve to 292 unique events when terminal participant suffixes are removed from encounter identifiers. Of these, 245 fall in marine-center cells. Encounter points and activity exports follow GFW documentation [18].

Recorded modality support is based on valid evidence represented in an export cell and month. SAR cells with classified observations may have a recorded zero unmatched count. Encounter listings record events only. Estimating sensor footprints and exposure would require more than the supplied scene identifiers. Recorded support is present in 4,021 AIS, 1,185 SAR and 110 encounter marine cell-months. Observation counts and the source-specific annual maps should therefore be read jointly with coverage limitations. Table II reports dataset quantities, Table III gives geometry and processing settings, and Fig. 1 shows the geographic domain and observed-source aggregates.

**Table II. Sources, record counts, temporal support and preprocessing**

| Source / provider | Input | Raw geography | 2022 regional | Marine retained | Marine cell-month support | Known coverage limit |
| --- | --- | --- | --- | --- | --- | --- |
| AIS fishing effort, GFW [16] | 12 monthly CSVs | 0.1° lower-left grid | 647,718.16 h | 608,678.08 h | 4021 | Transmitter/reception coverage unknown |
| Sentinel-1 SAR, GFW [17] | 12 workbooks | Point detections | 37,801 detected; 28,167 unmatched; 9,611 matched; 23 unresolved | 26,134 unmatched | 1185 | Scene exposure geometry unavailable |
| Encounters, GFW [18] | 1 listing | Event points | 584 participant records; 292 unique events | 245 events | 110 | Event listings lack explicit zero observations |

**Table III. Study geometry and task generation**

| Symbol or parameter | Setting | Units or context |
| --- | --- | --- |
| Grid dimensions | 28 × 22 | latitude × longitude |
| Marine cells | 505 | grid centers |
| SPI weights | .40 / .40 / .20 | AIS / SAR / encounters |
| priority threshold | 0.300 | Phase 1 setting |
| gain threshold | 0.050 | Phase 1 setting |
| information candidate limit | 30 | Phase 1 setting |
| eps km | 80 | Phase 1 setting |
| min samples | 3 | Phase 1 setting |
| observation radius km | 75 | Phase 1 setting |
| service hours | 2 | Phase 1 setting |
| deadline hours | 168.00 | Phase 1 setting |

![Figure 1. Arabian Sea study extent and maritime observations](figures/main/01_02_study_area_maritime_data.png)

**Figure 1.** Arabian Sea study extent and maritime observations. The 0.5° grid spans 65–76° E and 8–22° N. The other panels sum 2022 AIS fishing hours, unmatched SAR detections and encounter counts over marine cells. Log-transformed color scales are source-specific and the coastline and study boundary are shown for reference.

## IV. Proposed Methodology

Figure 2 traces the processing chain from observations to mission feedback. Recorded activity and availability yield a causal priority and an observational uncertainty score. A masked spatial model supplies a separate predictive prior. Candidate cells become tasks with explicit footprints. Search and exact optimization share a fleet evaluator, and the mission simulator updates the residual planning problem after services or scheduled changes.

![Figure 2. Causal evidence, fleet optimization and mission feedback](figures/main/02_01_research_architecture.png)

**Figure 2.** Causal evidence, fleet optimization and mission feedback. AIS fishing effort, unmatched SAR detections and vessel encounters inform causal monthly spatial intelligence. The optimizer evaluates shared fleet coverage over a water graph. Executed route segments update the simulated observation state and resource budgets before replanning.

### A. Multi-source Surveillance Priority Index

Let c index marine cells, t a calendar month and s a source. Let M indicate marine-center membership and X denote a spatial map of unmatched counts in month t. Gaussian smoothing uses a 50-km scale converted separately to row and column steps at 15° N, truncation at four standard deviations, and zero padding. Products in the numerator below are pointwise, and * denotes convolution. The denominator in (1) corrects mean attenuation at the domain edge and marine boundary.

$$
S_t=(K_\sigma*(MX_t))/(K_\sigma*M) \tag{1}
$$

Define the source activity Q as raw AIS fishing hours, smoothed unmatched counts and unique encounters, respectively. The causal scale a is the maximum in strictly previous months. Normalization N clips supported ratios to the unit interval. A zero or unavailable scale yields zero numerical contribution with a support flag. With normalized channel values F, D and E, the Surveillance Priority Index (SPI) is P.

$$
a_{ts}=\max_{k<t,c}Q_{cks} \tag{2}
$$

$$
N(x;a)=\min(1,\max(0,x/a)),\quad a>0 \tag{3}
$$

$$
P_{ct}=0.4F_{ct}+0.4D_{ct}+0.2E_{ct} \tag{4}
$$

The legacy descriptive annual map instead averages monthly maps constructed with separate within-month scales and conventional zero-padded smoothing of the regional counts before marine masking. The corrected monthly descriptive product uses the marine-edge normalization above. Equation (5) defines the retrospective annual summary. January lacks a fitted causal scale. The reproduced annual maximum was 0.76862 and seven marine cells reached 0.30. Figure 3 includes the annual summary, selected causal months, and persistence.

$$
P_c^{annual}=\frac{1}{12}\sum_{t=1}^{12}P_{ct}^{legacy} \tag{5}
$$

![Figure 3. Retrospective, causal and persistent surveillance priority](figures/main/03_03_spatiotemporal_priority.png)

**Figure 3.** Retrospective, causal and persistent surveillance priority. Annual retrospective SPI and June and December causal SPI share the 0–1 scale. The lower panels show December persistence and the monthly median and 90th-percentile SPI over marine cells. The band marks the interval between those descriptive quantiles.

### B. Observational uncertainty and temporal persistence

Let m denote valid record support, q the mean supported SAR detection presence score, and J the visible sources with fitted scales. Missingness U_M is the fraction of unsupported sources, quality U_Q is the complement of q, and divergence U_D is the normalized source range when at least two channels are supported. Let l be the most recent visible record month (including t). Staleness R grows with elapsed months using a two-month scale, with R=1 for unseen sources.

$$
U_M=1-\frac{1}{3}\sum_s m_s,\quad U_Q=1-q \tag{6}
$$

$$
U_D=\max_{s\in J}N_s-\min_{s\in J}N_s \tag{7}
$$

$$
R_s=1-\exp(-(t-l_s)/2),\quad U_R=\frac{1}{3}\sum_s R_s \tag{8}
$$

$$
U_{ct}=\frac{\sum_{j\in K_{ct}}w_jU_{jct}}{\sum_{j\in K_{ct}}w_j} \tag{9}
$$

K denotes supported components and their default weights are (0.40, 0.15, 0.15, 0.30) in the order above. Quality remains undefined where it lacks support. Divergence describes differences across heterogeneous normalized evidence. The renormalization in (9) gives an observational index with no squared activity units.

Let A denote supported causal priority and B an active-cell indicator requiring A=1, positive SPI and SPI at or above a threshold. The default threshold is 0.30 and the rolling alternative uses the past supported 90th percentile. For month k<t let d be the exponential discount with decay 0.35 per month. Persistence H and trend T use only prior supported months.

$$
d_{tk}=\exp(-0.35(t-k)),\quad W_{ct}=\sum_{k<t}d_{tk}A_{ck} \tag{10}
$$

$$
H_{ct}=\frac{\sum_{k<t}d_{tk}A_{ck}B_{ck}}{W_{ct}} \tag{11}
$$

$$
T_{ct}=P_{ct}-\frac{\sum_{k<t}d_{tk}A_{ck}P_{ck}}{W_{ct}} \tag{12}
$$

Insufficient history is flagged and trend is missing when historical or current support fails. Positive activity with sustained history is distinguished from emerging activity with positive trend. The rolling fit uses saved calendar months as the information order. The original delivery times of the historical files are unknown.

### C. Spatial graph construction and learning

The representation graph contains marine-center nodes and symmetric directed adjacency links for four or eight grid neighbors. The research profile uses eight neighbors, 505 nodes, 3,748 directed links and one connected component. Edge length d uses Haversine distance, normalized by the largest adjacency distance for the scalar edge input δ. Layer-generated self-loops have δ=0. The 20 node inputs include normalized activity and validity for each source, contextual SPI, source availability, SAR quality and its support, disagreement and its support, aggregate and source-specific recency, observational uncertainty, persistence, trend and history support. The version used for controller embeddings concatenates two GATv2 heads of width 16. For incoming edge j→i at head h, Θ are learned projections, a is the attention vector and e is its scalar logit computed with LeakyReLU (slope 0.2).

$$
e_{ji}^h=a_h^\top\operatorname{LeakyReLU}(\Theta_d^hx_i+\Theta_s^hx_j+\Theta_e^h\delta_{ji}) \tag{13}
$$

$$
\alpha_{ji}^h=\frac{\exp(e_{ji}^h)}{\sum_{k\to i}\exp(e_{ki}^h)} \tag{14}
$$

$$
z_i=\operatorname{ReLU}(\operatorname{concat}_h\sum_{j\to i}\alpha_{ji}^h\Theta_s^hx_j+b) \tag{15}
$$

$$
\widehat{x}_i=\operatorname{sigmoid}(\operatorname{MLP}(z_i)) \tag{16}
$$

The decoder has a 16-unit ReLU hidden layer and three outputs, with 0.15 dropout on decoder inputs and hidden activations. For the mask set M* of deliberately withheld valid records, target x denotes normalized recorded activity and the loss is the mean squared error over these entries. Masking precedes feature recomputation, including current SPI, smoothing, quality and recency. A current hidden value cannot be recovered from an unmasked aggregate of the same current values. Historical context can use complete previous months.

$$
L_{rec}=\frac{1}{|\mathcal{M}|}\sum_{(c,t,s)\in\mathcal{M}}(\widehat{x}_{cts}-x_{cts})^2 \tag{17}
$$

January–August train the comparative models, September–October governs validation and early stopping, and November–December remains held out. Shared 20% validation and test masks make the paired baseline comparisons commensurable, while training masks vary by epoch. The comparison includes training historical means, adjacent visible means, inverse squared distance weighting (IDW) within 200 km and a normalized-adjacency GCN using the same decoder. Local baselines fall back to training means when no relevant neighbors are visible. A nodewise encoder evaluates removal of graph attention. More demanding missingness checks hide 10–50% of records by random, contiguous or source-ordered masks.

### D. Predictive uncertainty and expected information gain

The research profile uses 20 Monte Carlo draws after fitting with a cap of 55 epochs and nine-epoch patience. For dropout draw k, let Z^(k) be the weighted sum of its inferred normalized source activities using w=(0.4,0.4,0.2). Let b_s be the validation source MSE less MC variance, floored at 10⁻⁶, with 0.02 fallback where validation support is absent. The scalar prior uses the joint draws for the MC variance and an independent residual approximation across sources.

$$
\mu=K^{-1}\sum_k Z^{(k)} \tag{18}
$$

$$
v=\max(10^{-6},\operatorname{Var}_k(Z^{(k)})+\sum_s w_s^2b_s) \tag{19}
$$

Four parity-based occlusion folds predict contextual activity while hiding the target cell inputs. February uses the preceding month and a residual fallback. March–October use rolling fits with validation on the most recent past month. November and December use the earlier frozen model. January has no deployed prior.

For a latent Z with Gaussian mean μ and variance v, let a patrol reveal Y=Z+ε with independent ε of zero mean and variance r>0. Conjugacy adds precisions and updates the mean toward the observation. Using the variance update in (20), subtracting posterior Gaussian differential entropy from prior differential entropy gives expected information I in nats.

$$
v^+=\frac{vr}{v+r},\quad \mu^+=\mu+\frac{v}{v+r}(Y-\mu) \tag{20}
$$

$$
I=\frac{1}{2}\log(v/v^+)=\frac{1}{2}\log(1+v/r) \tag{21}
$$

The noise levels 0.005, 0.02 and 0.08 are scenarios in squared normalized units. Additive rewards across cells assume conditional independence. This formulation values resolving modeled uncertainty, while SPI values the surveillance evidence represented by a cell. Figure 4 contrasts predictive variance, record support and information opportunity.

![Figure 4. Predictive uncertainty and expected information gain](figures/main/04_04_uncertainty_information.png)

**Figure 4.** Predictive uncertainty and expected information gain. December predictive variance, recorded modality count and Gaussian expected information gain are shown across the marine grid. Scatter points are cells and lines mark the marginal 80th percentiles. Availability tracks the supporting records available to the study, while physical sensor coverage remains unknown.

### E. Surveillance task generation

Priority candidates require positive P at least 0.30. Information candidates require I at least 0.05 nats and are capped at the highest 30 per month, breaking ties by cell ID. Haversine DBSCAN [19] uses a radius of 80 km and a three-sample minimum on each candidate set. Noise candidates remain singletons and groups sharing a candidate are merged transitively. For cluster C, its representative j minimizes weighted distance with medoid weights v_i equal to the eligible priority plus eligible information divided by the monthly maximum information. This ensures the representative is an actual marine candidate. A potential service footprint S_j contains all marine cells within 75 km of the representative.

$$
j^\star=\operatorname{argmin}_{j\in C}\sum_{i\in C}v_i d(i,j) \tag{22}
$$

$$
S_j=\{c:d(c,j)\leq 75\ {\rm km}\} \tag{23}
$$

The 2022 handoff contains 306 tasks from February to December (282 information-only, 23 priority-only and one mixed). The monthly handoff records priority-only, information-only and mixed tasks, two modeled service hours, a 168-hour monthly deadline, and the raw footprint. Phase 3 expansion preserves original footprints, adds eligible ranked marine centers with the same radius, and assigns scenario-specific service durations and deadlines. Nearest-medoid ownership supports the descriptive static handoff. The fleet planner uses the original overlapping sets. Figure 5 illustrates task formation and overlap. Algorithm 1 specifies the handoff.

![Figure 5. DBSCAN candidates, task locations and service overlap](figures/main/05_06_task_generation.png)

**Figure 5.** DBSCAN candidates, task locations and service overlap. December candidate cells display DBSCAN task membership and associated reward types. Representative locations and counts of modeled task footprints per marine cell show why selected tasks can overlap. The sensitivity panel summarizes the mean and standard deviation of monthly task counts across DBSCAN radii.

**Algorithm 1. Surveillance task generation**

**Input.** Causal monthly P and I, marine grid, thresholds, information cap, clustering parameters and service radius.

**1.** Form positive thresholded priority candidates and thresholded information candidates. Cap the latter by descending information and ascending cell ID.

**2.** Run Haversine DBSCAN separately on the two candidate sets. Carry unassigned points forward as singleton groups.

**3.** Merge groups sharing any candidate transitively and identify the evidence streams represented by each group.

**4.** Find each weighted marine medoid and compute its radius-based set of marine cells. Attach service duration, deadline and category.

**5.** Compute nearest-medoid ownership for descriptive credit. Export original footprint memberships for fleet union accounting.

**Output.** Candidate surveillance tasks, footprints, metadata and descriptive ownership.

## V. Mathematical Problem Formulation

### A. Problem definition and assumptions

The optional-service problem is a coverage variant of team orienteering. Let V be candidate tasks, K available vessels and E the fixed union of eligible service cells. Each k has current origin o_k, terminal e_k, absolute start t_k, speed s_k and available active hours T_k. Each task i has footprint S_i, duration q_i, deadline b_i and priority flag h_i. Adjacency links between marine centers are removed when the line segment intersects Natural Earth land. Shortest water paths supply d_ij in km, and permitted vessel arcs A_k exclude unreachable pairs. Travel time is d_ij/s_k, with one knot equal to 1.852 km/h. Virtual origins and terminals allow return to coincident locations. A direct terminal move is permitted when reachable within endurance.

### B. Mathematical notation

Table IV summarizes the sets, parameters, variables and derived quantities.

**Table IV. Fleet formulation notation and units**

| Symbol | Role | Domain or units |
| --- | --- | --- |
| c, i, j, k | Marine cell, task or route node, task or route node, vessel | Indices |
| E, V, K, C⁰ | Eligible cells, optional tasks, vessels, previously covered cells | Finite sets |
| oₖ, eₖ, Aₖ | Origin, terminal and permitted vessel arcs | Nodes and arc set |
| Sᵢ, hᵢ | Task service footprint and priority indicator | Set and binary |
| dᵢⱼ, sₖ, Tₖ, tₖ | Water distance, speed, active endurance and start clock | km, km/h, h, h |
| qᵢ, bᵢ, H | Service duration, deadline, lateness horizon | h |
| xᵢⱼₖ, yᵢₖ, z꜀ | Vessel arc, vessel assignment, newly covered cell | Binary |
| aᵢₖ, lᵢₖ, uᵢₖ | Relative service start, visited tardiness and rank | h, h, bounded rank |
| P꜀, I꜀ | Surveillance priority and information opportunity | Dimensionless, nats |
| Rₚ, Rᵢ, Rᴅ | Reference priority, information and distance | Dimensionless, nats, km |
| Cₚ, Cᵢ, Cᴅ, Cʟ, J | Normalized rewards, costs and common objective | Dimensionless |

### C. Decision variables

Let binary x_ijk denote an arc, y_ik assignment of a task to a vessel and z_c activation of newly covered cell c. Continuous a_ik represents service start relative to t_k, l_ik represents visited hours late, and u_ik is the lifted sequence rank bounded by the task count. Assigned tasks alone can be credited. Preexisting covered cells C⁰ are excluded from incremental coverage.

### D. Objective functions

Denominators R_P and R_I are the total priority and information in the fixed eligible set E. R_D is the original fleet endurance-distance allowance ∑_k s_kT_k. Zero denominators yield zero normalized coverage. A static horizon H is the largest t_k+T_k, floored at one hour. The lateness reference denominator is max(1, |V|). A missed high-priority task counts one before division, while a visited high-priority task counts late hours divided by H. Only high-priority tasks enter that numerator.

$$
R_P=\sum_{c\in E}P_c,\quad R_I=\sum_{c\in E}I_c \tag{24}
$$

$$
C_P=R_P^{-1}\sum_{c\in E\setminus C^0}P_c z_c \tag{25}
$$

$$
C_I=R_I^{-1}\sum_{c\in E\setminus C^0}I_c z_c \tag{26}
$$

$$
C_D=R_D^{-1}\sum_k\sum_{ij\in A_k}d_{ij}x_{ijk} \tag{27}
$$

$$
L_i=h_i(1-\sum_k y_{ik}+\sum_k l_{ik}/H) \tag{28}
$$

$$
C_L=\frac{\sum_i L_i}{\max(1,|V|)} \tag{29}
$$

$$
J=0.46C_P+0.44C_I-0.10C_D-0.18C_L \tag{30}
$$

If two services have footprints {a,b} and {b,c}, adding their separate rewards gives b twice. The fleet coverage variables give each of a, b and c precisely one credit. If b was serviced earlier, only a and c can accrue incremental rewards. The objective in (30) credits this union. During a dynamic mission, reference allowances are fixed across strategies before execution and replanning adds a charge of κ=0.004 per actual replan after the initial solve. Realized coverage uses the reward at first service.

$$
J_{mission}=J_{realized}-\kappa N_{replan} \tag{31}
$$

### E. Operational constraints

Departures, terminal arrivals, task flow and fleet assignment use the following equalities and inequality, with each sum restricted to permitted arcs or eligible assignments. Travel legs and services draw on the same active-endurance budget, including the terminal leg. The model permits unused service capacity.

$$
\sum_j x_{o_kjk}=1,\quad\sum_i x_{ie_kk}=1 \tag{32}
$$

$$
\sum_j x_{ijk}=y_{ik}=\sum_j x_{jik} \tag{33}
$$

$$
\sum_k y_{ik}\leq 1 \tag{34}
$$

$$
\sum_{ij}x_{ijk}d_{ij}/s_k+\sum_i q_i y_{ik}\leq T_k \tag{35}
$$

Arrival bounds a^- and a^+ reflect start-to-task travel, service, and terminal return. In hard-deadline mode, the upper bound also clips permitted service starts to the remaining deadline. Soft mode leaves deadline feasibility to the physical bounds and includes tardiness in the objective. M_ijk equals a⁺_ik+q_i+d_ij/s_k for task-to-task arcs. The optional soft-mode tardiness variable is bounded above by H and is fixed to zero for hard mode and for other tasks. For assigned tasks the bound and directed precedence constraints in (36) and (37) propagate service and sailing time. The start has elapsed time zero. Terminal return is also assessed in the ordered validator. The rank inequality (38) excludes cycles even when positions coincide.

$$
a_{ik}^-y_{ik}\leq a_{ik}\leq a_{ik}^+y_{ik} \tag{36}
$$

$$
a_{jk}\geq a_{ik}+q_i+d_{ij}/s_k-M_{ijk}(1-x_{ijk}) \tag{37}
$$

$$
u_{jk}\geq u_{ik}+1-(|V|+1)(1-x_{ijk}) \tag{38}
$$

$$
l_{ik}\geq a_{ik}+(t_k-b_i)y_{ik},\quad l_{ik}\geq 0 \tag{39}
$$

For each new cell c, z_c is at most the sum of its covering assignments and at least each such assignment. Cells with an empty covering set stay inactive. This is a logical OR even when reward on the cell is zero.

$$
z_c\leq\sum_{i,k:c\in S_i} y_{ik} \tag{40}
$$

$$
z_c\geq y_{ik}\quad(c\in S_i) \tag{41}
$$

### F. Exact mathematical optimization

Infeasible arcs and assignments can be removed when building the sparse model. The mixed-integer solver is SciPy’s HiGHS-backed MILP interface [20]. It optimizes the common linearized objective and exports feasible routes, incumbent, upper bound, implemented constraint counts and solver status. For maximum objective J*, an upper bound U and feasible incumbent J_L bracket J*. A relative upper-bound difference using the bound as denominator measures room to improve relative to that bound. A time-limited U can exceed J*, so the comparison is an upper-bound-relative diagnostic. Solver-reported relative gaps follow its interface conventions. An optional ε constraint lower-bounds total unique information while another scalarization is optimized. The heuristic evaluator independently checks ordered routes and their unions.

### G. Computational complexity

A special case with one vessel, disjoint unit footprints, no deadlines and a travel budget is consistent with classical orienteering. The formulation inherits the computational difficulty of this problem family. With n tasks, m cells, K vessels, A ants and T iterations, dense construction costs O(AT(n²m+Kn)) in the worst case, because a fleet places at most n tasks and can test n candidates after each placement. Each dense trail stores O((n+2K)²) entries. Bounded local search caps full objective calls. The sparse MILP can contain O(Kn²+m) variables and branch-and-bound need not scale polynomially.

## VI. Proposed Optimization Framework

### A. Conventional ACO

Conventional ACO samples a feasible move according to edge trail and heuristic desirability. It evaporates accumulated trail memory and reinforces arcs used in selected solutions.

### B. Coverage-aware route construction

In this problem the suitability of a task changes after another vessel services an overlapping footprint. Each ant therefore samples vessel order and maintains a fleet-wide covered set U initialized at C⁰. In the reference construction Δ_P and Δ_I are new reward sums and U is extended following every selection.

$$
\Delta_P(j)=\sum_{c\in S_j\setminus U}P_c \tag{42}
$$

$$
\Delta_I(j)=\sum_{c\in S_j\setminus U}I_c \tag{43}
$$

Define δ_ij=max(0,d_ij+d_je−d_ie) as extra distance relative to immediate return. Let B be remaining active hours and a_j the projected absolute start. Write D(x)=max(x,10⁻⁸), R=max(1,|V|), and w_P,w_I,w_D,w_L for the common coefficients. Urgency g_j and avoided lateness credit L^+ enter the reference heuristic. Write [x]₊=max(x,0). Its resource term Z_ij combines incremental hours, terminal burden and the leg distance. A move must remain feasible with terminal return, respect the selected deadline mode and show positive approximate benefit after incremental distance cost. The score in (48) adds small numerical and urgency bonuses after the benefit calculation.

$$
g_j=h_j/(1+\max(0,b_j-a_j)/6) \tag{44}
$$

$$
L_j^+=\frac{w_Lh_j}{R}\max(0,1-[a_j-b_j]_+/H) \tag{45}
$$

$$
Z_{ij}=0.03+(\delta_{ij}/s_k+q_j)/D(B)+0.12d_{je}/(s_kD(B))+0.10d_{ij}/(s_kD(B)) \tag{46}
$$

$$
B_j=w_P\Delta_P(j)/D(R_P)+w_I\Delta_I(j)/D(R_I)+L_j^+ \tag{47}
$$

$$
\eta_{ij}=(0.001+B_j+0.015g_j)/Z_{ij} \tag{48}
$$

$$
B_j-w_D\delta_{ij}/D(R_D)>10^{-8} \tag{49}
$$

The native traditional baseline uses inverse resource burden in construction and visited fraction less 0.25 C_D in retention. The priority-focused heuristics use (0.002+Δ_P/R_P+0.04g_j)/Z_ij, with the priority-boosted and adapted APB mechanisms applying 1+2h_j. The APB adaptation alternates between ordinary ants and ants that favor a prefix containing high-priority tasks and their three nearest tasks by water distance. Its evaporation follows max(0.05,0.15√(1−t/T)). Native APB ranks by C_P−0.20C_D−C_L. Aligned APB retains the distinguishing prefix, boost and schedule and adopts common-objective scoring and construction rewards. Greedy controls use highest applicable desirability.

### C. Customized dual-pheromone ACO

Mixing weight λ combines feasible priority and information trails. Equation (51) uses stable softmax over feasible set F. A uniform mixture with ε=0.08 retains exploration even when trail or heuristic values become concentrated. The reference uses α=1 and β=2. Applying common objective scoring and union-aware construction to the single-trail control allows the trail count to be varied without changing the objective.

$$
\tau_{ij}^*=\lambda\tau_{ij}^P+(1-\lambda)\tau_{ij}^I \tag{50}
$$

$$
p_{ij}=(1-\epsilon)\operatorname{softmax}_{j\in F}(\alpha\log\tau_{ij}^*+\beta\log\eta_{ij})+\epsilon/|F| \tag{51}
$$

For selected task set A, the multiplicity n_c counts how many selected tasks cover c. For destination i, trail channel m receives an equal split of each eligible cell reward across its n_c visits, scaled by R_m. Credits sum to the normalized unique reward independently of vessel order. Each return arc receives 10% of its vessel’s mean destination credit, and empty relocation receives zero. Each memory selects elites by its own quality score Q_m and also receives reinforcement from common J elites. The raw deposit D^m gives the channel and common elite terms weights 0.8 and 0.2. Its edgewise maximum normalizes scale s=1.45. A zero maximum yields zero deposit in (55). Feasible trails start at one and remain within [0.05,4]. At specified stagnant-iteration multiples they blend 65% of the current value with 35% of the initial value.

$$
n_c=\sum_{i\in A}{\bf 1}[c\in S_i] \tag{52}
$$

$$
g_i^m=R_m^{-1}\sum_{c\in S_i\setminus C^0}r_c^m/n_c \tag{53}
$$

$$
Q_m=\operatorname{clip}_{[0,1]}(C_m/(1+0.6C_D+0.8C_L)) \tag{54}
$$

$$
\tau_{ij}^m\gets\operatorname{clip}_{[0.05,4]}((1-\rho_m)\tau_{ij}^m+\rho_m sD_{ij}^m/\max D^m) \tag{55}
$$

Limited 2-opt, relocation, exchange, insertion and removal/replacement proposals use the same feasibility and objective evaluator. The initial feasible plan, each constructed full fleet and each evaluated local proposal, including rejected proposals, consume the evaluation cap. Figure 6 summarizes the search logic and Algorithm 2 states the iteration.

![Figure 6. Dual-pheromone ACO transition and reinforcement](figures/main/06_07_dual_pheromone_mechanism.png)

**Figure 6.** Dual-pheromone ACO transition and reinforcement. Separate priority and information memories feed the feasible transition rule with a coverage-aware heuristic. Fixed, rule-based, or PPO actions control mixing and evaporation. Independent elites reinforce their corresponding memory after feasible solution construction and local search.

**Algorithm 2. Coverage-aware dual-pheromone ant search**

**Input.** Fleet network, footprints, fixed common objective, feasible reference plan, controller and evaluation budget.

**1.** Set feasible trails to one. Score the direct-return fleet and initialize the incumbent and coverage reference.

**2.** At each control boundary obtain mixing and two evaporation rates. For each ant initialize the fleet covered set and randomly permute vessel order.

**3.** For each vessel filter moves by permitted arcs, deadline mode, and endurance inclusive of return. Compute marginal rewards, screen approximate benefit, and sample a move until no candidate remains.

**4.** Score the complete fleet. Improve the iteration champion with bounded local moves. Count every evaluated proposal and retain a feasible incumbent.

**5.** Partition each credited cell equally across selected tasks. Form channel and shared elites, evaporate and reinforce each memory, then apply the bounded stagnation reset when scheduled.

**Output.** Feasible incumbent, evaluation trace and archived trail diagnostics.

### D. PPO-based parameter control

One episode optimizes a frozen instance. An action advances a block of ACO iterations. The 85-feature state summarizes evidence, fleet and resource state, search effort, stagnation, incumbent and diversity, recent action, and contextual priority–information correlation and footprint overlap. A 32-feature component uses causal graph embedding summaries, zeros in the matched ablation, or neighborhood statistics from eight inverse-water-distance signals. The actor and separate critic each use two 32-unit hidden layers. The Gaussian policy produces three bounded actions a. The affine map gives mixing λ and independent evaporation ρ for priority and information.

$$
\lambda=0.05+0.45(a_1+1),\quad a_1\in[-1,1] \tag{56}
$$

$$
\rho_m=0.02+0.24(a_m+1),\quad m=P,I \tag{57}
$$

With n block calls out of the episode allowance N, improvement ΔJ, block mean incumbent J̄ and a terminal flag T_e, the search reward includes an anytime term and a small effort penalty. The surrogate in (59) uses the current-to-old action probability ratio R, a standardized generalized advantage A and ε_PPO=0.20. Critic loss fits sampled returns and an entropy term promotes action exploration. The actor never selects task arcs directly and the action leaves the objective coefficients fixed.

$$
r=0.8\Delta J+0.15(n/N)\bar J+0.15J_{terminal}T_e-0.002(n/N) \tag{58}
$$

$$
L_{clip}=E[\min(RA,\operatorname{clip}(R,1-\epsilon_{PPO},1+\epsilon_{PPO})A)] \tag{59}
$$

The saved Phase 3 fits use SB3 [21], Adam, discount 0.97, GAE 0.95, entropy coefficient 0.015, and four epochs per 64-step rollout. Training uses February–August with varied search lengths and initial trail spread. A deterministic evaluation on September–October selects between checkpoints at 512 and 2,048 transitions by mean anytime objective. The November–December test uses frozen policies and preassigned seed matching. Deployment uses the deterministic mean action every two iterations.

**Algorithm 3. PPO training, selection and inference**

**Input.** Chronological training and validation cases, action ranges, predefined checkpoint stages.

**1.** Initialize actor and critic. Sample training instance, search length and initial trail spread for each episode.

**2.** Encode operational, search and spatial context. Sample the clipped action, map its three coordinates, and apply them to a block of constrained ant search.

**3.** Observe block and terminal rewards, compute generalized advantages, and update actor and critic over the rollout.

**4.** Evaluate scheduled checkpoints on frozen validation cases. Save the policy with greatest mean anytime objective.

**5.** During evaluation obtain deterministic actions from the saved actor every two iterations while keeping the evaluator and objective fixed.

**Output.** Selected policy, action traces and validation scores.

### E. Dynamic maritime surveillance

A mission begins with a feasible initial fleet plan. The simulator uses seeded Gaussian proxy states and observation noise and schedules changes in priority and deadlines, prior variance, vessel availability or endurance. At an epoch, it executes at most one complete leg and service per available vessel or a terminal return. The shared clock advances to the last finish, while deadlines use actual vessel-specific service starts. For a completed task, elapsed active endurance decreases by d_ij/s_k+q_j. New service cells are credited once, with first-observation order resolved by service finish and deterministic ties. Posterior updates from Section IV apply only to cells observed in simulation and update their residual expected gain.

$$
T_k^+=T_k-d_{ij}/s_k-q_j \tag{60}
$$

$$
I_c^+=\frac{1}{2}\log(1+v_c^+/r_c) \tag{61}
$$

Static follows the initial suffix with required feasibility handling. Periodic planning reevaluates every two decision epochs after the initial solve. Adaptive planning reevaluates when the suffix becomes infeasible, when normalized scenario changes cross the configured threshold, or when the preceding epoch’s accrued information divided by the fixed information reference reaches the threshold. The trigger is 0.09, including the normalized event magnitudes. An unavailable vessel returns and is deactivated. A reduction of available hours preserves the mandatory return reserve. The simulated priority shock changes a footprint and service deadline. An information deficit perturbs prior variance and a latent proxy. With F_max the largest footprint and η=9 the public shock allowance multiplier, the references add ηF_max times 0.45 to priority mass and ηF_max times the maximum increase in Gaussian gain to information mass. The modeled variance increment is 0.02 and reduced endurance is 65% of remaining hours, subject to return reserve. The six-epoch horizon and these allowances are identical across strategies. Prefix, time, covered cells, current positions and spent resources persist through each replan.

**Algorithm 4. Rolling-horizon maritime patrol**

**Input.** Initial fleet, event schedule, Gaussian priors, observation noise and planner.

**1.** Reserve terminal resources, compute the initial plan and initialize seeded simulated latent activity.

**2.** At each epoch apply scheduled changes and verify the remaining suffix. Use the selected strategy to determine whether to replan from actual positions, with completed tasks excluded.

**3.** Execute the next complete service or terminal leg for each vessel and debit active hours. Advance the mission clock to the last finish.

**4.** Reveal the first synthetic observation per newly covered cell, update the prior and record modeled information. Preserve the executed prefix, terminal reserve and accrued reward.

**5.** Charge actual replans. Continue until services end and verify final terminal returns.

**Output.** Executed legs, posterior summaries, replans and mission performance.

## VII. Experimental Setup

### A. Temporal splits, benchmark construction and environment

The comparative spatial models use chronological training, validation and test partitions. PPO training excludes January because it lacks causal priority scales. The frozen benchmark manifest contains 58 cases across those splits. Eight test cases contain 8, 22, 42 or 72 individually reachable tasks in each of November and December. Instances use reachable maritime cells and saved footprints, seeded offshore staging, fleet speeds, endurance, service durations and deadlines. Expanded high-priority candidates use the reachable-cell 88th percentile clipped to [0.03,0.30], while existing labels are preserved. Joint reachability additionally depends on combining visits within the shared schedule and each vessel’s hours. Tables V, VI, VII, and VIII document the operating assumptions, search settings, learning configurations and actual benchmark characteristics.

**Table V. Mathematical and operating configuration**

| Symbol or parameter | Setting | Units or context |
| --- | --- | --- |
| C P, C I | Unique covered priority / information | fraction |
| D | Fleet water-path distance | Dist. (km) |
| T k | Available active endurance | hours |
| q i, b i | Service duration and service-start deadline | hours |
| x, y, z | Arc, assignment and cell decisions | binary |
| Priority / information / distance / lateness | .46 / .44 / .10 / .18 | fixed common weights |
| Simulated vessels | 1–4 | per test case |
| Simulated endurance per vessel | 25.3–47.0 | hours |

**Table VI. Ant colony optimization and pheromone settings**

| Symbol or parameter | Setting | Units or context |
| --- | --- | --- |
| Ants | 4 | principal population |
| Evaluation budget | 101 | complete objective calls |
| Alpha | 1 | pheromone exponent |
| Beta | 2 | heuristic exponent |
| Exploration | 0.080 | uniform probability mixture |
| Bounds | 0.05–4.0 | pheromone units |
| Lambda | 0.550 | tuned fixed |
| Priority evaporation | 0.180 | tuned fixed |
| Information evaporation | 0.200 | tuned fixed |
| Deposit multiplier | 1.450 | peak deposit relative to evaporation |
| Local evaluations | 2 | per principal iteration |
| Reset interval | 5 | stagnant iterations |

**Table VII. Spatial graph and policy configuration**

| Symbol or parameter | Setting | Units or context |
| --- | --- | --- |
| GATv2 | 2 × 16 heads + 16 hidden decoder | spatial encoder |
| GAT dropout | 0.150 | dimensionless |
| Policy | 32 × 32 actor and critic | 85 features |
| Adam learning rate | 0.0005 | PPO |
| Gamma, GAE, clipping | .97, .95, .20 | PPO |
| Mixing / evaporation | .05–.95 / .02–.50 | continuous |
| Training episodes | 4, 6 or 8 iterations with two ants | interval two |
| Final training steps | 18432 | aggregate |
| Training seeds | 42, 133, 251 | independent policy fit |
| Splits | February–August / September–October / November–December | train / validation / test |

**Table VIII. Held-out benchmark characteristics**

| Benchmark | Tasks | Reachable | Priority ratio | Vessels | Overlap | Tightness | Conflict | Feasible pairs | Pair fraction | Median sep. (km) | Seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| m11-small-0 | 8 | 8 | 0.250 | 1 | 0.050 | 3.503 | 1.205 | 3 | 0.107 | 353.89 | 20 |
| m11-medium-1 | 22 | 22 | 0.318 | 2 | 0.311 | 3.913 | 1.357 | 197 | 0.853 | 395.67 | 20 |
| m11-large-2 | 42 | 42 | 0.333 | 3 | 0.279 | 5.324 | 1.241 | 771 | 0.895 | 555.98 | 20 |
| m11-stress-0 | 72 | 72 | 0.361 | 4 | 0.284 | 9.330 | 1.093 | 2386 | 0.933 | 688.64 | 3 |
| m12-small-0 | 8 | 8 | 0.125 | 1 | 0.100 | 2.950 | 1.367 | 10 | 0.357 | 324.87 | 20 |
| m12-medium-1 | 22 | 22 | 0.318 | 2 | 0.215 | 3.800 | 1.560 | 165 | 0.714 | 389.18 | 20 |
| m12-large-2 | 42 | 42 | 0.500 | 3 | 0.290 | 4.933 | 1.350 | 714 | 0.829 | 515.36 | 20 |
| m12-stress-0 | 72 | 72 | 0.417 | 4 | 0.355 | 9.497 | 1.395 | 2510 | 0.982 | 586.04 | 3 |

The archive uses Python, NumPy and SciPy, with PyTorch and PyTorch Geometric for spatial learning, Stable-Baselines3 for PPO, and a local FastAPI/React application. Reproduction commands set BLAS and OpenMP thread counts to one. The runtime comparisons refer to the original local execution, with savings and variability conditional on its environment. The validation artifacts identify Windows and CPU execution; the preserved Phase 3 summary does not identify a processor model or per-run hardware utilization. The earlier CPU reference reported Python 3.14.4, SciPy 1.17.1, Gymnasium 1.2.3 and SB3 2.7.0. Table VII includes the policy learning rate of 0.0005 and the training search blocks with two ants. Checkpoint selection and policy seeds (42, 133, 251) are independent of evaluation seeds.

### B. Static designs, baseline controls and exact solver

The six principal cases use the 8-, 22- and 42-task regimes and 20 paired seeds per algorithm (710–729). Four ants and up to two local calls per iteration operate under a cap of 101 objective calls including the initial plan. The iteration ceilings calculated from the budgets are 26 for principal and 64 for stress; counted objective calls limit the actual iterations. The 72-task stress cases use three seeds (710–712) and 251 calls. These designs yield 1,680 principal and 24 stress evaluations. Deterministic greedy references use a constructive pass and bounded improvement, so they deliberately consume fewer objective calls. Objective-call traces store both the incumbent selected by the method and the best common score encountered.

Fourteen search methods separate modeling and optimizer choices. Greedy priority and greedy multiobjective methods expose the benefit of repeated constructive search. Traditional ACO, priority-boosted ACO and native adapted APB use method-specific ranking, while their final plans are scored on the common evaluator. Objective-aligned APB and matched single-trail ACO use common scoring. Fixed and validation-tuned dual controls probe static parameterization, rule and random controls probe action adaptation, and the three PPO variants vary the spatial representation. Static priority, information, travel and lateness measures use fixed reference masses for each benchmark. Feasibility was independently checked for returned plans. The exact benchmark cohort contains both eight-task and both 22-task settings and one 42-task setting; the latter uses a three-second solve limit.

### C. Dynamic experiments, endpoints and inference

The dynamic event library extends the December 22-task case with 12 conditions. These are stable, emerging priority, multiple hotspots, shifting hotspot, increasing uncertainty, information deficit, sequential changes, vessel unavailability, reduced endurance, added service duration, shortened deadline and delayed vessel. Each planning call is capped at 61 objective evaluations. Twelve event configurations with three seeds are paired across static, periodic and adaptive strategies using the same optimizer. A further optimizer-control cohort fixes adaptive replanning for 45 trials, producing 153 simulated missions in total. The main endpoint is the realized common mission objective with replan charges. Supplemental endpoints are unique priority and information, deadlines met per high-priority candidate, replans, sailed distance, hours and violations. A missed high-priority candidate contributes zero to the compliance fraction. Lateness and compliance therefore provide different views of execution.

The primary static analysis pairs seeds within case, then averages contrasts within historical-month blocks. Exact sign flips operate on these two blocks and Holm adjustment controls the predeclared comparison family. Ninety-five percent interval columns summarize bootstrap draws at the specified block level. Wins, ties, losses and rank-biserial effects describe paired outcomes. With only two historical blocks, the minimum attainable two-sided p-value is 0.50. For the main dynamic comparison, scenario groups are the paired units, with the same event and observation seeds under each policy. Family-adjusted results are interpreted conditional on the 12 synthetic groups drawn around one case.

## VIII. Results and Discussion

### A. Spatial reconstruction and missingness

RQ4 asks whether graph learning improves reconstruction of withheld source activity. Figure 7 compares pooled held-out results under shared 20% masks, spatially structured missingness, and interval reliability. Neighborhood averaging had RMSE 0.08629, IDW 0.08774, historical means 0.10775, GCN 0.10794 and GATv2 0.11073. Table IX reports paired-mask mean MAE and RMSE. The order suggests that geographically proximate direct observations carried useful information with little need for fitted transformations in these two test months. The result is consistent with limited training diversity, The design leaves limited history, model capacity and tuning as possible explanations.

Contiguous missingness removes the neighbors on which the strongest baseline depends. At 50% masking, neighborhood RMSE was 0.09321 with random masking and 0.11028 with contiguous masking. GCN and GATv2 reached 0.10514 and 0.10684 under the latter pattern. This reversal limits generalizing the pooled baseline ordering across outage types. As it expands, the scope for recovering targets from near observations narrows, and the relevant relationship is between error and the geometry of missing blocks as well as their count. The calibration panels compare nominal 90% intervals with empirical bin coverage under the same proxy labels. An interval derived from dropout and validation residuals should be interpreted with those reliability diagnostics. Removing graph attention gave held-out RMSE 0.10767 and removing the uncertainty feature gave 0.11922, against 0.11073 for the full graph model. These changes describe the tested spatial feature interventions. The downstream routing controls separately vary the representation supplied to PPO.

![Figure 7. Held-out spatial models and missingness](figures/main/07_05_spatial_model_evaluation.png)

**Figure 7.** Held-out spatial models and missingness. Phase 1 pooled reconstruction RMSE compares historical mean, neighborhood mean, IDW, GCN and GATv2. Points and bars represent seeds and their descriptive standard deviation. Curves show contiguous missingness and empirical coverage by uncertainty bin against the nominal 90% interval. Neighborhood averaging yielded the smallest mean held-out RMSE.

**Table IX. Held-out spatial reconstruction under shared masks**

| Method | Replicates | MAE | RMSE |
| --- | --- | --- | --- |
| Historical mean | 3 | 0.04911 | 0.10775 |
| Neighborhood mean | 3 | 0.03699 | 0.08629 |
| IDW | 3 | 0.03811 | 0.08774 |
| GCN | 3 | 0.05119 | 0.10794 |
| GATv2 | 3 | 0.05131 | 0.11073 |

### B. Information acquisition in controlled reveal

RQ4 and RQ6 distinguish mathematical information from reconstruction benefit. Random, priority, observational uncertainty and information policies select cells from a common finite observed pool with a shared synthetic observation noise draw for each eligible cell. At budget 10 the pure expected-information policy obtained 1.8028 modeled nats and 0.03718 modeled variance reduction. The SPI-ranked strategy realized the strongest recorded proxy RMSE reduction of 0.00784 with 1.12077 expected nats. The expected-information policy reduced proxy RMSE by 0.00139. Ordering by prior variance predictably favors the Gaussian entropy measure. The held-out error endpoint depends on whether surrogate priors are misaligned with observed targets and on the realized observation noise. Table X includes the random and observational-uncertainty controls, which acquired 0.57312 and 0.27637 modeled nats, respectively. This controlled reveal therefore supports treating information and activity as distinct planning inputs, with no calibration to actual reconnaissance quality.

**Table X. Matched budget-10 observation reveal results**

| Selection | Replicates | Expected nats | Variance reduction | RMSE reduction | Priority fraction |
| --- | --- | --- | --- | --- | --- |
| Random | 6 | 0.57312 | 0.00555 | 0.00036 | 0.10354 |
| Highest SPI | 6 | 1.12077 | 0.01329 | 0.00784 | 0.69152 |
| Highest observational uncertainty | 6 | 0.27637 | 0.00065 | 0.00003 | 0.00043 |
| Highest expected information | 6 | 1.80280 | 0.03718 | 0.00139 | 0.36996 |

### C. Route comparison on common geography

RQ1 and RQ2 ask how objective alignment changes selected services. Figure 8 depicts archived routes with common geography and matched case and seed. Vessels share the same task layer and underlying causal SPI. Separation of departure, terminal and numbered task locations makes differences in ordering and allocation visible. Footprint overlays expose service overlap on common cells. A strong priority corridor can draw multiple variants toward neighboring targets. Once a task covers a cell, the common evaluator rewards another overlapping task only for additional cells and any improvement in its deadline contribution. In the illustrated December 22-task case with seed 710, traditional ACO, tuned dual and PPO–GAT selected seven, six and seven tasks and traveled 1,127.91, 1,084.25 and 1,078.35 km. Their common objectives were 0.37440, 0.37515 and 0.39432. Traditional ACO accrued the most modeled information (1.86125 nats versus 1.52174 and 1.51813), while PPO–GAT covered the largest priority fraction (0.77763). These values describe one matched case. Across the principal cohort PPO–GAT traveled farther on average than traditional ACO.

![Figure 8. Comparative patrol routes at matched scenario and seed](figures/main/08_08_comparative_patrol_routes.png)

**Figure 8.** Comparative patrol routes at matched scenario and seed. Routes use common geography and an underlying causal SPI layer. Color distinguishes vessels, arrows give travel direction, and numeric labels give task visit order. Squares mark starting depots and crosses mark terminals. Where Phase 1 task IDs match, highlighted cells mark served modeled footprints. Distances follow the water graph.

### D. Static optimization quality and cost

RQ1–RQ3 are evaluated over 120 paired principal runs per method. Table XI reports all methods on the common objective with priority fraction, modeled information, distance, lateness, runtime and violations. Figure 9 shows instance-level variability and trade-offs. PPO–GAT dual averaged 0.32792 compared with 0.25475 for traditional ACO and 0.32094 for native adapted APB. Its paired differences were +0.07317 and +0.00698. Against objective-aligned APB the difference was +0.00122. The pattern is consistent with objective alignment accounting for much of the descriptive improvement over native baselines.

The traditional, native APB and PPO–GAT mean route distances were 1,095.81, 1,251.47 and 1,268.64 km, respectively. PPO–GAT covered 0.63552 of eligible priority and acquired 1.60470 nats, compared with 0.64262 and 1.44708 nats for native APB. Extra modeled information coincided with less priority coverage and longer travel than that baseline. The matched single trail averaged 0.32798 and the tuned and rule-based dual controls averaged 0.32770 and 0.32790. Random and neighborhood-policy variants also reached close scores. Static evaluation consequently supports feasibility and comparable common-objective solution quality among aligned controls. Preference across new historical months remains unresolved.

**Table XI. Matched principal static method comparison (120 runs per method)**

| Method | N | Objective | SD | Priority | Info. (nats) | Dist. (km) | On time | Time (s) | Viol. | Late cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Adapted APB | 120 | 0.32094 | 0.085 | 0.643 | 1.447 | 1,251.47 | 0.388 | 0.117 | 0 | 0.158 |
| Aligned APB | 120 | 0.32670 | 0.078 | 0.636 | 1.598 | 1,286.68 | 0.378 | 0.122 | 0 | 0.161 |
| Fixed dual | 120 | 0.32770 | 0.077 | 0.633 | 1.622 | 1,268.07 | 0.375 | 0.128 | 0 | 0.163 |
| Greedy multi | 120 | 0.32719 | 0.071 | 0.628 | 1.645 | 1,254.93 | 0.381 | 0.003 | 0 | 0.167 |
| Greedy priority | 120 | 0.30775 | 0.073 | 0.615 | 1.490 | 1,280.97 | 0.376 | 0.003 | 0 | 0.174 |
| PPO–GAT dual | 120 | 0.32792 | 0.078 | 0.636 | 1.605 | 1,268.64 | 0.380 | 0.165 | 0 | 0.161 |
| PPO dual, neighbor | 120 | 0.32850 | 0.077 | 0.634 | 1.631 | 1,273.48 | 0.378 | 0.142 | 0 | 0.163 |
| PPO dual, zero | 120 | 0.32817 | 0.078 | 0.635 | 1.617 | 1,275.46 | 0.372 | 0.145 | 0 | 0.162 |
| Priority boosted | 120 | 0.32320 | 0.082 | 0.645 | 1.490 | 1,295.13 | 0.380 | 0.114 | 0 | 0.159 |
| Random dual | 120 | 0.32835 | 0.076 | 0.635 | 1.614 | 1,272.85 | 0.381 | 0.134 | 0 | 0.161 |
| Rule dual | 120 | 0.32790 | 0.077 | 0.632 | 1.633 | 1,268.81 | 0.378 | 0.129 | 0 | 0.164 |
| Matched single | 120 | 0.32798 | 0.078 | 0.634 | 1.616 | 1,261.86 | 0.371 | 0.117 | 0 | 0.164 |
| Traditional ACO | 120 | 0.25475 | 0.080 | 0.473 | 1.531 | 1,095.81 | 0.378 | 0.114 | 0 | 0.187 |
| Tuned dual | 120 | 0.32770 | 0.077 | 0.633 | 1.622 | 1,268.07 | 0.375 | 0.126 | 0 | 0.163 |

![Figure 9. Static performance and computational cost](figures/main/09_10_static_baseline_performance.png)

**Figure 9.** Static performance and computational cost. Each point is a benchmark mean over its evaluation seeds. Larger markers show the mean over benchmarks, with descriptive 95% instance-bootstrap intervals where multiple benchmarks exist. Coverage and compliance are fractions, while distance and runtime use kilometers and seconds.

### E. Anytime behavior and resource use

RQ2–RQ3 examine progress before the final budget. Figure 10 uses the overlapping observed evaluation window and holds each last-seen score until the next recorded call. This avoids comparing a selected native incumbent directly with the best common score encountered. Both the absolute opportunity and the shape of the trajectories vary by reachable task count. Fast early improvements often correspond to finding a feasible task combination substantially better than direct return. Later steps compare smaller marginal changes and plateaus. PPO–GAT had a mean anytime score of 0.31761 and the single trail 0.31701. This small descriptive gap and the comparable final score give limited evidence for an anytime benefit. Greedy methods use fewer calls by design and wall time includes implementation overhead outside the objective-call budget.

![Figure 10. Anytime performance by reachable-task complexity](figures/main/10_09_matched_anytime_performance.png)

**Figure 10.** Anytime performance by reachable-task complexity. Best common objectives are plotted on the overlapping recorded evaluation window. Values are held at the last recorded evaluation; seeds are averaged within each instance before resampling instances for descriptive percentile intervals. Categories with one recorded instance have no bootstrap band.

### F. Exact certificates and heuristic distance to optimum

RQ6 asks whether the heuristic reaches an independently certified quality level. Figure 11 and Table XII show the four certificates and the remaining bound. HiGHS certified November objectives of 0.32594 (eight tasks) and 0.38284 (22 tasks), and December objectives of 0.43074 and 0.39547 for the same task counts. PPO–GAT met both small optima and averaged 2.63% and 3.15% below the certified 22-task optima. On the time-limited 42-task case the feasible incumbent was 0.24140 and the upper bound 0.30983. The heuristic mean of approximately 0.23932 is close to the solver incumbent, while the bound-based relative difference of about 22.76% leaves material uncertainty about true optimality. Certificate availability is therefore a property of the test instance and resource limit.

**Table XII. Exact solver certificates, bounds and PPO–GAT heuristic gaps**

| Benchmark | Task count | Proven optimal | Objective | Upper bound | Solver status | Solver gap | Time (s) | ACO mean | Abs. gap | Bound gap (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| m11-small-0 | 8 | Yes | 0.32594 | 0.32594 | 0 | 0 | 0.586 | 0.32594 | 0 | — |
| m11-medium-1 | 22 | Yes | 0.38284 | 0.38284 | 0 | 0 | 1.401 | 0.37278 | 0.01006 | — |
| m12-small-0 | 8 | Yes | 0.43074 | 0.43074 | 0 | 0 | 0.021 | 0.43074 | 0 | — |
| m12-medium-1 | 22 | Yes | 0.39547 | 0.39547 | 0 | 0 | 1.173 | 0.38304 | 0.01244 | — |
| m11-large-2 | 42 | No | 0.24140 | 0.30983 | 1 | 0.227 | 3.021 | 0.23932 | — | 22.758 |

![Figure 11. HiGHS incumbent, bound and heuristic gap](figures/main/11_11_exact_optimality.png)

**Figure 11.** HiGHS incumbent, bound and heuristic gap. Incumbents, upper bounds, absolute differences, relative gaps and solver runtime use the saved final benchmark records. Relative certified gaps are plotted with circles and time-limited bound-based gaps with crosses. The solver log identifies the certified status of each instance.

### G. Multi-objective trade-offs

RQ2 and RQ6 concern whether planners can expose different priorities. The weighted runs vary the allocation between priority and information and evaluate all solutions along common reporting axes. Figure 12 displays evaluated nondominated points across the stated directions. Table XIII reports objective-weight sensitivity using each tested criterion and the common reference. Increasing priority weight can favor locations with weak information returns and can change which longer transits are worthwhile. Distance and lateness shift with the combination of stops and urgency, so a change in priority share need not produce a monotone distance response. Exact ε-constrained points from one small case establish optima conditional on the tested information thresholds. The plotted empirical set is restricted to saved routes.

![Figure 12. Empirical priority, information and distance trade-offs](figures/main/12_12_empirical_tradeoffs.png)

**Figure 12.** Empirical priority, information and distance trade-offs. Saved weighted-sum runs are projected onto paired objective axes and colored by their priority weight share. Outlined points are nondominated among the evaluated routes under all recorded dominance directions. This finite candidate set offers an empirical trade-off comparison.

**Table XIII. Sensitivity to common objective weights**

| Configuration | Method | Weight priority | Weight information | Weight distance | Weight lateness | Priority | Info. (nats) | Dist. (km) | Late cost | Reference objective |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| balanced | Matched single | 0.460 | 0.440 | 0.100 | 0.180 | 0.697 | 1.730 | 987.78 | 0.133 | 0.37970 |
| balanced | Tuned dual | 0.460 | 0.440 | 0.100 | 0.180 | 0.691 | 1.718 | 981.47 | 0.133 | 0.37617 |
| deadline | Matched single | 0.460 | 0.440 | 0.100 | 0.450 | 0.705 | 1.600 | 987.63 | 0.110 | 0.37658 |
| deadline | Tuned dual | 0.460 | 0.440 | 0.100 | 0.450 | 0.693 | 1.645 | 981.65 | 0.117 | 0.37368 |
| distance | Matched single | 0.460 | 0.440 | 0.300 | 0.180 | 0.680 | 0.932 | 434.73 | 0.117 | 0.34339 |
| distance | Tuned dual | 0.460 | 0.440 | 0.300 | 0.180 | 0.685 | 1.087 | 462.91 | 0.132 | 0.35431 |
| information | Matched single | 0.200 | 0.700 | 0.100 | 0.180 | 0.694 | 1.763 | 1,029.75 | 0.142 | 0.37646 |
| information | Tuned dual | 0.200 | 0.700 | 0.100 | 0.180 | 0.694 | 1.782 | 1,018.04 | 0.141 | 0.37886 |
| Priority | Matched single | 0.700 | 0.200 | 0.100 | 0.180 | 0.684 | 1.112 | 535.33 | 0.117 | 0.35427 |
| Priority | Tuned dual | 0.700 | 0.200 | 0.100 | 0.180 | 0.690 | 1.124 | 548.59 | 0.119 | 0.35696 |

### H. Pheromone specialization

RQ2 uses archived diagnostics to evaluate whether separate memories evolve differently. In Fig. 13, divergence is the Frobenius norm of the difference divided by the sum of separate norms on the retained trail matrices. Mean PPO–GAT divergence was 0.122 for small, 0.287 for medium and 0.229 for large cases. In the medium traces the deposit-to-evaporation ratios averaged 0.255 for priority and 0.324 for information. Early feasible-arc transition entropy and distinct-route fraction describe the distribution the ants encounter. Trail saturation shows when an entry hits its numerical limits. Supplementary Fig. S3 provides bound and reset context. These indicate specialization of internal memory. A comparable final objective indicates any incremental static advantage remains unresolved.

![Figure 13. Independent pheromone memory and deposit behavior](figures/main/13_13_pheromone_specialization.png)

**Figure 13.** Independent pheromone memory and deposit behavior. Final priority and information matrices share an intensity scale. The signed difference masks inactive arcs. Diagnostic traces display matrix divergence, distinct-route fraction and reinforcement relative to evaporation. The selected arc has the largest absolute final trail difference in the illustrated archive.

### I. PPO learning and spatial context

RQ3 and RQ4 compare controllers and representations under common route scoring. Nine fits accumulated 18,432 transitions. Four validation selections retained 2,048-transition checkpoints and five retained 512-transition checkpoints. In medium PPO–GAT traces, action standard deviations were 0.01261 for mixing, 0.00434 for priority evaporation and 0.00109 for information evaporation. Figure 14 and Supplementary Fig. S2 show checkpoint, action and training evidence. A small amount of action variation can still produce different trails after replay, but the objective effects are small here. Fixed and rule differences relative to PPO–GAT were +0.00022 and +0.00002 in favor of PPO–GAT. Zero and neighborhood features had slightly higher average final scores than GAT. These scores provide limited evidence that the GAT block adds value downstream. Simpler controls remain valid references for future learning comparisons.

![Figure 14. PPO learning, validation and held-out actions](figures/main/14_14_ppo_learning_adaptation.png)

**Figure 14.** PPO learning, validation and held-out actions. Training reward uses a 32-transition moving mean across seeds. Validation means and descriptive seed variation assess staged checkpoints. A representative held-out run shows the three action parameters. The final panel compares fixed, rule-based, random and learned controllers where evaluated.

### J. Statistical comparisons and component ablation

For the principal static comparison, PPO–GAT versus traditional recorded 115 wins, one tie and four losses. Versus native adapted APB it recorded 61 wins, 42 ties and 17 losses. Versus matched single it recorded 36 wins, 48 ties and 36 losses and a −0.00006 mean difference. Full comparisons are reported in Supplementary Table S-I. Table XIV gives paired effects and inferential units. The primary static tests all had Holm-adjusted p=1.00 under parent-month sign flips. Seed-level consistency documents behavior on sampled instances. The inference remains limited to two month blocks.

The 360 saved ablation evaluations perturb trail credit, coverage-aware construction and local search while retaining the common full evaluator. Equal-split credit compared with route-order credit averaged +0.00207 across 18 diagnostic pairs. Standard local search did not uniformly beat limited search with the same total calls. Figure 15 joins the effects and ablation overview and Table XV provides component detail. Equal-split credit has the mechanical property that a route-order permutation leaves total reward allocation unchanged per destination set, irrespective of the uncertain performance effect.

**Table XIV. Paired effects on principal static and simulated mission objectives**

| Comparison | Metric | Blocks | Mean difference | Ci low | Ci high | Effect size | Holm p | Wins | Ties | Losses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PPO–GAT dual vs Traditional ACO | Objective | 2 | 0.07317 | 0.07053 | 0.07580 | 1 | 1 | 115 | 1 | 4 |
| PPO–GAT dual vs Adapted APB | Objective | 2 | 0.00698 | 0.00680 | 0.00716 | 1 | 1 | 61 | 42 | 17 |
| PPO–GAT dual vs Aligned APB | Objective | 2 | 0.00122 | 0.00098 | 0.00146 | 0.400 | 1 | 46 | 43 | 31 |
| PPO–GAT dual vs Matched single | Objective | 2 | -0.00006 | -0.00078 | 0.00065 | 0 | 1 | 36 | 48 | 36 |
| PPO–GAT dual vs Fixed dual | Objective | 2 | 0.00022 | -0.00019 | 0.00063 | 0.200 | 1 | 36 | 52 | 32 |
| PPO–GAT dual vs Tuned dual | Objective | 2 | 0.00022 | -0.00019 | 0.00063 | 0.200 | 1 | 36 | 52 | 32 |
| PPO–GAT dual vs Rule dual | Objective | 2 | 0.00002 | -0.00150 | 0.00154 | 0 | 1 | 40 | 49 | 31 |
| PPO–GAT dual vs Random dual | Objective | 2 | -0.00043 | -0.00096 | 0.00010 | 0.200 | 1 | 35 | 46 | 39 |
| PPO–GAT dual vs PPO dual, zero | Objective | 2 | -0.00025 | -0.00068 | 0.00018 | 0 | 1 | 34 | 55 | 31 |
| PPO–GAT dual vs PPO dual, neighbor | Objective | 2 | -0.00058 | -0.00099 | -0.00017 | -0.200 | 1 | 31 | 59 | 30 |
| adaptive vs static | Mission J | 12 | 0.01630 | 0.00739 | 0.02553 | 0.964 | 0.00781 | 24 | 6 | 6 |
| periodic vs static | Mission J | 12 | 0.00934 | -0.00073 | 0.02010 | 0.308 | 0.12744 | 18 | 1 | 17 |
| adaptive vs periodic | Mission J | 12 | 0.00696 | 0.00473 | 0.00919 | 0.974 | 0.00293 | 27 | 2 | 7 |

**Table XV. Search component ablations**

| Factor | Level | Method | Objective | Priority | Info. (nats) | Dist. (km) | Time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| controller | ppo | PPO–GAT dual | 0.33027 | 0.644 | 1.587 | 1,287.91 | 0.127 |
| controller | random | Random dual | 0.32762 | 0.630 | 1.632 | 1,263.56 | 0.103 |
| controller | rules | Rule dual | 0.32744 | 0.634 | 1.617 | 1,275.51 | 0.103 |
| controller | tuned | Tuned dual | 0.32775 | 0.632 | 1.628 | 1,268.28 | 0.114 |
| local search | limited | Fixed dual | 0.32775 | 0.632 | 1.628 | 1,268.28 | 0.113 |
| local search | limited | Matched single | 0.32757 | 0.633 | 1.619 | 1,261.59 | 0.098 |
| local search | none | Fixed dual | 0.33042 | 0.636 | 1.657 | 1,286.50 | 0.176 |
| local search | none | Matched single | 0.32933 | 0.633 | 1.639 | 1,262.73 | 0.155 |
| local search | standard | Fixed dual | 0.31843 | 0.619 | 1.572 | 1,241.71 | 0.063 |
| local search | standard | Matched single | 0.32236 | 0.626 | 1.584 | 1,255.50 | 0.055 |
| mechanism | common elites | Fixed dual | 0.32684 | 0.636 | 1.600 | 1,291.72 | 0.106 |
| mechanism | naive marginal | Fixed dual | 0.32830 | 0.631 | 1.611 | 1,229.09 | 0.110 |
| mechanism | no reset | Fixed dual | 0.32884 | 0.632 | 1.649 | 1,273.01 | 0.104 |
| mechanism | order credit | Fixed dual | 0.32567 | 0.627 | 1.616 | 1,253.66 | 0.099 |
| mechanism | reference | Fixed dual | 0.32775 | 0.632 | 1.628 | 1,268.28 | 0.115 |
| mechanism | shared evaporation | Fixed dual | 0.32695 | 0.629 | 1.639 | 1,272.65 | 0.110 |
| memory | single | Matched single | 0.32757 | 0.633 | 1.619 | 1,261.59 | 0.111 |
| representation | gat | PPO–GAT dual | 0.33027 | 0.644 | 1.587 | 1,287.91 | 0.130 |
| representation | neighbors | PPO dual, neighbor | 0.32778 | 0.634 | 1.615 | 1,270.82 | 0.137 |
| representation | no gat | PPO dual, zero | 0.32624 | 0.630 | 1.625 | 1,267.01 | 0.120 |

![Figure 15. Paired statistics and controlled component interventions](figures/main/15_15_statistics_ablation.png)

**Figure 15.** Paired statistics and controlled component interventions. Paired objective differences retain their recorded effect sizes, multiplicity-adjusted p-values and confidence intervals. Ablation markers summarize case means and descriptive case-bootstrap intervals. The comparisons are conditional on the simulated benchmark library.

### K. Source ablation

RQ6 evaluates the SPI fusion pathway by renormalizing surviving source weights. The fixed-task experiment holds both the task landscape and full-source reporting criterion constant and varies the signal guiding routing. The full-source mean was 0.37617. With no SAR it was 0.30829 and with AIS only it was 0.30675. Omitting AIS yielded 0.38183. Omitting encounters yielded 0.37625. Regenerating tasks changes the available candidate set and therefore the pipeline question. Full-source inputs yielded 30.5 tasks and nine reachable on average, while AIS-only yielded 29.5 and 8.5 reachable. Table XVI separates the two protocols. Predictive priors and information rewards remain fixed, so the contrasts quantify sensitivity of the SPI fusion pathway.

**Table XVI. Source recombination with fixed and regenerated candidate tasks**

| Source mix | Tasks | Reachable | Spi mean | Spi at least 030 | Priority rank correlation | Fixed J | Fixed priority | Fixed info. | Fixed km | New-task J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ais only | 29.500 | 8.500 | 0.020 | 3 | 0.705 | 0.30675 | 0.559 | 1.769 | 1,038.46 | 0.04176 |
| full | 30.500 | 9 | 0.031 | 6 | 1 | 0.37617 | 0.691 | 1.718 | 981.47 | 0.09437 |
| without ais | 29.500 | 9 | 0.038 | 18.500 | 0.660 | 0.38183 | 0.707 | 1.654 | 984.58 | 0.18416 |
| without encounters | 30.500 | 9 | 0.037 | 13.500 | 0.999 | 0.37625 | 0.693 | 1.726 | 1,001.09 | 0.10982 |
| without sar | 29.500 | 8.500 | 0.015 | 3 | 0.705 | 0.30829 | 0.569 | 1.768 | 1,051.62 | 0.03987 |

### L. Hyperparameter sensitivity

The archived sweeps vary ant count and construction parameters at matched calls, candidate cap and clustering radius, priority ratio, and objective weighting. The matched sensitivity means were 0.37662, 0.37617 and 0.38291 for 2, 4 and 8 ants in the archived settings. Changing the heuristic exponent from 1 to 2 or 3 yielded 0.36977, 0.37617 and 0.37634. These local changes come from shared diagnostic cases and represent paired diagnostic perturbations. Table XVII, Supplementary Table S-II and Supplementary Fig. S4 show how changed settings affect task availability and route reward. The construction cap can limit sensitivity to the information threshold if many cells pass it, but removing the cap can change DBSCAN connectivity and create large groups. Consequently a setting that improves reward on one benchmark can change what task selection means elsewhere. Supplementary results broaden the tested perturbations and retain the primary parameters as the reporting reference.

**Table XVII. Selected task generation and search sensitivities**

| Study | Factor | Level | Tasks | Reachable | Objective | Priority | Info. (nats) | Time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACO | ants | 2 | — | — | 0.37662 | 0.698 | 1.675 | 0.077 |
| ACO | beta | 1 | — | — | 0.36977 | 0.691 | 1.621 | 0.102 |
| ACO | deposit scale | 0.650 | — | — | 0.38042 | 0.713 | 1.602 | 0.093 |
| ACO | information evaporation | 0.080 | — | — | 0.37421 | 0.687 | 1.710 | 0.093 |
| ACO | mixing | 0.300 | — | — | 0.37370 | 0.693 | 1.645 | 0.085 |
| ACO | priority evaporation | 0.080 | — | — | 0.38163 | 0.707 | 1.654 | 0.094 |
| task generation | eps km | 60 | 32.500 | 9 | 0.06713 | 0.204 | 0.890 | 0.058 |
| task generation | gain threshold | 0.030 | 30.500 | 9 | 0.09437 | 0.244 | 0.890 | 0.052 |
| task generation | information candidate limit | 15 | 17 | 4 | 0.12738 | 0.284 | 0.740 | 0.067 |
| task generation | min samples | 2 | 26.500 | 7.500 | 0.11283 | 0.279 | 1.243 | 0.068 |
| task generation | observation radius km | 50 | 30.500 | 9 | 0.06940 | 0.185 | 0.245 | 0.067 |
| task generation | priority threshold | 0.220 | 30 | 9.500 | 0.14972 | 0.331 | 1.164 | 0.071 |

### M. Scalability and resource sensitivity

Figure 16, Table XVIII and Supplementary Fig. S1 summarize the principal sweeps and reached complexity bands. Increasing candidate count enlarges the move set and potential overlap simultaneously. Varying vessel hours, hard versus soft deadlines, information noise and structured missingness affects both obtainable reward and route opportunities. The 72-task stress cohort uses more calls and fewer seeds, giving a stress test under a known evaluation scale. Their runtime estimates are conditional on the larger budget. For PPO–GAT the mean time was 0.128 s on 22-task cases, 0.227 s on 42-task cases, and 0.913 s on 72-task stress cases under its larger budget. The loss of exact certification for the 42-task instance at three seconds underscores the different evidence offered by exact bounds and convenient feasible routes.

![Figure 16. Reachable-task scalability and sensitivity](figures/main/16_16_robustness_scalability.png)

**Figure 16.** Reachable-task scalability and sensitivity. Objective and runtime summarize seed averages for each benchmark by the effective reachable-task count. Remaining panels show the saved sensitivity treatments for the fleet and surveillance evidence. The sensitivity records identify scenario settings and unit scales.

**Table XVIII. Scalability and fleet resource sensitivity**

| Category | Method | Tasks | Reachable | Vessels | Tightness | Priority ratio | Objective | Time (s) | On time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| large | PPO–GAT dual | 42 | 42 | 3 | 5.129 | 0.417 | 0.22751 | 0.227 | 0.143 |
| large | Matched single | 42 | 42 | 3 | 5.129 | 0.417 | 0.22803 | 0.185 | 0.143 |
| large | Tuned dual | 42 | 42 | 3 | 5.129 | 0.417 | 0.22820 | 0.200 | 0.142 |
| medium | PPO–GAT dual | 22 | 22 | 2 | 3.856 | 0.318 | 0.37791 | 0.128 | 0.496 |
| medium | Matched single | 22 | 22 | 2 | 3.856 | 0.318 | 0.37758 | 0.109 | 0.471 |
| medium | Tuned dual | 22 | 22 | 2 | 3.856 | 0.318 | 0.37656 | 0.114 | 0.482 |
| small | PPO–GAT dual | 8 | 8 | 1 | 3.226 | 0.188 | 0.37834 | 0.139 | 0.500 |
| small | Matched single | 8 | 8 | 1 | 3.226 | 0.188 | 0.37834 | 0.057 | 0.500 |
| small | Tuned dual | 8 | 8 | 1 | 3.226 | 0.188 | 0.37834 | 0.065 | 0.500 |
| stress | PPO–GAT dual | 72 | 72 | 4 | 9.413 | 0.389 | 0.22216 | 0.913 | 0.076 |
| stress | Matched single | 72 | 72 | 4 | 9.413 | 0.389 | 0.22120 | 0.554 | 0.100 |
| stress | Tuned dual | 72 | 72 | 4 | 9.413 | 0.389 | 0.22198 | 0.714 | 0.065 |

### N. Dynamic case study

RQ5 asks whether objective gains arise when an executed plan is revised rather than replaced wholesale. Figure 17 shows the December emerging-priority mission with seed 710. The panels show the initial plan on causal SPI, the revised suffix on the initial information layer with event cells, and the executed routes with simulated variance reductions. The same starting assignment can stay feasible but omit cells whose modeled opportunity rises after a shock. Replanning from current vessel locations permits reassignment of pending tasks while maintaining previous services and deducting consumed hours. Forced feasibility handling protects return after a resource change. A time-triggered update can help under multiple sequential disturbances even when a particular event trigger is weak. In the shown mission, the epoch-1 event raised priority over five cells. Static, periodic and adaptive objectives were 0.01261, 0.03821 and 0.04222. Periodic and adaptive both acquired 1.46351 modeled nats and traveled 1,096.49 km. Adaptive replanned once and periodic twice. Their deadline compliance was 25.0% and 37.5%, compared with 50.0% for static. The replanning charge explains 0.004 of the approximately 0.00401 adaptive–periodic difference in this case. Under stable conditions, keeping the original suffix can avoid an unnecessary charge.

![Figure 17. Mission route changes after a scenario event](figures/main/17_17_dynamic_replanning_map.png)

**Figure 17.** Mission route changes after a scenario event. The sequence presents recorded initial and later plans plus executed route segments. Dashed lines are planned, solid lines are executed and squares show revealed cells in the final panel. The left background is causal SPI, and the middle background is initial modeled information gain. The simulation records specify the event, observation and posterior updates.

### O. Dynamic aggregate comparison

Figure 18 and Table XIX summarize the 108 missions in the matched strategy cohort. Supplementary Table S-III supplies event and optimizer detail. Mean objective was 0.01192 for static, 0.02126 for periodic and 0.02822 for adaptive. Adaptive exceeded static by 0.01630, with a 95% scenario interval [0.00739,0.02553] and Holm-adjusted p=.00781. The adaptive–periodic difference was 0.00696 ([0.00473,0.00919], adjusted p=.00293). Average modeled information rose from 0.833 to 1.458 and 1.488 nats, respectively. The relative increases were approximately 137% over static and 33% over periodic, with the percentages sensitive to the small static denominator. Adaptive required 37 replans versus 67 periodic replans across 36 missions each, and achieved deadline compliance of 38.1% versus 42.5% for periodic and 47.8% for static. Coverage and information could compensate for missed deadlines in this weighted objective. The observed deadline differences describe the returned plans, and the aggregate comparison does not isolate a single route-level cause. The mission objective favored the adaptive trade-off given its reward and penalty coefficients, while deadlines favor a different policy ranking. Stable scenarios tied adaptive and static. Sequential changes favored periodic, and vessel withdrawal modestly favored static. The separate optimizer cohort evaluates alternative searches under the same adaptive rule. Mean mission runtime was 0.084 s for static, 0.157 s for periodic and 0.151 s for adaptive. Total replan time divided by number of replans was 0.042 s for periodic and 0.068 s for adaptive.

![Figure 18. Cumulative surveillance and dynamic strategy outcomes](figures/main/18_18_dynamic_mission_performance.png)

**Figure 18.** Cumulative surveillance and dynamic strategy outcomes. The trajectory panel shows mean cumulative mission reward and descriptive seed variation for one illustrated event. Endpoint panels compare scenario means and standard deviations for mission reward, information, variance reduction, deadline compliance and replanning latency. Initial optimization time is excluded from replanning latency.

**Table XIX. Aggregate comparison of matched simulated mission strategies**

| Strategy | Missions | Mission J | Priority | Info. (nats) | Dist. (km) | Replans | On time | Viol. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Static | 36 | 0.01192 | 0.123 | 0.833 | 479.27 | 0 | 0.478 | 0 |
| Periodic | 36 | 0.02126 | 0.158 | 1.458 | 717.79 | 67 | 0.425 | 0 |
| Adaptive | 36 | 0.02822 | 0.163 | 1.488 | 715.63 | 37 | 0.381 | 0 |

### P. Consolidated findings

In Phase 2, the original fleet configuration yielded four certified December references and ties between aligned static methods, motivating the larger Phase 3 cases. Its simulated event library yielded a small periodic lead in mean objective over adaptive replanning, so the Phase 3 ranking should be read in context. The surveillance formulation produces feasible fleet allocations for overlapping, optional services and admits exact checks on tractable cases. The tests support feasibility for the evaluated operational constraints and sensitivity of the common objective to replanning timing. Evidence for a static advantage of dual memory, PPO control or GAT remains inconclusive on the two-month test. The native-to-aligned comparisons provide stronger descriptive differences than changing the controller or trail representation within the aligned family. The reveal experiment separates expected entropy reduction from measured proxy error, while the closed-loop experiment shows the greatest consistent differences when the timing of replans changes. These conclusions apply to the 2022 archived evidence, the held-out month structure and the simulated observation rules.

## IX. MARIS Decision-Support Platform

The Maritime Adaptive Reconnaissance and Intelligence System (MARIS) connects the evidence maps, routing evaluator and mission simulator in a local web application. A React frontend uses a FastAPI service to query saved surveillance layers and experiment outputs, configure fleets and planner settings, and run interactive planning jobs. The mission overview in Fig. 19 displays the study area and planning summary. The maritime intelligence module supports comparisons of SPI, source and uncertainty information at the same location. The mission planner in Fig. 20 exposes route geometry, outcomes and configured constraints. Archived pheromone matrices, search metrics and PPO controller diagnostics provide context for interpreting the routes. Research analytics links figures and quantitative summaries to preserved results. The reports view exposes archived chart downloads and study summary material.

![Figure 19. MARIS mission overview](figures/main/19_maris_overview.png)

**Figure 19.** MARIS mission overview. The archived interface displays the study extent, a mapped mission and its planning summary.

![Figure 20. MARIS mission planner](figures/main/20_maris_planner.png)

**Figure 20.** MARIS mission planner. An archived map and route summary show the configured fleet and feasible planner output.

The dynamic simulator in Fig. 21 displays events, implemented feasibility handling, executed services and posterior metrics. At an interactive event boundary the service can replay deterministically and verify that the earlier route prefix survives replanning. Research runs, checks and interactive jobs use the same planning definitions. The project audit records 62 passing Python tests, four passing frontend unit tests, and a local Edge integration check covering optimization, replay, event branching and PDF download. The interface operates on archived data and simulated missions.

![Figure 21. MARIS dynamic simulator](figures/main/21_maris_simulation.png)

**Figure 21.** MARIS dynamic simulator. An archived replay shows event status, route progress and realized mission metrics.

## X. Limitations and Future Work

The data cover a single region and one historical year, with two independent historical test blocks. Neither static superiority among matched methods nor geographical generalization is established. Signal weights, deadlines, footprints and observation noise encode planning assumptions, and performance can change when their operational meaning changes. Physical coverage and export delivery timing are unavailable, and there are no independent illegal-fishing event labels. Publishing activity and uncertainty alongside record support prevents numerical zeros from acquiring evidentiary meaning the sources cannot sustain.

Gaussian marginal priors, independent residuals and additive cellwise information provide tractability, but they omit spatial dependence between observations and heterogeneous detection odds. Posterior variance reduction reflects the chosen observation model. Empirical proxy error does not always improve in the same order. Dependencies could be considered with calibrated sensor transfer and a correlated information objective. Multiple years and regions are needed to assess tuning stability and policy generalization. Exposure-aware SAR archives and patrol observations would allow calibration against actual detections and the information returned by services.

The water graph removes coarse land intersections and models time, services and return reserve. It omits detailed navigational hazards, sea state, communications, fuel and vessel interaction. Mission results describe simulated effects conditional on the event library and common objective. Field validation would require navigational constraints and verified vessel, weather and jurisdictional inputs, as well as prospective assessment of operator decisions and actual outcomes. Exact solves at more task counts and stronger bounds would clarify the quality gap under larger workloads.

## XI. Conclusion

A causal multi-source evidence pipeline, explicit spatial footprints and a common fleet evaluator make surveillance priority, modeled information and voyage costs jointly inspectable. Four exact certificates verified the routing formulation on small and medium cases, and 1,704 static evaluations found substantial descriptive gains over native traditional and APB objectives, with much smaller differences among aligned methods. Matched static comparisons leave the incremental benefits of independent trails, PPO and GAT unresolved. Within the 153-mission simulated evaluation, event-triggered replanning increased the principal cohort’s mean mission objective relative to static and periodic planning and reduced replanning relative to periodic. Deadline compliance moved in the opposite direction. The MARIS prototype presents these trade-offs alongside the evidence, plans and simulated execution required to interpret them.

## Data and Code Availability

Global Fishing Watch and Natural Earth provide source documentation [15]–[18]. The supplied project archive contains benchmark manifests, saved model and controller metadata, per-run outcomes, executable workflow and figure sources. [AUTHOR INPUT REQUIRED — confirm archival destination, persistent identifier, versions, licensing and access conditions before submission.]

## Acknowledgment

[AUTHOR INPUT REQUIRED — confirm acknowledgment text, if applicable.]

## References

[1] Food and Agriculture Organization of the United Nations, International Plan of Action to Prevent, Deter and Eliminate Illegal, Unreported and Unregulated Fishing. Rome, Italy: FAO, 2001.

[2] D. A. Kroodsma et al., “Tracking the global footprint of fisheries,” Science, vol. 359, no. 6378, pp. 904–908, 2018, doi: 10.1126/science.aao5646.

[3] F. S. Paolo et al., “Satellite mapping reveals extensive industrial activity at sea,” Nature, vol. 625, pp. 85–91, 2024, doi: 10.1038/s41586-023-06825-8.

[4] S. Hu, Q. Zhang, Y. Wang, and X. Wang, “A risk-driven maritime patrol route optimization framework for IUU fishing surveillance using multi-source AIS and SAR data fusion,” J. Mar. Sci. Eng., vol. 14, no. 10, Art. no. 878, 2026, doi: 10.3390/jmse14100878.

[5] P. Vansteenwegen, W. Souffriau, and D. Van Oudheusden, “The orienteering problem: A survey,” Eur. J. Oper. Res., vol. 209, no. 1, pp. 1–10, 2011, doi: 10.1016/j.ejor.2010.03.045.

[6] M. Dorigo, V. Maniezzo, and A. Colorni, “Ant system: Optimization by a colony of cooperating agents,” IEEE Trans. Syst., Man, Cybern. B, Cybern., vol. 26, no. 1, pp. 29–41, 1996, doi: 10.1109/3477.484436.

[7] M. Dorigo and L. M. Gambardella, “Ant colony system: A cooperative learning approach to the traveling salesman problem,” IEEE Trans. Evol. Comput., vol. 1, no. 1, pp. 53–66, 1997, doi: 10.1109/4235.585892.

[8] W. Kool, H. van Hoof, and M. Welling, “Attention, learn to solve routing problems!” in Proc. Int. Conf. Learn. Represent. (ICLR), 2019.

[9] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, “Proximal policy optimization algorithms,” arXiv:1707.06347, 2017.

[10] T. N. Kipf and M. Welling, “Semi-supervised classification with graph convolutional networks,” in Proc. Int. Conf. Learn. Represent. (ICLR), 2017.

[11] S. Brody, U. Alon, and E. Yahav, “How attentive are graph attention networks?” in Proc. Int. Conf. Learn. Represent. (ICLR), 2022.

[12] Y. Gal and Z. Ghahramani, “Dropout as a Bayesian approximation: Representing model uncertainty in deep learning,” in Proc. 33rd Int. Conf. Mach. Learn. (ICML), 2016, pp. 1050–1059.

[13] A. Krause, A. Singh, and C. Guestrin, “Near-optimal sensor placements in Gaussian processes: Theory, efficient algorithms and empirical studies,” J. Mach. Learn. Res., vol. 9, pp. 235–284, 2008.

[14] V. Pillac, M. Gendreau, C. Guéret, and A. L. Medaglia, “A review of dynamic vehicle routing problems,” Eur. J. Oper. Res., vol. 225, no. 1, pp. 1–11, 2013, doi: 10.1016/j.ejor.2012.08.015.

[15] Natural Earth, “1:10m physical vectors: Land.” [Online]. Available: https://www.naturalearthdata.com/downloads/10m-physical-vectors/

[16] Global Fishing Watch, “Downloadable fishing effort data.” [Online]. Available: https://globalfishingwatch.org/dataset-and-code-fishing-activity/

[17] Global Fishing Watch, “Vessel detections dataset from Sentinel-1 SAR,” May 2024. [Online]. Available: https://globalfishingwatch.org/platform-update/2024-may-data-download-portal-new-dataset-released-featuring-vessel-detections-from-sentinel-1-sar/

[18] Global Fishing Watch, “Data caveats.” [Online]. Available: https://api-doc.globalfishingwatch.org/our-apis/documentation/docs/v3/general-api-doc/data-caveats

[19] M. Ester, H.-P. Kriegel, J. Sander, and X. Xu, “A density-based algorithm for discovering clusters in large spatial databases with noise,” in Proc. 2nd Int. Conf. Knowl. Discov. Data Min. (KDD), 1996, pp. 226–231.

[20] SciPy Developers, “scipy.optimize.milp,” SciPy Manual. [Online]. Available: https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html

[21] A. Raffin, A. Hill, A. Gleave, A. Kanervisto, M. Ernestus, and N. Dormann, “Stable-Baselines3: Reliable reinforcement learning implementations,” J. Mach. Learn. Res., vol. 22, no. 268, pp. 1–8, 2021.
