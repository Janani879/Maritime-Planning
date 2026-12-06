# Final methodology

## Design and implementation correspondence

The project examines information-aware fleet routing on an Arabian Sea grid using 2022 AIS apparent fishing effort, Sentinel-1 SAR detections and vessel encounters. Phase 1 estimated maritime surveillance priority and observational uncertainty. Phase 2 formulated shared route constraints and additive union rewards. Phase 3 froze new data-backed benchmark instances, refined pheromone credit, trained matched controllers, and evaluated the resulting operators. The original Phase 1 and Phase 2 objective results are retained.

The detailed spatial equations (1–19), fleet MILP (20–24) and Gaussian observation update (32) are in [METHODOLOGY.md](METHODOLOGY.md). The four executable-method pseudocodes are in [ALGORITHMS.md](ALGORITHMS.md).

## Spatial evidence and task footprints

The half-open 8–22° N and 65–76° E domain has 616 half-degree cells, 505 marine by center. Counts follow UTC months and the existing deduplication rules. The preserved descriptive annual index uses monthly-normalized AIS, SAR and encounter components with weights 0.40, 0.40 and 0.20. Decision-time SPI uses historical normalization only. Unmatched SAR counts, Gaussian smoothing and marine-boundary handling follow the archived Phase 1 procedures. Availability flags distinguish absent records from supported zero values. Physical sensor coverage remains unknown.

In the causal exports, GATv2 encodes spatial neighbors and reconstructs masked source features. MC dropout and validation residual variance inform the Gaussian activity prior, separately from the observational uncertainty index. Let the relevant scalar latent activity have mean \(\mu_c\) and variance \(v_c\) and patrol observation noise be \(r_c>0\). Its model-based information acquisition is \(I_c=\frac12\log(1+v_c/r_c)\) nats. Candidate priority and information cells are screened, grouped using Haversine DBSCAN, merged on overlap, and represented by medoids with specified marine footprints. SAR classification, coverage and latent activity do not supply confirmed illegal-fishing labels.

Benchmark cases preserve the Phase 1 footprint when importing a task. Additional task centers come from reachable marine cells ranked on their saved priority and information evidence. Their footprints use the same 75 km Haversine radius. Offshore staging, task service times, urgency and simulated fleet capacity vary by a fixed seed, assigned before evaluation. The simulated high-priority threshold for expansion uses the reachable-cell 88th percentile clipped to [.03,.30], retaining existing priority labels. Only individually reachable tasks are admitted; jointly feasible combinations remain constrained by endurance, deadlines, assignment and spatial competition. The manifest stores all task tuples, vessel settings and time splits. [Benchmark generator](maritime_surveillance/phase3_benchmarks.py)

A supplementary source ablation recombines the saved normalized channels with the omitted source's weight set to zero and surviving weights rescaled to one. It holds the saved information prior and uncertainty fixed. This identifies sensitivity to the deterministic SPI fusion pathway. It cannot identify how retraining the spatial model under a missing sensor stream would change the prior. Downstream comparisons include both regenerated tasks and a fixed task landscape evaluated with the full source reference.

## Shared objective and feasibility

For cell footprint \(S_i\) and a plan \(\pi\), \(z_c=1\) exactly when at least one assigned service covers \(c\), excluding earlier serviced cells from new rewards. Coverage rewards are divided by a scenario's fixed eligible masses. Travel distance is divided by the original fleet endurance-distance budget. For a priority task, the lateness term is one when unvisited, otherwise positive tardiness divided by the declared horizon, with the sum normalized by the number of candidate tasks. A soft deadline remains an objective penalty; a hard deadline constrains service start.

\[
J(\pi)=0.46C_P+0.44C_I-0.10C_D-0.18C_L.
\tag{33}
\]

The MILP and route evaluator enforce one assignment at most, vessel flow and terminal return, travel and service times, permitted arcs, endurance including return reserve, service-start deadlines under hard mode, and unique coverage. Sequence-order constraints eliminate subtours even with coincident positions. One nautical mile is 1.852 km. Dijkstra routing uses Phase 1 marine centers with Natural Earth land-intersecting graph links removed. The water graph approximates navigability on a coarse grid. HiGHS exports the incumbent, upper bound, solver status, endogenous gap, constraints and variables. Optional epsilon constraints require \(\sum_c I_c z_c\ge\epsilon\) while optimizing another scalarized objective. Certified epsilon solutions establish the constrained optimum for each tested threshold. The finite empirical nondominated set covers only evaluated outcomes. [Shared MILP](maritime_surveillance/phase2_exact.py)

## Refined independent pheromone memories

Construction retains the shared marginal coverage rule. If visited tasks span \(U\), a prospective task contributes priority and information summed across \(S_i\setminus U\). At planning iteration \(t\), a feasible transition uses \(\tau^*_{ij}=\lambda_t\tau^P_{ij}+(1-\lambda_t)\tau^I_{ij}\) and the stable-softmax and exploration mixture in Equation (27). Positive approximate net reward filters candidates. An exact budget counts the initial feasible result, ant tours and all local candidates including rejected candidates.

The final trail credit splits overlapping-cell reward evenly among the selected visits that cover it. For selected task set \(A\), \(n_c=\sum_{i\in A}\mathbf1[c\in S_i]\) and \(C^0\) the earlier covered cells:

\[
 g_i^m=\frac{1}{R_m}\sum_{c\in S_i\setminus C^0} \frac{r_c^m}{n_c},
 \qquad \sum_{i\in A}g_i^m=\frac{\sum_{c\in(\cup_{i\in A}S_i)\setminus C^0}r_c^m}{R_m}.
\tag{34}
\]

Here \(m=P,I\), \(r^P=P\), \(r^I=I\), and zero eligible mass yields zero credit. The return edge receives ten percent of mean preceding destination credit. A common single trail uses the fixed objective-weighted mean of both credited reward streams. The dual each selects its own quality elites and a common-objective elite subset. Let \(D^m\ge0\) be the raw quality-weighted average deposit across both elite subsets in the proportions 0.8 and 0.2. The selected normalized deposit is:

\[
 \tau^m \leftarrow \operatorname{clip}_{[.05,4]}
 \left[(1-\rho_m)\tau^m+\rho_m s D^m/\max_{ij}D^m_{ij}\right].
\tag{35}
\]

Zero maximum deposit produces zero deposit. The scale \(s\) was chosen at validation and bounds peak reinforcement relative to evaporation from the initial unit trail. Diagnostics use absolute evaporation/deposit sums, saturation, elite and route diversity, feasible transition entropy, and divergence \(\lVert\tau^P-\tau^I\rVert_2/(\lVert\tau^P\rVert_2+\lVert\tau^I\rVert_2)\). Local search tries 2-opt, relocation, inter-vessel exchange, insertion and removal/replacement under the common evaluator. The aligned APB adaptation retains the priority boost, prefix strategy and evaporation schedule, with common-objective scoring. Native traditional, priority-boosted and APB variants retain their own scores and report the same external evaluation components. [Refined search](maritime_surveillance/phase3_search.py)

## PPO and chronological controls

The 85-feature state includes the Phase 2 evidence/fleet/search features and two contextual scalars for priority–information correlation and footprint overlap. The optional 32-feature block is a causal GAT summary, zero ablation, or four statistics across eight inverse-water-edge-distance neighborhood signals. The same three control outputs map \(a\in[-1,1]^3\) to mixing in [.05,.95] and evaporation in [.02,.50] independently. The actor and critic use two 32-unit layers each. SB3 uses Adam, gamma .97, GAE .95, clipping .20, entropy coefficient .015 and four optimization epochs per 64-step rollout. The reward with block evaluation count \(n\), episode planned count \(N\), average incumbent \(\bar J_{\rm block}\) and block improvement \(\Delta J\) is

\[
 r=.8\Delta J+.15(n/N)\bar J_{\rm block}+.15J_{\rm terminal}\mathbf1_{\rm terminal}-.002(n/N).
\tag{36}
\]

Training restricts cases to February–August and varies search length and initial field spread. The 512- and 2048-transition stages are scored on September–October validation, with selection by mean anytime objective. Evaluation uses November–December and predeclared fixed controls with larger budgets, assessing transfer to that setting. Native algorithms report their returned incumbent and the best common score encountered as distinct trace fields. [Controller](maritime_surveillance/phase3_ppo.py)

## Dynamic evaluation and inference

At an epoch, the engine may update priority, prior variance, service times, deadlines or vessel availability. It executes at most one service leg per vessel, retains its elapsed operating time, and discloses one synthetic Gaussian observation for each newly covered cell. Conjugate updates change the mean and variance and recompute the potential information for unserviced cells. Fixed public reference allowances bound realized rewards for scheduled shocks. A forced or adaptive replan starts from actual executed positions and remaining endurance. The application deterministically replays to an event boundary and validates that the executed prefix is preserved. Comparisons isolate both the replanning strategy and the search optimizer on a controlled subset.

The primary experiment pairs 20 optimization seeds per instance, then averages differences within historical-month blocks. Exact sign flips and Holm adjustment avoid treating repeated seeds as additional historical months. With two historical blocks, a two-sided exact p-value cannot be below .50. Intervals describe the available blocks and have low resolution. The dynamic contrast tests simulated scenario families as conditional experimental units. No simulated comparison establishes an operational effect. Additive information across cells assumes conditional independence.

## Complexity and provenance

At most \(n\) tasks can be selected by one ant. With \(m\) cells, \(K\) vessels, \(A\) ants and \(T\) iterations, dense worst-case marginal construction is \(O(AT(n^2m+Kn))\). Mask and split-credit operations use NumPy arrays. Feasible pheromone storage is dense \(O((n+2K)^2)\) per channel. Local search is bounded by counted objective calls. The sparse MILP uses \(O(Kn^2+m)\) binary or continuous variables with worst-case exponential solution time. Checkpoints and individual run JSON files form restart boundaries. Phase 3 makes no raw data preprocessing or GAT training pass.

