# Arabian Sea Phase 1 methodology

## Scope and notation

\(G\) is the set of marine grid cells, \(i\in G\), \(t\in\{1,\ldots,12\}\) is a completed calendar month in 2022, and \(s\) indexes AIS apparent fishing effort, unmatched SAR detections, and encounters. Decision inputs use the records assigned to the completed month. The supplied historical exports do not establish their original publication dates. \(P\) measures relative surveillance priority and \(U\) measures observational uncertainty. Neither indexes the probability of an illegal fishing event.

## 1. Study geometry and observations

\[
r=\left\lfloor\frac{\mathrm{lat}-8}{0.5}\right\rfloor,\quad
c=\left\lfloor\frac{\mathrm{lon}-65}{0.5}\right\rfloor,\quad
g=22r+c. \tag{1}
\]

Coordinates are geographic degrees north and east, in half-open intervals \([8,22)\) and \([65,76)\). The AIS inputs use 0.1° cell lower-left conventions. SAR and encounter inputs use point coordinates. The pipeline treats these as WGS84-compatible geographic coordinates. The standalone spreadsheets and CSVs carry no CRS declaration. UTC timestamps determine the month. A cell is marine if Natural Earth's 1:10m land geometry does not cover its center. This center rule approximates marine membership for coastal cells. It supplies neither a cell water fraction nor a navigation clearance.

\[
A_i=R^2(\lambda_{\max}-\lambda_{\min})(\sin\phi_{\max}-\sin\phi_{\min}),\quad R=6371.0088\ \mathrm{km}. \tag{2}
\]

Here \(\lambda\) and \(\phi\) are longitude and latitude in radians. \(A_i\) is whole-cell spherical area in km². Activity totals are per-cell quantities. The area column supports area-aware downstream weighting. The nonnegative raw vector \(X_{its}\) contains fishing hours, unmatched detections, and unique encounter events. Encounter identifiers remove a terminal participant suffix \(\mathtt{.1}\) or \(\mathtt{.2}\). Exact duplicate analysis preserves grouping across AIS flag and gear dimensions. Invalid timestamps and coordinates are excluded from analysis. Malformed or missing fishing-hour values are excluded from valid AIS observations.

Implementation begins in `phase1_data.grid_index`, `marine_grid` and `preprocess`. Grid indexing uses finite-bound comparisons before integer conversion. Cell areas use direct sine differences at 0.5° resolution, well above floating-point precision limits.

## 2. Baseline, smoothing and causal SPI

\[
S_{it}^{\rm old}=(K_\sigma*X_{\cdot t,\rm SAR})_i,\qquad
S_{it}=\frac{(K_\sigma*(M X_{\cdot t,\rm SAR}))_i}{(K_\sigma*M)_i}. \tag{3}
\]

\(K_\sigma\) is the legacy separable Gaussian filter truncated at four standard deviations, with zero padding and standard deviation 50 km. At the study midpoint of 15°N its grid-axis standard deviations are \(50/(0.5\times111.2)\) rows and \(50/(0.5\times111.2\cos15^\circ)\) columns. \(M\) is the binary center-based marine mask. \(S\) has units of smoothed detection counts. The normalized convolution corrects edge dilution using only marine-centered data. It approximates coastline and study-edge effects, can still connect marine cells across land, and makes no conservation-of-counts or sensor-exposure claim. The legacy reconstruction filters all cells before applying the marine mask. The implementation protects the denominator at \(10^{-12}\) and uses float64 values. See `phase1_data.reconstruct_spi` and `phase1_features.StudyFeatures.smoothed`.

\[
N(x;a)=\begin{cases}\min(1,\max(0,x/a)),&a>0\\0,&a=0,\end{cases}
\qquad P_{it}=0.4F_{it}+0.4D_{it}+0.2E_{it}. \tag{4}
\]

\((F,D,E)=N((X_{\rm AIS},S,X_{\rm enc});a)\) with channel-specific maxima in source units. These signals and \(P\) are dimensionless on \([0,1]\). Clipping preserves bounded scores and compresses excursions above a fitted maximum. The annual legacy baseline is the mean of 12 monthly SPI maps using Eq. (3)'s legacy branch and each month’s separate marine-cell maxima. Each retrospective descriptive month can be compared to its own peak. The corrected descriptive output uses the marine-edge-corrected branch with monthly scaling.

For the rolling monthly product, \(a_{ts}=\max_{k<t,i} X^\prime_{iks}\), where \(X^\prime\) includes smoothed SAR. January has no fitted scale. Its causal priority is a numerical zero with a false support flag, while the descriptive January map is available separately. Comparative experiments freeze both the SPI-feature maxima and the **raw** source target maxima on January–August. GAT targets use raw normalized source activity, including unsmoothed SAR. Rolling deployments fit their own scales on the historical training months specified in the deployment manifest. All model comparisons use the same fixed scales.

Implementation is in `phase1_data.normalize`, `fit_scales` and `past_scales`, `phase1_features.StudyFeatures.make`, and `phase1_exports.export_spatial`.

## 3. Availability and observation uncertainty

\[
U_A=1-\tfrac13\sum_s m_s,\quad
U_Q=1-q_{\rm SAR},\quad
U_D=\max_{s\in J} N(X_s;a_s)-\min_{s\in J}N(X_s;a_s). \tag{5}
\]

Month and cell subscripts are implicit. \(m_s\in\{0,1\}\) records whether a valid source aggregate is represented by a record at that location and month. \(J\) is the set of visible sources with a fitted normalization scale. \(U_D\) is defined only for \(|J|\ge 2\). Fishing activity, unmatched detections and encounters reflect different phenomena, so their normalized range is a divergence proxy. \(q_{\rm SAR}\) is the arithmetic mean of supported detection presence scores in \([0,1]\). It measures confidence in the detection evidence used for that cell and month. Missing quality remains missing. Matching scores measure different evidence and may exceed one. Fishing scores refer to a vessel-classification estimate. Neither contributes to \(q_{\rm SAR}\).

\[
R_{its}=1-\exp[-(t-\ell_{its})/\tau],\quad
U_R=\tfrac13\sum_s R_{its},\quad
U_{it}=\frac{\sum_{k\in K_{it}}w_k U_{kit}}{\sum_{k\in K_{it}}w_k}. \tag{6}
\]

\(\ell_{its}\) is the most recent month with a visible valid source record through \(t\), \(\tau=2\) months, and \(R=1\) for an unseen source. Source-specific ever-observed flags preserve the distinction between unseen and stale. \(K_{it}\) contains the uncertainty components supported for the location and month. Default weights \((0.40,0.15,0.15,0.30)\) are nonnegative and conditional renormalization yields \(U\in[0,1]\). The index responds to data available in the provided exports. Physical coverage is unknown for all three sources. Valid zero-valued AIS or zero unmatched SAR among classified records can occur. Neither demonstrates zero total activity in a physically surveyed cell. Encounter event listings contain no explicit zero observations. Score weights and recency use a monthly analysis scale and do not estimate a calibrated measurement variance.

See `phase1_features.StudyFeatures.make`, `source_recency` and `aggregate_uncertainty`. The implementation uses `expm1` for small lags and skips undefined terms rather than substituting a penalty for missing quality.

## 4. Hotspot persistence and trend

\[
B_{it}=\mathbf{1}[a_{it}=1,\ P_{it}>0,\ P_{it}\ge\theta_t],\quad
W_{it}=\sum_{k<t}\exp[-\gamma(t-k)]a_{ik},\quad
H_{it}=\frac{\sum_{k<t}\exp[-\gamma(t-k)]a_{ik}B_{ik}}{W_{it}}. \tag{7}
\]

Here \(a_{it}\) is a binary flag for at least one visible source with a fitted scale. \(\gamma=0.35\ \mathrm{month}^{-1}\). \(H\in[0,1]\). The fixed threshold is 0.30. The rolling percentile threshold uses the 90th percentile of earlier supported, past-scaled monthly values with 0.30 as the no-history initial value. In a separate comparison, the training-derived percentile uses fixed January–August preprocessing and is evaluated September–December. The positive-SPI condition excludes zeros even if a threshold is zero. A cell with partial source records has partial priority evidence. A month without support contributes no denominator weight.

\[
T_{it}=P_{it}-\frac{\sum_{k<t}\exp[-\gamma(t-k)]a_{ik}P_{ik}}{W_{it}}. \tag{8}
\]

\(T\in[-1,1]\) when defined. For \(W=0\), the exported persistence sentinel is zero, the history flag is false and trend is missing. For \(a=0\), current trend is missing. Both situations produce insufficient evidence. Under sufficient evidence, active cells with \(H\ge0.5\) are persistent. Other active cells with \(T\ge0.05\) are emerging, with the remainder intermittent. Inactive cells with \(H>0\) and \(T\le-0.05\) are declining, and the rest are inactive. These thresholds classify the 2022 record and support no seasonal inference. The implementation uses a stable recurrence for decayed sums in `phase1_features.temporal_features`.

## 5. Spatial graph and reconstruction

\[
d(i,j)=2R\arcsin\sqrt{\sin^2[(\phi_i-\phi_j)/2]+\cos\phi_i\cos\phi_j\sin^2[(\lambda_i-\lambda_j)/2]}.\tag{9}
\]

Marine cells form \(V\), and the four or eight adjacent grid positions define symmetric, directed edge pairs in \(E\). \(d\) is Haversine distance in km. The GAT edge feature is \(\delta_{ji}=d(i,j)/\max_{(u,v)\in E} d(u,v)\), with zero reserved for layer-generated self-loops. Graph exports omit self-loops. Distance matrix computation uses scikit-learn's Haversine implementation. Distances and connected components are documented by `graph_builder.geographic_graph`. The graph expresses neighborhood structure for inference. A graph edge gives no guarantee of navigability.

For each attention head \(h\), with incoming edges \(j\to i\) and the self-loop included,

\[
e^h_{ji}= (a_h)^\top\mathrm{LeakyReLU}_{0.2}
       (\Theta^h_{\rm dst}x_i+\Theta^h_{\rm src}x_j+\Theta^h_e\delta_{ji}),
\quad
\alpha^h_{ji}=\frac{\exp(e^h_{ji})}{\sum_{k\to i}\exp(e^h_{ki})}. \tag{10}
\]

\[
z_i=\mathrm{ReLU}\left[\mathop{\Vert}_h
 \left(\sum_{j\to i}\alpha^h_{ji}\Theta^h_{\rm src}x_j\right)+b\right],
\qquad \hat{x}_i=\operatorname{sigmoid}[\mathrm{MLP}(z_i)]. \tag{11}
\]

Projection biases are implicit in Eq. (10) as in PyG. Heads concatenate. PyG normalizes attention by receiving node with stable grouped softmax. The two heads each have 16 channels. The decoder has a 16-channel ReLU layer and three outputs in \([0,1]\). Dropout of 0.15 applies to embeddings entering the decoder and the decoder's hidden activation. Exported attention is from deterministic forwards with all available inputs and includes self-loops, which the plot filters. Coefficients express learned mixture weights. They are not causal attribution. GCN uses PyG's self-loop-augmented degree-normalized adjacency and the same decoder. Removal of graph attention retrains a node-wise linear encoder with matching width. See `phase1_models.ReconstructionModel` and the [GATv2 paper](https://arxiv.org/abs/2105.14491) and [PyG implementation](https://github.com/pyg-team/pytorch_geometric/blob/master/torch_geometric/nn/conv/gatv2_conv.py).

\[
L_{\rm rec}=\frac{\sum_{(i,t,s)\in\mathcal M}(\hat{x}_{its}-x_{its})^2}{|\mathcal M|}. \tag{12}
\]

\(\mathcal M\) is the intentional mask over valid originally recorded entries. Masks are applied before normalized source activity, the Gaussian filter, SPI, current quality, disagreements and recency are computed. Strictly previous full-feed monthly priority is used as historical context in an outage simulation. No current source entry can be recovered algebraically from an unmasked SPI input. Validation and test use fixed 20% masks per seed, and training changes masks every epoch. Experiments share masks and targets for all models. Comparison baselines use per-source training means, adjacent visible averaging, and inverse squared distance weighting within 200 km, with training mean fallback when no neighbor is visible. The masked loss rejects empty targets. See `MaskedProtocol`, `masked_loss`, `baseline_prediction` and `observation_mask`.

January–August are training, September–October validation, and November–December testing. Early stopping selects the smallest validation masked MSE. Each missingness rate of 10–50% is tested with random entries, entries ordered by distance from a random observed anchor, or entries removed by randomized source order until the quota is reached. Counts round to whole observations. All ablations retrain. The no-source-mask variant drops direct source masks together with source-specific recency and SAR quality fields that expose source availability. Aggregate observational uncertainty remains available. MAE and RMSE use aligned normalized targets. \(R^2=1-\mathrm{SSE}/\mathrm{SST}\) is omitted for constant held-out targets. Comparative inference timings include the method call and prediction transfer to CPU, and exclude preprocessing. `phase1_experiments.comparative` records results by split, seed, and source as well as pooled entries.

## 6. Predictive variance and expected information

\[
\bar{x}_{its}=K^{-1}\sum_k\hat{x}^{(k)}_{its},\quad
\sigma^2_{{\rm MC},its}=(K-1)^{-1}\sum_k(\hat{x}^{(k)}_{its}-\bar{x}_{its})^2. \tag{13}
\]

MC dropout reactivates only the model dropout modules at inference. \(K\) is 4, 20 or 40 by profile. Per-source residual variance \(b_s\) is the validation mean of squared error of the MC mean minus MC variance, floored at \(10^{-6}\). Where no validation sample exists the assumed fallback is 0.02 in squared normalized activity units. The correlation and interval checks use held-out errors, per-source Spearman rank correlations, quantile summaries, and nominal Gaussian 90% intervals \(\bar{x}\pm1.645\sqrt{\sigma^2_{\rm MC}+b_s}\). Intervals are untruncated and these summaries do not establish calibration. See `phase1_models.MaskedProtocol.mc`, `residual_variance`, and `phase1_experiments.reliability_rows`.

\[
\mu=K^{-1}\sum_k w^\top\hat{x}^{(k)},\qquad
v=\max(10^{-6},\operatorname{Var}_k(w^\top\hat{x}^{(k)})+\sum_s w_s^2 b_s).
\tag{14}
\]

\(Z_{it}\) denotes a continuous proxy for contextual activity, represented by \(w=(0.4,0.4,0.2)\) applied to estimated normalized raw source activities. Its model mean is in normalized activity units. Variance uses squared units. Residual channels are assumed independent, while the joint MC draws retain their covariance. Four parity-based occlusion folds hide each target cell’s local inputs for the deployed contextual estimate while leaving its adjacent cells in the other folds visible. The February model uses January alone with fixed epochs and an assumed residual variance. March–October use chronological rolling fits with the most recent past month for validation. November–December reuse the January–August model selected on September–October. January has no prior. Training uses the first declared seed for exported priors and embeddings. This is a tractable latent-state approximation, distinct from \(P\) and \(U\). See `phase1_exports.deploy`.

\[
Z\sim\mathcal N(\mu,v),\ Y=Z+\epsilon,\ \epsilon\sim\mathcal N(0,r),\ r>0;\quad
v_{\rm post}=\frac{v}{1+v/r},\quad
I=\tfrac12\log(1+v/r). \tag{15}
\]

\[
\mu_{\rm post}=\mu+\frac{v}{v+r}(Y-\mu).\tag{16}
\]

Here \(\epsilon\) is independent of \(Z\), and \(r\) is simulated observation noise in squared normalized units. \(I\ge0\) is Gaussian entropy reduction in nats, equivalently \(\frac12\log(v/v_{\rm post})\). A variance floor of \(10^{-6}\) and `log1p` stabilize the calculations. Noise settings 0.005, 0.02 and 0.08 are scenarios without operational calibration. The gain is expected under this observation model. It gives no direct measure of field intelligence or patrol success. See `phase1_tasks.gaussian_information` and `gaussian_update`.

In the controlled reveal, whole cells with recorded test outcomes are masked, and latent weights are renormalized over the originally valid target channels for each selected cell. A common Gaussian-noise draw per cell augments the withheld proxy truth to create the simulated observation. Each strategy selects from the same finite pool under the same budget. Expected nats and posterior variance reduction are analytical. RMSE change is measured against the withheld outcomes. Priority coverage uses the masked priority available before the reveal. Cell updates use a diagonal model, leaving unvisited cells unchanged. Results are finite-sample simulations conditional on the observed test cells. No ground truth is available for cells missing their original observations. See `phase1_experiments.observation_reveal`.

## 7. Task generation and handoff

\[
C_P=\{i:P_i\ge\theta_P,\ P_i>0\},\qquad
C_I=\{i:I_i\ge\theta_I\}. \tag{17}
\]

Defaults are \(\theta_P=0.30\), \(\theta_I=0.05\) nats, DBSCAN \(\varepsilon=80\) km and minimum cluster size parameter \(m=3\) including the center sample. The information candidate filter retains up to 30 highest-gain eligible cells per month, with ties ordered by cell index. This screening budget sets the number of input candidates before clustering. Sensitivity runs include 15, 60 and an uncapped selection to measure the effect, including when near-uniform gain connects much of the study region. Two precomputed Haversine DBSCAN fits group each candidate set separately. Every noise point becomes its own singleton. Groups sharing a candidate cell are joined transitively. A group is mixed when both sets contributed candidates.

\[
j^\star=\mathop{\arg\min}_{j\in C}\sum_{i\in C}w_i^{\rm med} d(i,j),\qquad
w_i^{\rm med}=P_i\mathbf{1}_{C_P}(i)+\frac{I_i}{\max_{k\in G} I_k}\mathbf{1}_{C_I}(i). \tag{18}
\]

A positive floor protects the monthly gain scaling denominator. Nonnegative medoid weights compare the two dimensionless selection signals without changing priority or information exports. Ties follow row-major cell order. Only a marine candidate can represent its task. \(\overline P_C=\sum_{i\in C}P_i/|C|\) gives mean task intensity and \(\sum_{i\in C}P_i\) gives priority mass. \(\sum_{i\in C}I_i\) is total cluster potential under a conditional independence approximation.

\[
\mathcal F_j=\{i\in G:d(i,j)\le \rho\},\quad
o(i)=\underset{j:i\in\mathcal F_j}{\arg\min}\ d(i,j),\quad
I^{\rm service}_j=\sum_{i:o(i)=j} I_i .\tag{19}
\]

\(\rho=75\) km by default, with an assumed service duration of two hours and deadline 168 hours after the start of the monthly decision window. These are simulation inputs. Rewards are credited once per cell-month using the nearest representative and deterministic ties. Raw overlapping footprints remain available for a later routing model to compute set-union rewards. A visit can serve only the advertised footprint and no assumption of observing the whole cluster is made. Coverage fractions use the credited total cell area divided by marine-center grid area. Task intensity, cluster mass and service mass remain separately exported. See `phase1_tasks.generate_month_tasks` and `load_monthly_tasks`, and `phase1_exports.export_tasks`.

The Gaussian filter, GATv2, DBSCAN and Gaussian conjugacy use established methods. Coverage-aware evidence flags, causal masking and inference, and the way surviving cell-level information estimates become de-duplicated service rewards are project adaptations. Whether these adaptations improve patrol decision quality remains a research hypothesis.

## Phase 2. Dynamic fleet orienteering with overlapping service coverage

### Sets, inputs and conventions

Let \(K\) be the vessel set, \(V\) the optional surveillance task set, \(C\) the marine grid, \(D\) the depot nodes, and \(A_k\) the feasible arcs for vessel \(k\). Each vessel has a virtual start \(o_k\) and terminal \(e_k\). Two virtual nodes may identify the same marine location. At a decision epoch \(t\), the input consists of \(P_c(t)\) and \(I_c(t)\) from the Phase 1 cell tables, \(S_i\subset C\) from rows with \(\mathtt{inside\_footprint}=\mathtt{true}\), and task durations \(q_i\) and service-start deadlines \(b_i\) in hours. All objectives use the scenario's declared weights. Independent cell rewards approximate marginal entropy reductions additively. Overlapping footprints are credited by their union throughout the fleet, regardless of the Phase 1 static reward owner.

Marine center arcs are retained only when their line segments avoid Natural Earth 1:10m land geometry. Dijkstra paths on the remaining edges provide water-network distances \(d_{ij}\), in km, between graph nodes. Unreachable pairs contribute no feasible arcs. Graph distances, coordinates, filtered edge counts and predecessor paths are available through \(\mathtt{phase2\_problem.WaterGraph}\). These are simulated routes at the grid's spatial resolution. Speeds \(s_k\) use \(1.852\) km/h per knot. Every available vessel has current source, start clock \(t_k\), terminal and active travel/service endurance \(T_k\). The fleet must account for a direct return from its current location even if its new task list is empty. Waiting at decision boundaries advances the shared clock and does not consume the modeled active endurance.

### Common objective and benchmark formulation

Let \(\mathcal E=\cup_{i\in V} S_i\) be the fixed eligible reward universe for a scenario. \(C^0\) holds its already covered cells. Let \(x_{ijk}\), \(y_{ik}\) and \(z_c\) be binary arc, assignment and newly covered cell decisions. Let \(a_{ik}\ge0\) be service start relative to \(t_k\), \(u_{ik}\) be the sequence rank, and \(\ell_{ik}\ge0\) be visited hours late. Define \(R_P=\sum_{c\in\mathcal E}P_c\), \(R_I=\sum_{c\in\mathcal E}I_c\), \(R_D=\sum_k T_k s_k\) for the initial static scenario. Use zero for ratios with denominator at most \(10^{-8}\).

\[
 C_P=\frac{\sum_{c\in\mathcal E\setminus C^0}P_c z_c}{R_P},\quad
 C_I=\frac{\sum_{c\in\mathcal E\setminus C^0}I_c z_c}{R_I},\quad
 D_{\rm total}=\sum_{k,ij}d_{ij}x_{ijk},\quad C_D=D_{\rm total}/R_D. \tag{20}
\]
\[
 L_i=\begin{cases}1 & \text{high priority and unvisited}\\
 \max(0,t_k+a_{ik}-b_i)/H & \text{high priority and visited by }k\\
 0 &\text{other tasks},\end{cases}
 \quad C_L=\frac{\sum_i L_i}{\max(1,|V|)},\qquad
 J=w_PC_P+w_IC_I-w_DC_D-w_LC_L .\tag{21}
\]

\(H=\max(1,\max_k(t_k+T_k))\) in a static scenario and uses a fixed conservative horizon for dynamic runs. Completed tasks use their recorded service-start times in \(L_i\). The default weights \((w_P,w_I,w_D,w_L)=(.46,.44,.10,.18)\) apply across methods. High-priority tasks derive from the Phase 1 priority or mixed category. Their scenario deadline is the smaller of the supplied value and 20 hours by default. Hard mode restricts service starts to the deadline for all feasible assignments. A missed high-priority task still incurs the optional-task penalty in either mode. Deadline compliance is on-time visits divided by the total high-priority task count. Unvisited high-priority tasks contribute zero to compliance.

Routing constraints use the following flow, temporal and coverage conditions. Arc and assignment variables are omitted when known infeasible and completed tasks are excluded from reassignment.

\[
 \sum_k y_{ik}\le 1,\quad \sum_j x_{o_kjk}=\sum_i x_{ie_kk}=1,\quad
 \sum_j x_{ijk}=\sum_h x_{hik}=y_{ik},\quad
 \sum_{ij}(d_{ij}/s_k)x_{ijk}+\sum_i q_i y_{ik}\le T_k .\tag{22}
\]
\[
 a_{ik} \in [\underline a_{ik}y_{ik},\,\overline a_{ik}y_{ik}],\quad
 a_{jk}\ge a_{ik}+q_i+d_{ij}/s_k-M_{ijk}(1-x_{ijk}),\quad
 u_{jk}\ge u_{ik}+1-(|V|+1)(1-x_{ijk}).\tag{23}
\]
\[
 \ell_{ik}\ge a_{ik}+(t_k-b_i)y_{ik},\quad
 z_c\le\sum_{i,k:c\in S_i}y_{ik},\quad z_c\ge y_{ik}\ \ \forall i,k:c\in S_i .\tag{24}
\]

In Eq. (23), \(\underline a_{ik}=d_{o_k i}/s_k\), \(\overline a_{ik}=T_k-q_i-d_{ie_k}/s_k\), tightened by \(b_i-t_k\) in hard mode, and \(M_{ijk}=\overline a_{ik}+q_i+d_{ij}/s_k\). The shortest-path metric makes the direct bounds valid. The rank constraints eliminate subtours even when two tasks share a location and duration is zero. The endurance inequality closes the route at the designated terminal within budget. In the MILP, \(L_i=1-\sum_k y_{ik}+\sum_k\ell_{ik}/H\) for optional high-priority tasks. The constant part of this term plus completed lateness is accounted for in both the incumbent and bound reported by HiGHS. The decoder computes wait-free service starts and validates the returned routes. A relative heuristic gap is \(100(J^\star-J_{\rm heuristic})/|J^\star|\) for a proven nonzero reference. An uncertified difference uses the separate incumbent-comparison field. [SciPy HiGHS interface](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html)

The ordered route representation in \(\mathtt{phase2\_problem.evaluate}\) enforces Eq. (22) by tracking physical continuity, endpoints, elapsed travel hours, services and unique assignments. It checks deadlines and finite travel arcs and computes cell coverage by union. Infeasible routes receive an invalid objective and are never used for reinforcement. \(\mathtt{phase2\_exact.solve\_exact}\) supplies the same objective through a sparse arc-based MILP. \(\mathtt{phase2\_exact.exhaustive}\) checks small certified cases independently.

### Coverage-aware ant search

For the whole fleet of one ant, \(U\) starts as \(C^0\), and for each task visited,
\[
 \Delta P_j=\sum_{c\in S_j\setminus U}P_c,\quad
 \Delta I_j=\sum_{c\in S_j\setminus U}I_c,\quad
 U\leftarrow U\cup S_j. \tag{25}
\]

Let \(B=T_k-\text{elapsed active time}\), \(a_j=t_k+\text{elapsed active time}+d_{ij}/s_k\), \(\delta_{ij}=\max(0,d_{ij}+d_{je_k}-d_{ie_k})\), \(h_j\) be the high-priority indicator, and \(D(x)=\max(x,10^{-8})\). Define urgency \(U_j=h_j/(1+\max(0,b_j-a_j)/6)\) and the normalized avoided penalty \(L_j^+=w_Lh_j\max(0,1-\max(0,a_j-b_j)/H)/\max(1,|V|)\). The dual and common single-pheromone heuristic is
\[
 \eta_{ij}=\frac{.001+w_P\Delta P_j/D(R_P)+w_I\Delta I_j/D(R_I)+L_j^+ +.015 U_j}
 {.03+(\delta_{ij}/s_k+q_j)/D(B)+.12d_{je_k}/(s_kD(B))+.10d_{ij}/(s_kD(B))}. \tag{26}
\]
A move requires sufficient remaining travel and service time through the terminal, a permitted deadline, and a positive approximate net surplus given by the numerator without the numerical and urgency bonuses, less \(w_D\delta_{ij}/D(R_D)\). The selected ant route terminates when no candidate passes these gates. The solver includes the feasible direct-return plan so it can retain an empty task list when superior under its ranking criterion.

\[
 \tau^\star_{ij}=\lambda\tau^P_{ij}+(1-\lambda)\tau^I_{ij},\quad
 p_{ij}=(1-\epsilon)\operatorname{softmax}_{j\in F}(\alpha\log\tau^\star_{ij}+\beta\log\eta_{ij})
                   +\epsilon/|F|.\tag{27}
\]
Defaults are \(\alpha=1,\beta=2,\epsilon=.08\). The stable log computation subtracts the largest logit. All probabilities apply to feasible options. Rules for single pheromone substitute one trail in Eq. (27). Traditional ACO uses the reciprocal of Eq. (26)'s resource denominator and ranks by serviced fraction minus \(.25 C_D\). The priority methods use \((.002+\Delta P/R_P+.04 U_j)\) divided by that denominator. Priority-boosted and adapted APB multiply that score by \(1+2h_j\). Greedy picks its highest-ranked feasible candidate. Greedy and priority-boosted rank solutions by \(C_P-.10 C_D-.25 C_L\). Adapted APB ranks by \(C_P-.20 C_D-C_L\) for optional fleet service. It divides the same ant budget between single-phase ants and ants preferring a prefix of feasible high-priority tasks and their three water-distance nearest task neighbors while a high-priority option remains. It uses the reference schedule \(\rho(t)=\max(.05,.15\sqrt{1-t/T})\). This retains the published construction mechanisms within this problem's common service, endurance and coverage constraints. [Hu et al.](https://www.mdpi.com/2077-1312/14/10/878)

For \(m\in\{P,I\}\), define \(Q_m(\pi)=\operatorname{clip}_{[0,1]}(C_m/(1+.6C_D+.8C_L))\). At a visited task, \(g_m(i,j,\pi)\) is its normalized marginal coverage reward from Eq. (25) in deterministic vessel-index and route order. The return edge receives 10% of that vessel's mean destination credit. An empty relocation leg receives zero reinforcement. With separate quality-sorted elites \(E_m\), common-\(J\) elites \(E_J\), deposit scale \(Q=1.2\) and common weight \(\gamma=.2\),
\[
 \Delta\tau^m_{ij}=Q\left[(1-\gamma)\frac{\sum_{\pi\in E_m}Q_m(\pi)g_m(i,j,\pi)}{|E_m|}
                +\gamma\frac{\sum_{\pi\in E_J}Q_m(\pi)g_m(i,j,\pi)}{|E_J|}\right],
 \quad \tau^m_{ij}\leftarrow\operatorname{clip}_{[.05,4]}((1-\rho_m)\tau^m_{ij}+\Delta\tau^m_{ij}).\tag{28}
\]
All feasible trails begin at one. Off-graph entries remain zero. Every five stagnant iterations by default, feasible trails undergo the bounded blend \(\tau\leftarrow .65\tau+.35\). Optional early stop uses a separate stagnation limit. The common single-pheromone baseline uses the mean of the priority and information signals as its trail quality and edge credit. Other single methods use their native fitness and credit conventions as implemented in \(\mathtt{Search.\_quality}\) and \(\mathtt{\_credit}\). The fixed dual default uses \((\lambda,\rho_P,\rho_I)=(.55,.18,.20)\). The rule controller uses remaining priority and information mass fractions \(p_r,i_r\), mean observational uncertainty \(\bar U\) among remaining cells, fraction \(r_c\) of unreachable-by-resource budget already removed (one minus capped current-to-reference endurance distance), and normalized stagnation \(s\):
\[
 \lambda=\operatorname{clip}_{[.05,.95]}(.55+.20(p_r-i_r)-.18\bar U+.10r_c),
 \quad \rho_P=.12+.22s,\quad \rho_I=.15+.25s. \tag{29}
\]

Local improvement rotates through 2-opt, relocation, exchange, insertion and removal/replacement proposals. Every proposal rebuilds the evaluated fleet union and validates Eq. (22)–(24). An improvement is adopted only when feasible and increasing \(J\) by more than \(10^{-8}\). One bounded invocation per ACO iteration is applied to its native champion; the greedy baseline receives one invocation. This gives equivalent local search opportunities to the stochastic ACOs at the same ant and iteration budgets. Pheromone dispersion is \(\mathrm{sd}(\tau)/(\overline{\tau}+\mathrm{sd}(\tau))\) over valid arcs and solution diversity is the fraction of distinct fleet tours among ants. Implementation is in \(\mathtt{phase2\_search}\).

### Sequential PPO search control

One episode optimizes a cached scenario. An 83-feature fixed state contains normalized five-statistic summaries of SPI, MC predictive standard deviation, expected gain, observational uncertainty and persistence, task counts and proportions, available vessels and endurance, completed tasks, remaining deadlines and potential reward, optimizer progress and stagnation, current objective and recent improvement, trail dispersion, route diversity, the last action parameters and 32 averaged Phase 1 GAT channels. The paired non-GAT policy uses a zero embedding block. Training scenarios sample February–August with fleet availability and endurance changes, task subsampling and information screening caps, deadline variation, observation noise variation and simulated missingness. September–October are validation, November–December held out. Predeclared hyperparameters and profiles govern both policy variants.

A continuous Box action \(a\in[-1,1]^3\) is clipped to the box then mapped affinely to \([.05,.95]\times[.02,.50]^2\). It updates \(\lambda,\rho_P,\rho_I\) for a fixed block of ACO iterations. The next state reflects the completed block. With \(B_e\) the episode's maximum ant plus local-search objective evaluation budget, the reward is
\[
 r_t=J_{t+1}^{\rm best}-J_t^{\rm best}-.002\,\Delta N_{\rm eval}/B_e
       + .15 J_{t+1}^{\rm best}\ \mathbf1[\text{terminal}].\tag{30}
\]
Vessels do not move inside the PPO environment. The best common objective is based only on feasible routes. An episode terminates once the iteration budget is exhausted. The common objective weights do not enter action mapping.

Stable-Baselines3 PPO fits Gaussian actions with an actor and separate value critic, each with two 32-unit hidden layers. With temporal difference \(\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)\), the generalized advantage estimate is \(A_t=\sum_{\ell\ge0}(\gamma\lambda_{\rm GAE})^\ell\delta_{t+\ell}\), excluding continuation after termination. Standardized advantages use rollout minibatch moments. With \(r_t^\pi=\pi_\theta(a_t\mid s_t)/\pi_{\theta_{\rm old}}(a_t\mid s_t)\), the optimization target is
\[
 \mathbb E[\min(r_t^\pi A_t,\ \operatorname{clip}(r_t^\pi,1-\varepsilon,1+\varepsilon) A_t)]
    -.5\,\mathrm{MSE}(V_\theta,\widehat V)+.01\,\mathcal H(\pi_\theta). \tag{31}
\]
\(\gamma=.97,\lambda_{\rm GAE}=.95,\varepsilon=.20\). Adam steps four times through each rollout at a learning rate of .0007 and a default minibatch size of 16 out of 32 transitions. The runner records actor and critic parameter changes, policy checkpoints, evaluation transitions and realized episode rewards. Policy selection and action mapping use \(\mathtt{maritime\_surveillance.ppo}\). [PPO paper](https://arxiv.org/abs/1707.06347), [Stable-Baselines3 documentation](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html)

### Dynamic decisions and observation feedback

The initial eligible set, distance budget, and lateness task denominator persist throughout a rolling mission. Dynamic priority and information denominators also include a public shock allowance for at most the largest service footprint. The priority allowance is its size times the configured priority increase, and the information allowance uses \(\frac12\log(1+\Delta v/r_{\min})\) times that size. The event recipient is determined from the seed and the initial reachable candidate set. This preserves common scenario realizations across strategies and bounds the benefit credited after a shock.

Each vessel may execute one complete service per epoch. A route segment consumes \(d/s_k+q_i\) active endurance and moves the vessel to its executed destination. After all segments finish, the decision clock is the latest finish; actual service starts are retained individually for deadlines. Execution order for newly covered cells follows service finish time with deterministic vessel-index ties. The simulator draws latent proxy states \(Z_c\sim\mathcal N(\mu_c,v_c)\) initially and uses the same seeded sensor noise for each first cell observation across strategies:
\[
 Y_c=Z_c+\epsilon_c,\quad \epsilon_c\sim\mathcal N(0,r_c),\quad
 v'_c=\frac{v_c r_c}{v_c+r_c},\quad
 \mu'_c=\mu_c+\frac{v_c}{v_c+r_c}(Y_c-\mu_c),\quad
 I'_c=\tfrac12\log(1+v'_c/r_c). \tag{32}
\]
Updates apply only to actually served cells. Once credited, a cell produces no additional mission reward. Modeled variance reduction sums \(v_c-v'_c\), while simulated proxy error compares prior and posterior means against the synthetic \(Z_c\). Held-out source reconstruction improvement is left missing because the latent scalar cannot be consistently verified by the available held-out channel observations. These are simulated reconnaissance observations on an activity proxy.

The stable scenario changes only through patrol observations. The emerging scenario raises one footprint's priority and shortens the affected task's deadline. The information deficit increases latent variance and injects a seeded disturbance. Vessel unavailability executes a return and deactivates that vessel. Reduced endurance lowers available active hours to the configured fraction with a floor for required return hours. Static planning follows the original plan with mandatory feasibility truncation if needed. Periodic planning calls the optimizer every configured number of epochs. Adaptive planning calls it when the suffix is infeasible, a priority/info/resource change exceeds the configured threshold, or normalized information collected in the previous epoch exceeds the threshold. Event scores are mean absolute increase in priority or gain over the affected footprint, 1 for a withdrawal, or the fleet endurance fraction lost. The default reoptimization charge is .004 in mission reward per replan. The cumulative reward uses Eq. (21) with realized coverage and expense, and deducts charges. An executed prefix, posterior state, clock, current vessel locations and remaining endurance are retained. Terminal returns are reserved and verified. Implementation is in \(\mathtt{phase2\_dynamic.simulate}\).

### Algorithm and complexity

1. Build the land-filtered graph and its shortest paths. Load the monthly vectors and raw task footprints. Check input chronology and fleet return feasibility.
2. For each ant, initialize shared coverage and available task sets. Traverse a seeded vessel order. For each vessel, filter feasible candidates, compute new coverage, sample an eligible move, and reserve terminal resources.
3. Evaluate complete fleets. Apply bounded feasible local search and update the incumbent. Evaporate and reinforce trails from their own elites, with an additional common-objective contribution.
4. At the controller interval, update mixing and evaporation through the selected rule or trained policy. At a mission decision boundary, execute, observe, update, and optionally repeat search over the unexecuted suffix.

For \(n\) tasks, \(m\) cells, \(K\) vessels, \(A\) ants and \(T\) iterations, the dense worst-case marginal construction cost is \(O(TA(n^2m+Kn))\), because fleet-wide assignment permits at most \(n\) task placements. The water-graph distances are computed once per process. Trail storage is \(O((n+2K)^2)\) per matrix, plus exported snapshots. Bounded local search enumerates \(O(n^2+Kn)\) moves per neighborhood rebuild and evaluates at most the configured budget. Each full evaluation visits at most \(n+K\) legs and updates \(O(nm)\) mask entries. The MILP uses \(O(Kn^2+m)\) variables and may have exponential branch-and-bound time. PPO adds neural optimization based on the declared rollout count. Measured wall time includes these stages separately.

The specific adaptations are union-based marginal surveillance rewards for independent pheromone credit, sequential bounded adaptation against a fixed fleet objective, and resource-preserving observation feedback. ACO, PPO, shortest-path routing, MILP and Gaussian observation updates use established algorithms. Phase 2 evaluates those adaptations on a single region and a limited set of historical months and simulated conditions.

