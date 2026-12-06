# Formal algorithms

## Algorithm 1. Uncertainty-aware task generation

**Require** UTC-month source records, marine mask, verified past availability, normalized weight vector \(w\), information threshold \(\theta_I\), priority threshold \(\theta_P\), cell distances and footprint radius \(R\).

**Ensure** Task medoids, categories, cluster membership, service footprints and unique-credit mapping.

1. For each month \(t\), aggregate fishing hours, smoothed unmatched SAR counts and deduplicated encounter events into marine cells.
2. Saturate each source by its fitted historical scale. Set \(P_{ct}\gets\sum_sw_s x_{cst}\). Record source availability, disagreement, quality and recency without inferring sensor footprint.
3. Obtain the causal predictive prior and compute \(I_c\gets\frac12\ln(1+v_c/r_c)\) when a prior exists.
4. Build \(Q_P=\{c:P_c\ge\theta_P,\ P_c>0\}\) and \(Q_I=\{c:I_c\ge\theta_I\}\). Retain at most the configured number of highest-information candidates.
5. Apply DBSCAN separately on \(Q_P,Q_I\). Keep unmatched points as singleton groups. Merge groups sharing a candidate.
6. For each merged group, select its weighted medoid \(i\). Define \(S_i=\{c:d_{\rm hav}(i,c)\le R\}\).
7. Export the group category, service-duration assumption, medoid and all \(S_i\). Assign the nearest medoid in overlaps for the auxiliary static credit table.

## Algorithm 2. Coverage-aware dual-pheromone ACO

**Require** Fleet graph, eligible cell rewards, fixed objective weights, feasible start/terminal points, \(B\) evaluation calls, \(T\) maximum iterations and trail controller.

**Ensure** Feasible patrol routes and counted convergence history.

1. Set each permitted \(\tau^P_{ij},\tau^I_{ij}\gets1\). Evaluate empty terminal-return routes. Set the incumbent to this feasible reference.
2. For iteration \(t=1,\ldots,T\), stop if the evaluation budget is exhausted. Obtain \((\lambda_t,\rho^P_t,\rho^I_t)\) when the control interval begins.
3. For each ant, initialize \(U\gets C^0\). For each vessel in a seeded permutation, repeat until its feasible candidate set is empty.
   1. Form the candidate set respecting available tasks, endurance including terminal return, deadline mode and permitted arcs.
   2. For each candidate \(i\), compute \(\Delta_m(i)=\sum_{c\in S_i\setminus U}r_c^m\) and the resource-scaled heuristic.
   3. Sample a candidate from the exploration-mixed softmax proportional to \((\lambda\tau^P+(1-\lambda)\tau^I)^\alpha\eta^\beta\). Append it and set \(U\gets U\cup S_i\).
4. Evaluate all complete tours. Explore bounded 2-opt, relocation, exchange, insertion and replacement/removal moves from the iteration champion. Count each call including infeasible proposals.
5. Update the feasible incumbent. For each channel, use Equation (34) for destination credit and select its own and common-objective elites. Apply Equation (35) and the bounded stagnation reset when indicated.
6. Return the incumbent, observed objective-evaluation history and archived pheromone diagnostics.

## Algorithm 3. PPO parameter control

**Require** February–August training cases, frozen September–October validation cases, PPO network and bounded affine action map.

**Ensure** A validation-selected policy that adjusts search parameters at block boundaries.

1. Initialize the actor and value critic. For each rollout episode, sample a training instance, iteration budget and trail spread.
2. Encode operational, search and spatial context in \(s_t\). Sample \(a_t\) from the actor, clip it to its Box, and map to \((\lambda,\rho_P,\rho_I)\).
3. Run the next block of ACO iterations. Observe \(s_{t+1}\), \(r_t\) from Equation (36), and the terminal indicator.
4. Compute generalized advantage estimates. Over each rollout, update actor parameters via the clipped probability-ratio surrogate and critic parameters via return prediction loss. Record value, entropy and KL diagnostics.
5. At each scheduled checkpoint, evaluate the deterministic policy on validation cases only. Save the checkpoint with the highest mean anytime score.
6. At deployment, use the saved actor's deterministic output every two iterations. Keep the common objective weights fixed.

## Algorithm 4. Rolling-horizon maritime patrol

**Require** Initial vessel states, tasks, Gaussian belief \((\mu,v)\), scheduled shocks, observation noise \(r\), planner and replanning strategy.

**Ensure** Executed route prefix, posterior, remaining resources and mission metrics.

1. Reserve terminal travel and solve the initial plan. Draw synthetic latent activity and observation noise from seeded distributions.
2. For each decision epoch until termination:
   1. Apply scheduled conditions. Preserve executed assignments and consumed time. Determine a valid suffix or replan at a scheduled, event-triggered or forced boundary.
   2. Execute the next full service per vessel or return the vessel. Debit actual travel and service hours. Synchronize at the latest finish time.
   3. For each newly serviced cell, reveal \(Y=\text{latent}+\varepsilon\), accrue \(\frac12\ln(1+v/r)\) and update \(\mu\gets\mu+v(Y-\mu)/(v+r)\), \(v\gets vr/(v+r)\).
   4. Record serviced cells once, remaining positions and effort, newly available coverage and objective. Charge only actual replans.
3. Return any fleet member still away from its terminal within its reserved active resource. Export observed and modeled rewards, executed legs, replans and feasibility metadata.

