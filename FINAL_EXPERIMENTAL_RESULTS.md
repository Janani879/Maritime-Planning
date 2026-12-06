# Final experimental results

## Study and evaluation

The archived Phase 1 reconstruction and exact Phase 2 easy references remain intact. Phase 3 froze 58 maritime-data-derived instances, including eight held-out cases with 8, 22, 42 and 72 individually reachable tasks in both November and December. Each of the six principal cases used 20 paired optimization seeds and 101 objective calls for ACO. The two stress cases used three paired seeds and 251 calls. Greedy references stop after their one constructive pass and bounded improvement. Exact certificates are separate.

Phase 1 neighborhood averaging achieved held-out RMSE 0.08629, compared with 0.11073 for GATv2. More expected Gaussian information and better measured source reconstruction were distinct endpoints in the earlier reveal experiment. Phase 3 compares policy representations downstream without retraining those spatial models. [Phase 1 report](PHASE1_RESULTS.md)

## RQ1 and RQ2. Optimization quality and dual trails

| Method | Mean common objective | Priority coverage | Information (nats) | Distance (km) |
| --- | ---: | ---: | ---: | ---: |
| Traditional ACO | 0.25475 | 0.47349 | 1.53084 | 1095.81 |
| Adapted APB-ACO | 0.32094 | 0.64262 | 1.44708 | 1251.47 |
| Objective-aligned APB-ACO | 0.32670 | 0.63555 | 1.59823 | 1286.68 |
| Objective-aligned single ACO | 0.32798 | 0.63420 | 1.61561 | 1261.86 |
| Tuned fixed dual | 0.32770 | 0.63301 | 1.62192 | 1268.07 |
| Rule-based dual | 0.32790 | 0.63168 | 1.63260 | 1268.81 |
| Random dual | 0.32835 | 0.63522 | 1.61416 | 1272.85 |
| PPO dual with GAT | 0.32792 | 0.63552 | 1.60470 | 1268.64 |
| PPO dual without GAT | 0.32817 | 0.63532 | 1.61720 | 1275.46 |
| PPO dual with neighborhood state | 0.32850 | 0.63369 | 1.63053 | 1273.48 |

PPO–GAT had a +0.07317 paired mean objective difference against traditional ACO, with 115 wins, one tie and four losses. The +0.00698 difference versus native adapted APB narrowed to +0.00122 versus the objective-aligned adaptation. The PPO–GAT distance was marginally higher than native APB on these cases. The earlier shorter-route finding was specific to Phase 2.

The tuned dual's final difference versus matched single was −0.00028. PPO–GAT versus single was −0.00006, with 36 wins, 48 ties and 36 losses. The PPO–GAT anytime mean of 0.31761 was slightly above the single trail's 0.31701. Neither endpoint supports a reliable dual-memory advantage. Independent trail states did specialize. For the archived PPO–GAT diagnostic traces, mean normalized divergence was 0.122 on small cases, 0.287 on medium cases and 0.229 on large cases. The medium mean deposit-to-evaporation ratios were 0.255 and 0.324 for priority and information. These are mechanism diagnostics, not evidence of a performance benefit.

Equal-split credit conserves union reward independently of vessel order. The reference versus order-credit ablation had a +0.00207 mean difference across 18 diagnostic pairs, with limited historical evidence. A standard local-search allowance did not dominate limited search under a shared evaluation cap. Ablations preserve the full union evaluator even when construction uses naive marginal rewards. [Static data](outputs/phase3/v1/research/static.csv), [ablations](outputs/phase3/v1/research/ablation.csv), [trail diagnostics](outputs/phase3/v1/research/pheromone_diagnostics.csv)

## RQ3 and RQ4. PPO and spatial representations

Nine policies used three independent training seeds and two validated stages, totaling 18,432 transitions. Four selected checkpoints were at 2,048 transitions and five at 512. The selected fixed grid point matched the Phase 2 reference parameters. Across the saved medium PPO–GAT action traces, mixing standard deviation was 0.01261 and independent evaporation standard deviations were 0.00434 and 0.00109. Actions varied, although the variation was small on the evaporation dimensions. Parameter-intervention replay and trail diagnostics document responsiveness to the actual controls.

PPO–GAT's paired differences against tuned fixed and rules were +0.00022 and +0.00002. Random control and the zero and neighborhood representation variants had slightly higher average final objectives. The downstream results do not support a measurable GAT benefit. The fixed-, learned- and random-control differences are much smaller than the gap against native traditional ACO. [Validation](outputs/phase3/v1/research/ppo_validation.csv), [tuning and interventions](outputs/phase3/v1/research/validation_tuning.csv)

## RQ5. Dynamic surveillance

Across 36 matched missions per planning strategy under the fixed PPO search optimizer, static, periodic and event-triggered adaptive mean objectives were 0.01192, 0.02126 and 0.02822. Mean simulated information acquisition was 0.833, 1.458 and 1.488 nats. Adaptive used 37 extra plans across those missions, compared with 67 for periodic, and completed 38.1% of priority deadlines on average versus 42.5% for periodic and 47.8% for static. A higher scalar objective therefore did not mean better deadline compliance. Stable scenarios tied between static and adaptive. Periodic led on sequential changes and static was marginally ahead on vessel withdrawal.

Adaptive improved on static by 0.01630 (descriptive scenario 95% interval [0.00739, 0.02553], Holm-adjusted p=.00781) and periodic by 0.00696 ([0.00473,0.00919], adjusted p=.00293). These comparisons are conditional on twelve simulated event groups using one December benchmark. The separate optimizer cohort holds the adaptive replanning rule fixed. It does not identify a field improvement. Phase 2 used a different fleet and event mix and reported a small periodic lead overall. [Dynamic metrics](outputs/phase3/v1/research/dynamic.csv), [paired statistics](outputs/phase3/v1/research/statistics.csv)

## RQ6. Exact validation, sources and scaling

HiGHS proved both 8-task and both 22-task tests optimal. PPO–GAT met both small optima and averaged 2.63% and 3.15% below the two certified medium optima. A 42-task case reached incumbent 0.24140 and upper bound 0.30983 under the three-second limit. That upper bound is not an optimum. The Pareto collection contains a finite empirical sweep plus exact epsilon-constrained points for a small instance.

On a shared full-source task landscape, the source recombination control averaged 0.37617. Removing SAR yielded 0.30829 and AIS-only yielded 0.30675. Omitting AIS or encounters yielded 0.38183 and 0.37625. Regenerating tasks changed their accessibility: full source produced about 30.5 tasks with 9 reachable on average, whereas AIS-only produced 29.5 with 8.5 reachable. These are effects of perturbing SPI fusion while retaining Phase 1 uncertainty and information priors.

The study additionally measured ant population and trail hyperparameters at matched evaluation caps, five priority ratios with actual integer counts, six task-generation factors, fleet capacity and deadlines, information noise and independent versus spatially clustered missingness. Alternative objective weightings report both their own criterion and the common-reference result. [Exact comparisons](outputs/phase3/v1/research/exact_comparison.csv), [source ablations](outputs/phase3/v1/research/source_ablation.csv), [publication tables](FINAL_TABLES.md)

## Statistical interpretation

The confirmatory static contrasts use the historical month as the parent exchangeability block. There are two such blocks, despite 120 paired seeded runs per principal algorithm. All primary objective contrasts have Holm-adjusted p=1.00. Wins and rank-biserial measures describe sampled benchmark behavior. The two-month design offers limited power and cannot establish regional generalization. Conditional dynamic tests use simulated scenario groups and are interpreted within the specified event library. No experiment reported a route constraint violation in its returned plan or realized simulated mission.

