# Final scientific tables

The tables are generated from saved Phase 1 evidence and Phase 3 run files. An em dash denotes an unavailable or inapplicable statistic. Reported objective averages are specific to the corresponding frozen configuration.

## Table 1. Dataset summary

| Source | Input Files | Count Or Mass | Preprocessing | Coverage Limit | Period | Resolution |
| --- | --- | --- | --- | --- | --- | --- |
| AIS apparent effort | 12 | 608678.080 marine hours | Hours aggregated to grid | Transmitter availability unknown | 2022-01 to 2022-12 | 0.5° |
| SAR vessel detections | 12 | 26,134 unmatched marine detections | Matched/unmatched audit and marine filtering | No footprint coverage data | 2022-01 to 2022-12 | 0.5° |
| Vessel encounters | 1 | 245 marine unique events | Deduplicated participant IDs | Uneven observation availability | 2022-01 to 2022-12 | 0.5° |

## Table 2. Study region and task generation

| Symbol Or Parameter | Setting | Units Or Context |
| --- | --- | --- |
| Grid dimensions | 28 × 22 | latitude × longitude |
| Marine cells | 505 | grid centers |
| SPI weights | .40 / .40 / .20 | AIS / SAR / encounters |
| priority_threshold | 0.3 | Phase 1 setting |
| gain_threshold | 0.05 | Phase 1 setting |
| information_candidate_limit | 30 | Phase 1 setting |
| eps_km | 80 | Phase 1 setting |
| min_samples | 3 | Phase 1 setting |
| observation_radius_km | 75 | Phase 1 setting |
| service_hours | 2 | Phase 1 setting |
| deadline_hours | 168 | Phase 1 setting |

## Table 3. Mathematical and operating configuration

| Symbol Or Parameter | Setting | Units Or Context |
| --- | --- | --- |
| C_P, C_I | Unique covered priority / information | fraction |
| D | Fleet water-path distance | km |
| T_k | Available active endurance | hours |
| q_i, b_i | Service duration and service-start deadline | hours |
| x, y, z | Arc, assignment and cell decisions | binary |
| Priority / information / distance / lateness | .46 / .44 / .10 / .18 | fixed common weights |
| Simulated vessels | 1–4 | per test case |
| Simulated endurance per vessel | 25.3–47.0 | hours |

## Table 4. ACO and pheromone hyperparameters

| Symbol Or Parameter | Setting | Units Or Context |
| --- | --- | --- |
| Ants | 4 | principal population |
| Evaluation budget | 101 | complete objective calls |
| Alpha | 1 | pheromone exponent |
| Beta | 2 | heuristic exponent |
| Exploration | 0.08 | uniform probability mixture |
| Bounds | 0.05–4.0 | pheromone units |
| Lambda | 0.55 | tuned fixed |
| Priority evaporation | 0.18 | tuned fixed |
| Information evaporation | 0.2 | tuned fixed |
| Deposit multiplier | 1.45 | peak deposit relative to evaporation |
| Local evaluations | 2 | per principal iteration |
| Reset interval | 5 | stagnant iterations |

## Table 5. GAT and PPO configuration

| Symbol Or Parameter | Setting | Units Or Context |
| --- | --- | --- |
| GATv2 | 2 × 16 heads + 16 hidden decoder | spatial encoder |
| GAT dropout | 0.15 | dimensionless |
| Policy | 32 × 32 actor and critic | 85 features |
| Adam learning rate | 0.0005 | PPO |
| Gamma, GAE, clipping | .97, .95, .20 | PPO |
| Mixing / evaporation | .05–.95 / .02–.50 | continuous |
| Training episodes | 4, 6 or 8 iterations with two ants | interval two |
| Final training steps | 18432 | aggregate |
| Training seeds | 42, 133, 251 | independent policy fit |
| Splits | February–August / September–October / November–December | train / validation / test |

## Table 6. Benchmark characteristics

| Benchmark | Tasks | Reachable | Priority Ratio | Vessels | Overlap | Resource Tightness | Conflict | Jointly Feasible Task Pairs | Joint Pair Fraction | Median Water Separation Km | Seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| m11-small-0 | 8 | 8 | 0.25 | 1 | 0.05 | 3.5029 | 1.2046 | 3 | 0.10714 | 353.89 | 20 |
| m11-medium-1 | 22 | 22 | 0.31818 | 2 | 0.31068 | 3.913 | 1.3567 | 197 | 0.85281 | 395.67 | 20 |
| m11-large-2 | 42 | 42 | 0.33333 | 3 | 0.27941 | 5.3241 | 1.2414 | 771 | 0.89547 | 555.98 | 20 |
| m11-stress-0 | 72 | 72 | 0.36111 | 4 | 0.28363 | 9.3295 | 1.0926 | 2386 | 0.93349 | 688.64 | 3 |
| m12-small-0 | 8 | 8 | 0.125 | 1 | 0.1 | 2.9496 | 1.3669 | 10 | 0.35714 | 324.87 | 20 |
| m12-medium-1 | 22 | 22 | 0.31818 | 2 | 0.21495 | 3.7996 | 1.56 | 165 | 0.71429 | 389.18 | 20 |
| m12-large-2 | 42 | 42 | 0.5 | 3 | 0.29016 | 4.9331 | 1.3502 | 714 | 0.82927 | 515.36 | 20 |
| m12-stress-0 | 72 | 72 | 0.41667 | 4 | 0.35522 | 9.4967 | 1.3951 | 2510 | 0.982 | 586.04 | 3 |

## Table 7. Overall algorithm comparison

| Algorithm | N | Objective | Sd | Priority | Nats | Km | On Time | Seconds | Violations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adapted_apb | 120 | 0.32094 | 0.084738 | 0.64262 | 1.4471 | 1251.5 | 0.3881 | 0.11729 | 0 |
| aligned_apb | 120 | 0.3267 | 0.078091 | 0.63555 | 1.5982 | 1286.7 | 0.37817 | 0.12194 | 0 |
| fixed_dual | 120 | 0.3277 | 0.077408 | 0.63301 | 1.6219 | 1268.1 | 0.3746 | 0.12789 | 0 |
| greedy_multi | 120 | 0.32719 | 0.071367 | 0.62839 | 1.6452 | 1254.9 | 0.38095 | 0.0026166 | 0 |
| greedy_priority | 120 | 0.30775 | 0.072894 | 0.61521 | 1.49 | 1281 | 0.37619 | 0.0027711 | 0 |
| ppo_dual | 120 | 0.32792 | 0.078181 | 0.63552 | 1.6047 | 1268.6 | 0.37976 | 0.1647 | 0 |
| ppo_neighbors | 120 | 0.3285 | 0.077138 | 0.63369 | 1.6305 | 1273.5 | 0.37778 | 0.14197 | 0 |
| ppo_no_gat | 120 | 0.32817 | 0.077663 | 0.63532 | 1.6172 | 1275.5 | 0.37183 | 0.14543 | 0 |
| priority_boosted | 120 | 0.3232 | 0.081917 | 0.64468 | 1.4901 | 1295.1 | 0.37976 | 0.11409 | 0 |
| random_dual | 120 | 0.32835 | 0.076307 | 0.63522 | 1.6142 | 1272.9 | 0.38095 | 0.13394 | 0 |
| rule_dual | 120 | 0.3279 | 0.077388 | 0.63168 | 1.6326 | 1268.8 | 0.37817 | 0.12876 | 0 |
| single_multi | 120 | 0.32798 | 0.077654 | 0.6342 | 1.6156 | 1261.9 | 0.37143 | 0.11699 | 0 |
| traditional_aco | 120 | 0.25475 | 0.079607 | 0.47349 | 1.5308 | 1095.8 | 0.37758 | 0.11378 | 0 |
| tuned_dual | 120 | 0.3277 | 0.077408 | 0.63301 | 1.6219 | 1268.1 | 0.3746 | 0.12615 | 0 |

## Table 8. Paired tests and effects

| Comparison | Metric | Blocks | Mean Difference | Ci Low | Ci High | Effect Size | P Holm | Wins | Ties | Losses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ppo_dual vs traditional_aco | objective | 2 | 0.073168 | 0.070533 | 0.075803 | 1 | 1 | 115 | 1 | 4 |
| ppo_dual vs traditional_aco | anytime_auc | 2 | 0.076827 | 0.076008 | 0.077647 | 1 | 1 | 120 | 0 | 0 |
| ppo_dual vs adapted_apb | objective | 2 | 0.0069798 | 0.0067989 | 0.0071606 | 1 | 1 | 61 | 42 | 17 |
| ppo_dual vs adapted_apb | anytime_auc | 2 | 0.0048143 | 0.0044814 | 0.0051472 | 0.71429 | 1 | 62 | 26 | 32 |
| ppo_dual vs aligned_apb | objective | 2 | 0.0012165 | 0.00097639 | 0.0014565 | 0.4 | 1 | 46 | 43 | 31 |
| ppo_dual vs aligned_apb | anytime_auc | 2 | 0.0004867 | 0.00014024 | 0.00083315 | 0.2 | 1 | 46 | 33 | 41 |
| ppo_dual vs single_multi | objective | 2 | -6.4955e-05 | -0.00078276 | 0.00065285 | 0 | 1 | 36 | 48 | 36 |
| ppo_dual vs single_multi | anytime_auc | 2 | 0.00059995 | 0.00019186 | 0.001008 | 0.8 | 1 | 40 | 42 | 38 |
| ppo_dual vs fixed_dual | objective | 2 | 0.00021869 | -0.00018913 | 0.00062652 | 0.2 | 1 | 36 | 52 | 32 |
| ppo_dual vs fixed_dual | anytime_auc | 2 | 0.00048015 | 0.00037948 | 0.00058082 | 0.8 | 1 | 39 | 47 | 34 |
| ppo_dual vs tuned_dual | objective | 2 | 0.00021869 | -0.00018913 | 0.00062652 | 0.2 | 1 | 36 | 52 | 32 |
| ppo_dual vs tuned_dual | anytime_auc | 2 | 0.00048015 | 0.00037948 | 0.00058082 | 0.8 | 1 | 39 | 47 | 34 |
| ppo_dual vs rule_dual | objective | 2 | 2.4024e-05 | -0.0014952 | 0.0015432 | 0 | 1 | 40 | 49 | 31 |
| ppo_dual vs rule_dual | anytime_auc | 2 | 0.00085147 | 0.00081755 | 0.00088539 | 1 | 1 | 44 | 41 | 35 |
| ppo_dual vs random_dual | objective | 2 | -0.00043069 | -0.00096102 | 9.9642e-05 | 0.2 | 1 | 35 | 46 | 39 |
| ppo_dual vs random_dual | anytime_auc | 2 | 0.00034958 | 7.1632e-05 | 0.00062754 | 0.4 | 1 | 40 | 42 | 38 |
| ppo_dual vs ppo_no_gat | objective | 2 | -0.00025258 | -0.00068391 | 0.00017875 | 0 | 1 | 34 | 55 | 31 |
| ppo_dual vs ppo_no_gat | anytime_auc | 2 | 3.8037e-05 | -0.00010907 | 0.00018514 | -0.2 | 1 | 36 | 53 | 31 |
| ppo_dual vs ppo_neighbors | objective | 2 | -0.00057952 | -0.00098873 | -0.00017031 | -0.2 | 1 | 31 | 59 | 30 |
| ppo_dual vs ppo_neighbors | anytime_auc | 2 | -8.1763e-05 | -0.00025292 | 8.9395e-05 | -0.2 | 1 | 35 | 53 | 32 |
| tuned_dual vs single_multi | objective | 2 | -0.00028365 | -0.00059363 | 2.633e-05 | -0.4 | 1 | 36 | 55 | 29 |
| tuned_dual vs single_multi | anytime_auc | 2 | 0.00011979 | -0.00038896 | 0.00062854 | 0.4 | 1 | 36 | 49 | 35 |
| fixed_dual vs single_multi | objective | 2 | -0.00028365 | -0.00059363 | 2.633e-05 | -0.4 | 1 | 36 | 55 | 29 |
| fixed_dual vs single_multi | anytime_auc | 2 | 0.00011979 | -0.00038896 | 0.00062854 | 0.4 | 1 | 36 | 49 | 35 |
| reference vs shared_evaporation | objective | 2 | 0.00079456 | -0.00045217 | 0.0020413 | -0.2 | 1 | 4 | 10 | 4 |
| reference vs common_elites | objective | 2 | 0.00090243 | -0.0028173 | 0.0046222 | 0 | 1 | 7 | 7 | 4 |
| reference vs naive_marginal | objective | 2 | -0.00055861 | -0.0033687 | 0.0022514 | -0.2 | 1 | 3 | 7 | 8 |
| reference vs order_credit | objective | 2 | 0.0020725 | 0.0016618 | 0.0024832 | 0.4 | 1 | 5 | 9 | 4 |
| reference vs no_reset | objective | 2 | -0.0010994 | -0.0031464 | 0.00094757 | -0.2 | 1 | 2 | 12 | 4 |
| limited vs none | objective | 2 | -0.0026741 | -0.0032862 | -0.002062 | -0.8 | 1 | 3 | 7 | 8 |
| limited vs standard | objective | 2 | 0.0093188 | 0.0077453 | 0.010892 | 1 | 1 | 9 | 8 | 1 |
| adaptive vs static | cumulative_mission_reward | 12 | 0.016302 | 0.0073933 | 0.025533 | 0.96364 | 0.0078125 | 24 | 6 | 6 |
| adaptive vs static | information_nats | 12 | 0.65505 | 0.25461 | 1.1018 | 1 | 0.0058594 | 27 | 8 | 1 |
| adaptive vs static | modeled_variance_reduction | 12 | 0.012885 | 0.0016548 | 0.025518 | 1 | 0.0058594 | 27 | 8 | 1 |
| periodic vs static | cumulative_mission_reward | 12 | 0.0093431 | -0.0007308 | 0.020097 | 0.30769 | 0.12744 | 18 | 1 | 17 |
| periodic vs static | information_nats | 12 | 0.62504 | 0.22808 | 1.0711 | 1 | 0.015625 | 23 | 13 | 0 |
| periodic vs static | modeled_variance_reduction | 12 | 0.013179 | 0.0014703 | 0.026338 | 1 | 0.015625 | 23 | 13 | 0 |
| adaptive vs periodic | cumulative_mission_reward | 12 | 0.0069591 | 0.0047317 | 0.0091873 | 0.97436 | 0.0029297 | 27 | 2 | 7 |
| adaptive vs periodic | information_nats | 12 | 0.030008 | -0.015609 | 0.073393 | 0.48485 | 0.22266 | 17 | 13 | 6 |
| adaptive vs periodic | modeled_variance_reduction | 12 | -0.00029377 | -0.0016756 | 0.00059456 | 0.36364 | 0.96777 | 16 | 13 | 7 |

## Table 9. Exact optimization and heuristic gaps

| Benchmark | Task Count | Proven Optimal | Objective | Upper Bound | Solver Status | Solver Gap | Runtime Seconds | Heuristic Mean | Mean Absolute Gap | Mean Bound Gap Percent |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| m11-small-0 | 8 | True | 0.32594 | 0.32594 | 0 | 0 | 0.58618 | 0.32594 | 0 | — |
| m11-medium-1 | 22 | True | 0.38284 | 0.38284 | 0 | 0 | 1.4013 | 0.37278 | 0.010059 | — |
| m12-small-0 | 8 | True | 0.43074 | 0.43074 | 0 | 0 | 0.021213 | 0.43074 | 0 | — |
| m12-medium-1 | 22 | True | 0.39547 | 0.39547 | 0 | 0 | 1.1732 | 0.38304 | 0.012438 | — |
| m11-large-2 | 42 | False | 0.2414 | 0.30983 | 1 | 0.22703 | 3.0209 | 0.23932 | — | 22.758 |

## Table 10. Component ablation

| Factor | Level | Algorithm | Objective | Priority Coverage | Information Nats | Distance Km | Runtime Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| controller | ppo | ppo_dual | 0.33027 | 0.64359 | 1.5873 | 1287.9 | 0.12704 |
| controller | random | random_dual | 0.32762 | 0.62969 | 1.6316 | 1263.6 | 0.10325 |
| controller | rules | rule_dual | 0.32744 | 0.6342 | 1.6165 | 1275.5 | 0.10287 |
| controller | tuned | tuned_dual | 0.32775 | 0.63203 | 1.6283 | 1268.3 | 0.11438 |
| local_search | limited | fixed_dual | 0.32775 | 0.63203 | 1.6283 | 1268.3 | 0.1128 |
| local_search | limited | single_multi | 0.32757 | 0.63273 | 1.6188 | 1261.6 | 0.098222 |
| local_search | none | fixed_dual | 0.33042 | 0.63564 | 1.6566 | 1286.5 | 0.17614 |
| local_search | none | single_multi | 0.32933 | 0.63319 | 1.6394 | 1262.7 | 0.15487 |
| local_search | standard | fixed_dual | 0.31843 | 0.61917 | 1.5723 | 1241.7 | 0.062506 |
| local_search | standard | single_multi | 0.32236 | 0.6257 | 1.5838 | 1255.5 | 0.055193 |
| mechanism | common_elites | fixed_dual | 0.32684 | 0.63568 | 1.6002 | 1291.7 | 0.10575 |
| mechanism | naive_marginal | fixed_dual | 0.3283 | 0.63076 | 1.6115 | 1229.1 | 0.10972 |
| mechanism | no_reset | fixed_dual | 0.32884 | 0.63226 | 1.6495 | 1273 | 0.10376 |
| mechanism | order_credit | fixed_dual | 0.32567 | 0.62731 | 1.6157 | 1253.7 | 0.098717 |
| mechanism | reference | fixed_dual | 0.32775 | 0.63203 | 1.6283 | 1268.3 | 0.1145 |
| mechanism | shared_evaporation | fixed_dual | 0.32695 | 0.6293 | 1.639 | 1272.7 | 0.10986 |
| memory | single | single_multi | 0.32757 | 0.63273 | 1.6188 | 1261.6 | 0.11109 |
| representation | gat | ppo_dual | 0.33027 | 0.64359 | 1.5873 | 1287.9 | 0.13021 |
| representation | neighbors | ppo_neighbors | 0.32778 | 0.63384 | 1.6145 | 1270.8 | 0.13723 |
| representation | no_gat | ppo_no_gat | 0.32624 | 0.62997 | 1.6247 | 1267 | 0.12008 |

## Table 11. Data-source ablation

| Source Configuration | Tasks | Reachable | Spi Mean | Spi At Least 030 | Priority Rank Correlation | Common Objective | Common Priority Coverage | Common Information Nats | Common Distance Km | Regenerated Objective |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ais_only | 29.5 | 8.5 | 0.019934 | 3 | 0.70478 | 0.30675 | 0.55925 | 1.7694 | 1038.5 | 0.041764 |
| full | 30.5 | 9 | 0.031061 | 6 | 1 | 0.37617 | 0.69113 | 1.7185 | 981.47 | 0.094374 |
| without_ais | 29.5 | 9 | 0.038479 | 18.5 | 0.66013 | 0.38183 | 0.70675 | 1.6544 | 984.58 | 0.18416 |
| without_encounters | 30.5 | 9 | 0.037479 | 13.5 | 0.9991 | 0.37625 | 0.69292 | 1.7264 | 1001.1 | 0.10982 |
| without_sar | 29.5 | 8.5 | 0.015086 | 3 | 0.70525 | 0.30829 | 0.56852 | 1.7676 | 1051.6 | 0.039872 |

## Table 12. Hyperparameter and task-generation sensitivity

| Study | Factor | Level | Tasks | Reachable | Objective | Priority Coverage | Information Nats | Runtime Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACO | ants | 2 | — | — | 0.37662 | 0.69818 | 1.6755 | 0.077289 |
| ACO | ants | 4 | — | — | 0.37617 | 0.69113 | 1.7185 | 0.08375 |
| ACO | ants | 8 | — | — | 0.38291 | 0.7115 | 1.6761 | 0.10179 |
| ACO | beta | 1 | — | — | 0.36977 | 0.69081 | 1.6211 | 0.10155 |
| ACO | beta | 2 | — | — | 0.37617 | 0.69113 | 1.7185 | 0.11235 |
| ACO | beta | 3 | — | — | 0.37634 | 0.6953 | 1.6538 | 0.11045 |
| ACO | deposit_scale | 0.65 | — | — | 0.38042 | 0.71298 | 1.6023 | 0.093251 |
| ACO | deposit_scale | 1 | — | — | 0.37903 | 0.69628 | 1.7072 | 0.093209 |
| ACO | deposit_scale | 1.45 | — | — | 0.37617 | 0.69113 | 1.7185 | 0.10283 |
| ACO | information_evaporation | 0.08 | — | — | 0.37421 | 0.68745 | 1.7105 | 0.093369 |
| ACO | information_evaporation | 0.2 | — | — | 0.37617 | 0.69113 | 1.7185 | 0.097484 |
| ACO | information_evaporation | 0.36 | — | — | 0.37802 | 0.69475 | 1.7169 | 0.092123 |
| ACO | mixing | 0.3 | — | — | 0.3737 | 0.69261 | 1.6447 | 0.085249 |
| ACO | mixing | 0.55 | — | — | 0.37617 | 0.69113 | 1.7185 | 0.084373 |
| ACO | mixing | 0.8 | — | — | 0.37798 | 0.69892 | 1.6522 | 0.095632 |
| ACO | priority_evaporation | 0.08 | — | — | 0.38163 | 0.70675 | 1.6544 | 0.094229 |
| ACO | priority_evaporation | 0.18 | — | — | 0.37617 | 0.69113 | 1.7185 | 0.090357 |
| ACO | priority_evaporation | 0.36 | — | — | 0.38565 | 0.70723 | 1.7476 | 0.085209 |
| task generation | eps_km | 60 | 32.5 | 9 | 0.067128 | 0.20445 | 0.89011 | 0.057749 |
| task generation | eps_km | 80 | 30.5 | 9 | 0.094374 | 0.2439 | 0.89011 | 0.050068 |
| task generation | eps_km | 100 | 30.5 | 9 | 0.094374 | 0.2439 | 0.89011 | 0.055549 |
| task generation | gain_threshold | 0.03 | 30.5 | 9 | 0.094374 | 0.2439 | 0.89011 | 0.052324 |
| task generation | gain_threshold | 0.05 | 30.5 | 9 | 0.094374 | 0.2439 | 0.89011 | 0.057233 |
| task generation | gain_threshold | 0.1 | 11.5 | 4 | 0.19404 | 0.34984 | 0.74002 | 0.059824 |
| task generation | information_candidate_limit | 15 | 17 | 4 | 0.12738 | 0.28419 | 0.74002 | 0.066717 |
| task generation | information_candidate_limit | 30 | 30.5 | 9 | 0.094374 | 0.2439 | 0.89011 | 0.074861 |
| task generation | information_candidate_limit | 60 | 47.5 | 13.5 | 0.06999 | 0.19549 | 0.95698 | 0.071129 |
| task generation | min_samples | 2 | 26.5 | 7.5 | 0.11283 | 0.27917 | 1.2431 | 0.068238 |
| task generation | min_samples | 3 | 30.5 | 9 | 0.094374 | 0.2439 | 0.89011 | 0.051224 |
| task generation | min_samples | 4 | 33 | 10 | 0.092118 | 0.24869 | 1.0158 | 0.064339 |
| task generation | observation_radius_km | 50 | 30.5 | 9 | 0.069398 | 0.18491 | 0.24464 | 0.066946 |
| task generation | observation_radius_km | 75 | 30.5 | 9 | 0.094374 | 0.2439 | 0.89011 | 0.05923 |
| task generation | observation_radius_km | 100 | 30.5 | 9 | 0.09788 | 0.25334 | 1.8987 | 0.079611 |
| task generation | priority_threshold | 0.22 | 30 | 9.5 | 0.14972 | 0.33114 | 1.164 | 0.070777 |
| task generation | priority_threshold | 0.3 | 30.5 | 9 | 0.094374 | 0.2439 | 0.89011 | 0.070238 |
| task generation | priority_threshold | 0.38 | 29.5 | 8.5 | 0.07633 | 0.20584 | 1.2304 | 0.060506 |

## Table 13. Scalability and resource sensitivity

| Category | Algorithm | Tasks | Reachable | Vessels | Resource Tightness | Priority Ratio | Objective | Runtime Seconds | Deadline Compliance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| large | ppo_dual | 42 | 42 | 3 | 5.1286 | 0.41667 | 0.22751 | 0.22676 | 0.14286 |
| large | single_multi | 42 | 42 | 3 | 5.1286 | 0.41667 | 0.22803 | 0.18482 | 0.14286 |
| large | tuned_dual | 42 | 42 | 3 | 5.1286 | 0.41667 | 0.2282 | 0.19963 | 0.14167 |
| medium | ppo_dual | 22 | 22 | 2 | 3.8563 | 0.31818 | 0.37791 | 0.12825 | 0.49643 |
| medium | single_multi | 22 | 22 | 2 | 3.8563 | 0.31818 | 0.37758 | 0.10915 | 0.47143 |
| medium | tuned_dual | 22 | 22 | 2 | 3.8563 | 0.31818 | 0.37656 | 0.1142 | 0.48214 |
| small | ppo_dual | 8 | 8 | 1 | 3.2263 | 0.1875 | 0.37834 | 0.1391 | 0.5 |
| small | single_multi | 8 | 8 | 1 | 3.2263 | 0.1875 | 0.37834 | 0.056986 | 0.5 |
| small | tuned_dual | 8 | 8 | 1 | 3.2263 | 0.1875 | 0.37834 | 0.064629 | 0.5 |
| stress | ppo_dual | 72 | 72 | 4 | 9.4131 | 0.38889 | 0.22216 | 0.91329 | 0.076496 |
| stress | single_multi | 72 | 72 | 4 | 9.4131 | 0.38889 | 0.2212 | 0.55441 | 0.10043 |
| stress | tuned_dual | 72 | 72 | 4 | 9.4131 | 0.38889 | 0.22198 | 0.71414 | 0.065385 |

## Table 14. Objective-weight sensitivity

| Configuration | Algorithm | Weight Priority | Weight Information | Weight Distance | Weight Lateness | Priority Coverage | Information Nats | Distance Km | Priority Lateness | Reference Objective |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| balanced | single_multi | 0.46 | 0.44 | 0.1 | 0.18 | 0.69742 | 1.7304 | 987.78 | 0.13336 | 0.3797 |
| balanced | tuned_dual | 0.46 | 0.44 | 0.1 | 0.18 | 0.69113 | 1.7185 | 981.47 | 0.13332 | 0.37617 |
| deadline | single_multi | 0.46 | 0.44 | 0.1 | 0.45 | 0.70516 | 1.6001 | 987.63 | 0.11008 | 0.37658 |
| deadline | tuned_dual | 0.46 | 0.44 | 0.1 | 0.45 | 0.69261 | 1.6447 | 981.65 | 0.11692 | 0.37368 |
| distance | single_multi | 0.46 | 0.44 | 0.3 | 0.18 | 0.67996 | 0.9321 | 434.73 | 0.11681 | 0.34339 |
| distance | tuned_dual | 0.46 | 0.44 | 0.3 | 0.18 | 0.68542 | 1.0874 | 462.91 | 0.13197 | 0.35431 |
| information | single_multi | 0.2 | 0.7 | 0.1 | 0.18 | 0.69404 | 1.7632 | 1029.8 | 0.14229 | 0.37646 |
| information | tuned_dual | 0.2 | 0.7 | 0.1 | 0.18 | 0.69384 | 1.7821 | 1018 | 0.14118 | 0.37886 |
| priority | single_multi | 0.7 | 0.2 | 0.1 | 0.18 | 0.68375 | 1.1116 | 535.33 | 0.11674 | 0.35427 |
| priority | tuned_dual | 0.7 | 0.2 | 0.1 | 0.18 | 0.69004 | 1.1235 | 548.59 | 0.11862 | 0.35696 |

## Table 15. Dynamic mission performance

| Study | Scenario | Strategy | Algorithm | Priority Coverage | Information Nats | Cumulative Mission Reward | Distance Km | Replans | Mean Replanning Latency Seconds | Deadline Compliance | Violations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| optimizer | emerging_priority | adaptive | ppo_neighbors | 0.22299 | 1.3631 | 0.042258 | 902.8 | 1 | 0.089229 | 0.29167 | 0 |
| optimizer | emerging_priority | adaptive | ppo_no_gat | 0.22299 | 1.3631 | 0.042258 | 902.8 | 1 | 0.083339 | 0.29167 | 0 |
| optimizer | emerging_priority | adaptive | rule_dual | 0.22299 | 1.3631 | 0.042252 | 902.8 | 1 | 0.064034 | 0.29167 | 0 |
| optimizer | emerging_priority | adaptive | single_multi | 0.22144 | 1.3643 | 0.03895 | 904.68 | 1 | 0.061665 | 0.29167 | 0 |
| optimizer | emerging_priority | adaptive | tuned_dual | 0.22144 | 1.3643 | 0.038268 | 915.11 | 1 | 0.060186 | 0.25 | 0 |
| optimizer | information_deficit | adaptive | ppo_neighbors | 0.13347 | 2.957 | 0.029963 | 915.13 | 2 | 0.055364 | 0.33333 | 0 |
| optimizer | information_deficit | adaptive | ppo_no_gat | 0.13347 | 2.957 | 0.029963 | 915.13 | 2 | 0.059211 | 0.33333 | 0 |
| optimizer | information_deficit | adaptive | rule_dual | 0.13188 | 2.9758 | 0.02972 | 915.2 | 2 | 0.054297 | 0.33333 | 0 |
| optimizer | information_deficit | adaptive | single_multi | 0.13347 | 2.957 | 0.029925 | 915.22 | 2 | 0.045781 | 0.33333 | 0 |
| optimizer | information_deficit | adaptive | tuned_dual | 0.13347 | 2.957 | 0.029273 | 925.57 | 2 | 0.059874 | 0.28571 | 0 |
| optimizer | reduced_endurance | adaptive | ppo_neighbors | 0.11999 | 0.79336 | 0.0075948 | 417.14 | 1 | 0.044634 | 0.42857 | 0 |
| optimizer | reduced_endurance | adaptive | ppo_no_gat | 0.11999 | 0.79336 | 0.0075948 | 417.14 | 1 | 0.042953 | 0.42857 | 0 |
| optimizer | reduced_endurance | adaptive | rule_dual | 0.11999 | 0.79336 | 0.0075948 | 417.14 | 1 | 0.038544 | 0.42857 | 0 |
| optimizer | reduced_endurance | adaptive | single_multi | 0.11999 | 0.79336 | 0.0075948 | 417.14 | 1 | 0.031931 | 0.42857 | 0 |
| optimizer | reduced_endurance | adaptive | tuned_dual | 0.11999 | 0.79336 | 0.0069008 | 427.63 | 1 | 0.039053 | 0.38095 | 0 |
| replanning | deadline_change | adaptive | ppo_dual | 0.13339 | 1.0015 | 0.013548 | 524.22 | 1 | 0.078567 | 0.45833 | 0 |
| replanning | deadline_change | periodic | ppo_dual | 0.13147 | 0.87653 | 0.0049227 | 503.39 | 2 | 0.053862 | 0.5 | 0 |
| replanning | deadline_change | static | ppo_dual | 0.13147 | 0.87653 | 0.012923 | 503.39 | 0 | 0 | 0.5 | 0 |
| replanning | delayed_vessel | adaptive | ppo_dual | 0.13147 | 0.87653 | 0.020845 | 503.39 | 0 | 0 | 0.28571 | 0 |
| replanning | delayed_vessel | periodic | ppo_dual | 0.13408 | 0.94398 | 0.016511 | 526.42 | 2 | 0.043698 | 0.33333 | 0 |
| replanning | delayed_vessel | static | ppo_dual | 0.13147 | 0.87653 | 0.020845 | 503.39 | 0 | 0 | 0.28571 | 0 |
| replanning | emerging_priority | adaptive | ppo_dual | 0.22299 | 1.3631 | 0.042258 | 902.8 | 1 | 0.04287 | 0.29167 | 0 |
| replanning | emerging_priority | periodic | ppo_dual | 0.22011 | 1.3652 | 0.038014 | 923.79 | 2 | 0.03055 | 0.375 | 0 |
| replanning | emerging_priority | static | ppo_dual | 0.13147 | 0.87653 | 0.012923 | 503.39 | 0 | 0 | 0.5 | 0 |
| replanning | increasing_uncertainty | adaptive | ppo_dual | 0.13159 | 2.9152 | 0.032634 | 874.55 | 1 | 0.053143 | 0.33333 | 0 |
| replanning | increasing_uncertainty | periodic | ppo_dual | 0.12326 | 2.7969 | 0.019703 | 915.2 | 2 | 0.029564 | 0.42857 | 0 |
| replanning | increasing_uncertainty | static | ppo_dual | 0.13147 | 0.87653 | 0.021105 | 503.39 | 0 | 0 | 0.57143 | 0 |
| replanning | information_deficit | adaptive | ppo_dual | 0.13347 | 2.957 | 0.029925 | 915.22 | 2 | 0.10179 | 0.33333 | 0 |
| replanning | information_deficit | periodic | ppo_dual | 0.12352 | 2.8867 | 0.022451 | 902.71 | 2 | 0.057723 | 0.42857 | 0 |
| replanning | information_deficit | static | ppo_dual | 0.13147 | 0.87653 | 0.021105 | 503.39 | 0 | 0 | 0.57143 | 0 |
| replanning | multiple_hotspots | adaptive | ppo_dual | 0.27069 | 1.6628 | 0.049508 | 1060.8 | 1 | 0.05106 | 0.33333 | 0 |
| replanning | multiple_hotspots | periodic | ppo_dual | 0.26327 | 1.5074 | 0.046462 | 1058.9 | 2 | 0.035128 | 0.33333 | 0 |
| replanning | multiple_hotspots | static | ppo_dual | 0.13147 | 0.87653 | 0.0047409 | 503.39 | 0 | 0 | 0.44444 | 0 |
| replanning | reduced_endurance | adaptive | ppo_dual | 0.11999 | 0.79336 | 0.0075948 | 417.14 | 1 | 0.055875 | 0.42857 | 0 |
| replanning | reduced_endurance | periodic | ppo_dual | 0.09877 | 0.78987 | -0.004811 | 414.78 | 1 | 0.044888 | 0.38095 | 0 |
| replanning | reduced_endurance | static | ppo_dual | 0.075418 | 0.53727 | -0.016507 | 326.74 | 0 | 0 | 0.28571 | 0 |
| replanning | sequential_changes | adaptive | ppo_dual | 0.22713 | 2.3826 | 0.053059 | 1047.2 | 2.3333 | 0.073204 | 0.29167 | 0 |
| replanning | sequential_changes | periodic | ppo_dual | 0.2204 | 2.5183 | 0.054256 | 1047.1 | 2 | 0.065478 | 0.375 | 0 |
| replanning | sequential_changes | static | ppo_dual | 0.13147 | 0.87653 | 0.012923 | 503.39 | 0 | 0 | 0.5 | 0 |
| replanning | service_duration | adaptive | ppo_dual | 0.13722 | 0.92402 | 0.024703 | 524.38 | 1 | 0.084519 | 0.52381 | 0 |
| replanning | service_duration | periodic | ppo_dual | 0.13147 | 0.87653 | 0.013105 | 503.39 | 2 | 0.04599 | 0.57143 | 0 |
| replanning | service_duration | static | ppo_dual | 0.13147 | 0.87653 | 0.021105 | 503.39 | 0 | 0 | 0.57143 | 0 |
| replanning | shifting_hotspot | adaptive | ppo_dual | 0.21724 | 1.3868 | 0.04187 | 913.34 | 1 | 0.047667 | 0.29167 | 0 |
| replanning | shifting_hotspot | periodic | ppo_dual | 0.21347 | 1.3652 | 0.034956 | 923.79 | 2 | 0.035337 | 0.375 | 0 |
| replanning | shifting_hotspot | static | ppo_dual | 0.12285 | 0.87653 | 0.008959 | 503.39 | 0 | 0 | 0.5 | 0 |
| replanning | stable | adaptive | ppo_dual | 0.13147 | 0.87653 | 0.021105 | 503.39 | 0 | 0 | 0.57143 | 0 |
| replanning | stable | periodic | ppo_dual | 0.13147 | 0.87653 | 0.013105 | 503.39 | 2 | 0.023848 | 0.57143 | 0 |
| replanning | stable | static | ppo_dual | 0.13147 | 0.87653 | 0.021105 | 503.39 | 0 | 0 | 0.57143 | 0 |
| replanning | vessel_unavailable | adaptive | ppo_dual | 0.10259 | 0.71239 | 0.0016155 | 401.12 | 1 | 0.059075 | 0.42857 | 0 |
| replanning | vessel_unavailable | periodic | ppo_dual | 0.09972 | 0.68864 | -0.0035185 | 390.67 | 1.3333 | 0.025856 | 0.42857 | 0 |
| replanning | vessel_unavailable | static | ppo_dual | 0.09972 | 0.68864 | 0.0018149 | 390.67 | 0 | 0 | 0.42857 | 0 |
