# Phase 3 implementation audit

Phase 1 and Phase 2 research artifacts are source evidence. Phase 3 uses separate modules and versioned outputs. The manifest fingerprints the Phase 2 configuration, saved results and research inputs before evaluation. Original algorithms remain callable through their original runners.

| Question | Evidence and design response |
| --- | --- |
| Early convergence and effective problem size | The five common-objective variants reached their eventual held-out score in a median one ACO iteration and no later than iteration four. The reference fleet had 12 reachable tasks in each test month. Final instances vary reachable candidate count and offshore staging. |
| PPO actions | Mean within-run ranges for GAT PPO were 0.00436 for mixing, 0.00131 and 0.00206 for the evaporation rates. The 256-step checkpoint offers no evidence of effective adaptation. Use validation-only checkpoints, action interventions and fixed, rule and random controls. |
| Reinforcement and resets | Phase 2 multiplies an already normalized marginal reward by quality, then compares the resulting deposit against unnormalized evaporation. Record both scales, saturation and divergence. Compare a bounded, eviction-relative deposit against the frozen rule on validation. |
| Local search | The reference used up to 12 local evaluations in addition to six ant evaluations per iteration. This can mask effects of construction. Use a matched main allowance and separate no, limited and standard local refinement. |
| Baseline fairness | Phase 2 single and dual use the same construction heuristic but different credit and elite modes. Include a joint-memory control with the same refined deposit scale and count every objective evaluation. Native and objective-aligned APB remain separate. |
| Edge credit | Phase 2 grants overlap credit first by vessel index and then by visit order. Each covered cell contributes once to the objective; Phase 3 additionally splits its trail credit among selected covering visits in equal shares. An overlapping cell's credit sums to its original value. |
| Lateness and coverage | The common penalty uses the full candidate count and penalizes unserved priority tasks. This is a scenario normalizer, not a priority-service average. Keep the criterion and report deadline compliance separately. Unique first-visit credit remains the main approximation, without inferred full physical coverage. |
| Training and evaluation budgets | The previous PPO profile used fewer and shorter search episodes. Final training varies scenario size, search length and initial trails while evaluation uses fixed paired budgets and identical weights. |
| GAT signal | Phase 1 neighborhood averaging had lower held-out RMSE than GAT. Compare full causal embeddings, a zero embedding block and inexpensive neighborhood summaries with equal network dimensions. |
| Dynamic attribution | Phase 2 held its optimizer fixed while comparing replanning. The new design also holds replanning fixed while varying the optimizer. Priority, uncertainty and resource shocks remain simulations and use paired seeds. |

The analysis follows RQ1 through RQ6 in the brief. It freezes manifests before opening held-out comparisons, keeps November–December separate from policy selection, and publishes null or unfavorable findings. Data-backed task locations and scores are combined with simulated fleet and operating assumptions. [Phase 1 results](PHASE1_RESULTS.md), [Phase 2 results](PHASE2_RESULTS.md)


## Resume verification

The resumed workspace had no Git metadata. The audit found completed Phase 3 smoke outputs, nine trained research policies, an unfinished final research run and substantial dashboard source. The final runner loaded the existing policy checkpoints. The Vite build required native config loading under the Windows sandbox and UTF-8 JSON without a byte-order mark. The expanded brief added frozen source recombination, ACO, urgency, task-generation, objective-weight, and spatial missingness experiments. Only optional integration features were added to the original Phase 2 simulator and MILP, and the previous output directories were preserved.
