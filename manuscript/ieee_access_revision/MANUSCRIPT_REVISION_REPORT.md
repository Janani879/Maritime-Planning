# MARIS manuscript revision report

The revised article retains the title *Uncertainty-Aware Maritime Surveillance via Coverage-Aware Fleet Optimization and Adaptive Dynamic Replanning*. The original 33-page article and its supplement remain in `manuscript/ieee_access_final/`. This revision edits presentation and scientific explanation using the archived MARIS data, code, model outputs and experiment records.

## Scientific and editorial changes

- Replaced the literature table and ten short subsections with linked discussions of surveillance evidence, routing and spatial learning, and information acquisition in changing missions. **Novelty in Our Approach** distinguishes the implemented contribution from hypotheses about optimizer superiority.
- Expanded the methodology around its interfaces. The article explains how support flags, past-month scales, masked reconstruction and Gaussian uncertainty contribute to task footprints. It also explains why data support, modeled gain and held-out proxy error measure different quantities.
- Reorganized the operations research formulation into seven subsections. The revised text defines the three binary variables with cases, states index domains, separates objective components, and gives individual numbered constraints for departure, return, flow, assignment, endurance, time windows, timing, subtours, lateness and coverage.
- Replaced the English procedures with four ruled, numbered pseudocode blocks. The pseudocode was checked against `spatial_intelligence/phase1_tasks.py`, `maritime_surveillance/phase3_search.py`, `phase3_ppo.py`, `phase2_dynamic.py` and `phase3_dynamic.py`. The MILP and independent validation descriptions follow `phase2_exact.py` and `phase2_problem.py`.
- Grouped the results around seven scientific questions and interpretations. The article retains the matched static comparisons and their uncertainty, explains what the exact incumbent and bound each establish, and distinguishes paired scenario-level evidence from repeated optimization seeds.
- Preserved the simulation findings and their trade-off. The adaptive strategy improved the charged objective by 0.01630 over static and 0.00696 over periodic. Deadline compliance was 38.1% for adaptive, 42.5% for periodic and 47.8% for static. The article discusses this as a result from simulated missions on historical geography.

## Figure decisions

| Original main figure(s) | Revised location | Reason |
| --- | --- | --- |
| 1, study area and sources | Main Fig. 1 | Retained all four cropped original panels in a shorter strip. |
| 2, original architecture | Main Fig. 2 redesign | Replaced the text-led diagram with four color-coded stages, representative archive outputs and a residual-state feedback arrow. |
| 3, priority and persistence | Supplement Fig. S5 | Preserves monthly patterns while the article explains causality and persistence in prose and equations. |
| 4, uncertainty and gain | Main Fig. 3 and Supplement Fig. S14 | Redrew two saved December fields for single-column reading. The supplement keeps the complete original figure. |
| 5, task generation | Main Fig. 4 workflow and Supplement Fig. S6 | The new workflow shows the handoff, and the supplement preserves the complete clustering and overlap diagnostics. |
| 6, pheromone mechanism | Main Fig. 5 redesign | Replaced the conceptual trail sketch with a focused workflow using archived trails, plans and executed-route examples. |
| 7, spatial models | Supplement Fig. S7 | Preserves full outage and reconstruction evidence. The article retains numbers and interpretation. |
| 8–9, routes and static performance | Main Figs. 6–7 | Retained the main route comparison and distributions for the principal static results. |
| 10, anytime progress | Supplement Fig. S8 | Keeps the matched-budget trajectories with their context. |
| 11, exact validation | Main Fig. 8 | Retained certification, time-limited bounds and heuristic distances. |
| 12–14, trade-offs, trails and PPO | Supplement Figs. S9–S11 | Details remain available alongside the original bound and PPO diagnostics in S2–S3. Negative and inconclusive comparisons remain in the article. |
| 15–16, ablations and sensitivity | Main Fig. 9 and Supplement Fig. S12 | Kept the paired effects and ablations in the article and moved the broader stress and sensitivity panels to the supplement. |
| 17–18, dynamic case and outcomes | Main Figs. 10–11 | Kept the shared-case route progression and the paired scenario outcomes. |
| 19–21, interface | Supplement Fig. S13 and Main Fig. 12 | Preserved the overview in the supplement and combined planning and replay views in the article. |
| Original supplement S1–S4 | Revised supplement S1–S4 | Preserved the four existing diagnostic figures. |

Methodology assets use the archived marine-grid, matched-footprint, trail and route artifacts. The redrawn map thumbnails use the saved Phase 1 cell tables. Contextual images show representative outputs from different stages and need not describe one continuous mission. The diagrams are supplied as 500 DPI PNG, PDF and SVG. Text, arrows and plotted geometry use vector elements in the PDF and SVG, with original raster panels embedded where appropriate.

## Table decisions

| Original main table(s) | Revised location | Reason |
| --- | --- | --- |
| I, literature matrix | Removed from revised documents | Its substantive comparison now appears in the literature narrative. |
| II, data sources | Main Table I and Supplement Table S-XVII | Retained key observational counts and preserved full source detail. |
| III, geometry and task settings | Supplement Table S-V | Moves setup detail out of the study-area narrative. |
| IV, model notation | Main Table II | Supports the rewritten operations research section. |
| V–VII, operating, ACO and learning settings | Supplement Table S-IV | Consolidated into a single parameter table with stage labels and original settings. |
| VIII, held-out cases | Main Table III and Supplement Table S-XIV | Retained the core composition and preserved all archived characteristics. |
| IX–X, reconstruction and controlled reveal | Supplement Tables S-VI–S-VII | Retained the full metrics alongside the article’s numerical discussion. |
| XI and XII, static and exact | Main Tables IV–V and Supplement Tables S-XIII and S-XV | Retained the main method and solver comparisons and preserved the full columns. |
| XIII, weight sensitivity | Supplement Table S-VIII | Supports the trade-off discussion without interrupting it. |
| XIV, paired effects | Main Table VI and Supplement Table S-XVI | Kept the principal contrast estimates in the article. The fuller display and test archive remain available. |
| XV–XVIII, components, sources, hyperparameters and scalability | Supplement Tables S-IX–S-XII | Kept interpretations in the article and detailed controls in the supplement. |
| XIX, matched dynamic performance | Main Table VII | Retained the aggregate strategy comparison and deadline trade-off. |
| Original supplement Tables S-I–S-III | Revised supplement Tables S-I–S-III | Preserved the full paired, sensitivity and event-level archives. |

## Deliverables

- [Revised editable manuscript](MARIS_IEEE_Access_Manuscript_Revised.docx)
- [Revised manuscript PDF](MARIS_IEEE_Access_Manuscript_Revised.pdf)
- [Revised supplementary PDF](MARIS_Supplementary_Material_Revised.pdf)
- [Methodology diagrams and presentation assets](methodology_diagrams/)


## Rendering and verification

The revised template-based Word file rendered to a 24-page article. The revised supplement has 15 pages. Both PDFs were exported directly from editable Word documents in LibreOffice Writer. The article has 67 consecutively numbered display equations in Office Math, four numeric pseudocode blocks, 12 figures and seven tables. The revised supplement has 14 figures and 17 tables. The article retains the 21 existing citations and bibliography entries. Author, funding and data-release placeholders are unchanged.

All 39 revised PDF pages were visually checked. The first render exposed two pseudocode lines that exceeded the right column. Those lines were split, and the final render was checked for equation numbering, caption counts, clipped text, empty pages and table continuation. Compact workflows use a single column. Full-width figures and tables balance around nearby explanations, with original dense figures retained at a legible scale. The report uses the same template-derived Arial and Times New Roman treatment as the earlier draft.

Comparison papers inspected were the 14-page urban heat island article, the 36-page maritime patrol article and the 25-page IV monitoring article supplied in this turn. Figures 1–3 on pp. 4–5 of the UHI article informed the use of compact staged workflows with concrete images. The maritime formulation and IV monitoring pseudocode informed constraint structure and algorithm typography. The content and example graphics in those papers were used as reference material.

The archived rows were checked without rerunning the research. The static and dynamic archives have 1,704 and 153 rows, respectively. The matched dynamical comparison has 36 missions per strategy. Recomputed means are 0.01192 for static, 0.02126 for periodic and 0.02822 for adaptive. Deadline compliance remains 47.8%, 42.5% and 38.1%, respectively. The matched static findings remain inconclusive on superiority of the more complex search variants.

