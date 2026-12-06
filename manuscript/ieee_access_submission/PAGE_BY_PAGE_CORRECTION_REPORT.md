# MARIS manuscript correction report

**Intelligent Maritime Surveillance through Uncertainty-Aware Patrol Optimization and Adaptive Replanning**

The revised article is 24 pages. The page numbers below are PDF page positions. The comparison papers were examined as rendered pages for figure hierarchy, mathematical and algorithm composition, caption style, and column flow.

| Previous page | Final location | Correction |
|---|---|---|
| 1 | 1 | Applied the requested title in the IEEE-style title block and checked abstract, author fields and the introduction. |
| 2 | 2–3 | Proofed literature headings, citations and the transition into the study area. |
| 3 | 3 | Reworked the flow of the study-area text, source table, and annual maps. Retained reported quantities and clarified coverage and the distinct role of each source. |
| 4 | 3 | Rebuilt the four-panel annual source figure, standardized map scales and panel lettering, and replaced its caption. |
| 5 | 5 | Redrew the conceptual framework as two evidence pathways that converge at task generation and feed residual planning. |
| 6 | 6 | Rebuilt Eqs. (13)–(21) as native Word mathematics, including native fractions, summations, scripts and right-side numbering. |
| 7 | 7–8 | Clarified the conditional gain–variance relation, panel units and detection limitation. Replaced the task workflow and repositioned Algorithm 1. |
| 8 | 7–8 | Proofed the intact task-generation algorithm, fleet notation table and editable binary cases. |
| 9 | 9 | Preserved the objective and coefficients, stated maximization explicitly, and aligned budget and flow constraints. |
| 10 | 9–10 | Rebuilt the hard/soft service-window cases, feasibility limits, tardiness and coverage activation. |
| 11 | 11–12 | Aligned the resource burden and trail equations, and corrected the transition-probability reference to Eq. (57). |
| 12 | 11–12 | Redrew the ant-colony workflow with PPO parameter control, independent trail updates and an offline exact-validation branch. Kept Algorithm 2 intact. |
| 13 | 12–13 | Proofed the bounded action, reward, ratio and clipped surrogate, then checked Algorithm 3 and its indentation. |
| 14 | 14 | Kept closed-loop pseudocode intact and checked the handoff into experimental setup. |
| 15 | 14–15 | Checked the benchmark table, matching scheme, static and dynamic designs, and research question sequence. |
| 16 | 16 | Replotted the common December 22-task, seed-710 routes with water paths and served footprints. Discussed allocations, distances, priority coverage, information and the objective for this example. |
| 17 | 17 | Kept the matched static table together and updated the static-performance caption. |
| 18 | 18 | Checked MILP certification and time-limited bounds and clarified their plotting symbols. |
| 19 | 19 | Checked the discussion of paired contrasts, interventions and the preserved inferential table. |
| 20 | 20–21 | Revised the paired-results caption and preserved source perturbation and search sensitivity evidence. |
| 21 | 21 | Placed the event walkthrough next to the initial, residual and executed route sequence. |
| 22 | 22 | Replaced the six-panel summary with four matched-policy outcomes. Preserved the deadline trade-off and moved the previous detailed plots to Supplementary Fig. S15. |
| 23 | 23 | Used working MARIS captures for spatial exploration, optimized routes and the mission state before and after a vessel-unavailability event. |
| 24 | 24 | Proofed conclusions, references and the remaining author-supplied fields. |

## Evidence and reproduction

- The research experiments were not rerun. All seven manuscript table bodies match the previous editable source. Figures 1, 3, 6 and 11 use the existing research records. The three methodology diagrams use original schematic artwork.
- Figure 11 shows 108 matched missions across three strategies. Each trace uses the mean of three matched seeds per scenario and strategy. The descriptive percentile intervals jointly resample the 12 scenario groups, with 12,000 bootstrap draws. The original hypothesis tests and effect estimates are retained.
- The platform panels are screenshots of the running application. They show a two-vessel optimization and the updated state after a vessel-unavailability intervention during a replay. This visual demonstration is separate from the benchmark sample.
- The supplementary PDF updates the title, preserves the previous evidence and adds the original dynamic detail panels as vector Figure S15 on page 16. Pages 2–15 match the prior supplement in raster and text comparisons.
- The final PDF was rendered directly from the editable DOCX with LibreOffice Writer. The DOCX contains all 67 numbered native equation displays and all four formal algorithms. Placeholders for authorship, affiliations, correspondence, funding, repository and acknowledgments require author input.
