# MARIS manuscript final report

**Uncertainty-Aware Maritime Surveillance via Coverage-Aware Fleet Optimization and Adaptive Dynamic Replanning**

The manuscript retains the user-proposed title. It describes the coverage formulation and adaptive replanning without placing claims about learned control or spatial model superiority in the title.

| Item | Final count |
| --- | ---: |
| Main PDF pages | 33 |
| Supplementary PDF pages | 5 |
| Main narrative words | 9,163 |
| Abstract words | 218 |
| Numbered article sections | 11 |
| Editable numbered equations | 61 |
| Main figures | 21 |
| Supplementary figures | 4 |
| Main scientific tables | 19 |
| Supplementary scientific tables | 3 |
| Formal algorithms | 4 |
| Verified cited references | 21 |

The main figure count includes 18 archived research groups and three MARIS screenshots. The narrative count covers the article prose and pseudocode, with the abstract, headings, bibliography, display equations, captions and table cells excluded. The abstract count is reported separately.

## Conclusions supported by the project

- A causal pipeline combines AIS apparent fishing effort, unmatched SAR detections and encounters with observational uncertainty, contextual predictive priors and explicitly overlapping task footprints. The fleet optimization credits each cell once and supports both exact and heuristic evaluation.
- Four of five Phase 3 benchmarks were certified. PPO–GAT matched both eight-task optima and averaged 2.63% and 3.15% below the certified 22-task optima. The common static mean of 0.32792 compares descriptively with traditional ACO at 0.25475, native adapted APB at 0.32094, and matched single-pheromone ACO at 0.32798.
- The matched simulated mission objectives were 0.01192 for static, 0.02126 for periodic and 0.02822 for adaptive replanning. Adaptive was higher than both controls after multiplicity adjustment and required 37 replans versus 67 for periodic. Deadline compliance was 38.1% for adaptive, 42.5% for periodic and 47.8% for static.
- MARIS integrates evidence and uncertainty exploration, configurable planning, ant and policy diagnostics, archived research outcomes and simulated mission replay.

## Findings with limited support

The static results leave the incremental benefits of dual pheromones, PPO and GAT unresolved. Neighborhood averaging had lower held-out reconstruction error than GAT in the principal spatial comparison. Simulated information and patrol outcomes are conditional on the chosen proxy, assumptions and event library. Field effectiveness, navigation safety, illegal-fishing detection accuracy, geographical transfer and a complete Pareto front require additional evidence. Static monthly inference is limited to two held-out calendar months. The evaluation also lacks physical sensor coverage and original export delivery histories.

## Validation and handoff

LibreOffice Writer rendered the two template-based Word files. Both PDFs are exports of the supplied editable documents. All 38 pages were inspected visually. The final proof incorporates revised figure scales, a sans-serif font substitution, a shortened equation layout and an explicit page start for the comparative-route subsection. The PDF index verifies all 47 figure and table caption locations. Full-width material intentionally retains some page whitespace to keep captions and detailed panels together.

The author list, corresponding author, affiliations, funding and acknowledgments are marked for confirmation. Data and code release details also require author review. See the [author information checklist](AUTHOR_INFORMATION_REQUIRED.md) and [validation report](MANUSCRIPT_VALIDATION_REPORT.md). The study inputs, trained models, software and preserved experimental results were retained.

## Deliverables

- Editable IEEE Access manuscript. [MARIS_IEEE_Access_Manuscript.docx](MARIS_IEEE_Access_Manuscript.docx)
- Main review PDF. [MARIS_IEEE_Access_Manuscript.pdf](MARIS_IEEE_Access_Manuscript.pdf)
- Complete text with math, captions, figures and tables. [MARIS_IEEE_Access_Manuscript.md](MARIS_IEEE_Access_Manuscript.md)
- Editable supplementary material. [MARIS_Supplementary_Material.docx](MARIS_Supplementary_Material.docx)
- Supplementary review PDF. [MARIS_Supplementary_Material.pdf](MARIS_Supplementary_Material.pdf)
- Claim-to-source ledger. [MANUSCRIPT_EVIDENCE_LEDGER.csv](MANUSCRIPT_EVIDENCE_LEDGER.csv)
- Bibliography verification. [REFERENCE_VERIFICATION.md](REFERENCE_VERIFICATION.md)
- Figure and table inventory with provenance. [FIGURE_TABLE_CROSS_REFERENCE.csv](FIGURE_TABLE_CROSS_REFERENCE.csv)
- Content and rendering validation. [MANUSCRIPT_VALIDATION_REPORT.md](MANUSCRIPT_VALIDATION_REPORT.md)
- Submission metadata awaiting author input. [AUTHOR_INFORMATION_REQUIRED.md](AUTHOR_INFORMATION_REQUIRED.md)
- Execution report. [MANUSCRIPT_FINAL_REPORT.md](MANUSCRIPT_FINAL_REPORT.md)
- Original research-profile and MARIS figure assets. [figures/](figures/)
- Full scientific tables and manuscript display variants. [tables/](tables/)
