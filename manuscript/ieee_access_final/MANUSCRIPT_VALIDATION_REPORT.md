# Manuscript validation report

## Scope and sources

The manuscript uses the supplied IEEE Access Word template as its base. The attached IEEE Access urban heat island and computer-vision papers informed presentation, and the attached maritime paper informed methodological positioning and the APB comparison. The article’s prose, equations, pseudocode, tables and figures describe the supplied MARIS project. Existing scientific and software artifacts were preserved. Training, optimization experiments and project tests were not rerun.

## Content and scientific checks

| Check | Evidence |
| --- | --- |
| Historical observations | Phase 1 preprocessing audit and monthly exports confirm 616 cells, 505 marine-center cells and 6,060 cell-months. Regional SAR detections and unmatched, matched and unresolved subsets are distinguished from marine retention. Encounter participants are separate from deduplicated events. |
| Static and dynamic counts | The raw CSV files contain 1,704 static evaluations and 153 simulated missions. The principal manuscript comparisons use 1,680 static runs and 108 simulated missions. There are zero recorded constraint violations in these archived static and dynamic files. |
| Benchmarks | Four of five Phase 3 exact benchmarks are certified. The time-limited 42-task comparison identifies incumbent and upper bound separately. Phase 2 benchmarks remain in the supplement as a distinct cohort. |
| Inference | The primary static significance tests use two parent month blocks. Dynamic contrasts use 12 simulated event groups. The reported adaptive differences are 0.01630 and 0.00696 with Holm-adjusted p-values 0.00781 and 0.00293. Adaptive deadline compliance was lower than both controls. |
| Quantitative traceability | 178 ledger records point to actual run files, implementations, manifests, archived tables and figure inputs, with filters and aggregation recorded. |
| References | 21 numbered records are cited in first-appearance order. See the separate verification report. |
| Equations and algorithms | 61 consecutively numbered Office Math equations are editable in the DOCX. Each group has text equation numbering. Four algorithms are editable Word text. |
| Tables and figures | 19 editable scientific tables in the main DOCX and 3 in the supplement. 21 main and 4 supplementary figures are registered. Figure numbers follow first placement. The manuscript PDF uses high-resolution archived artwork. |

The controlled reveal distinguishes 1.12077 expected nats for SPI selection from 0.00139 normalized-activity RMSE improvement for the expected-information selection. The upper bound for the large benchmark does not certify the heuristic gap. Summary diagnostics, original study CSVs and manuscript discussion were reconciled using their respective cohorts.

## Rendering and inspection

LibreOffice Writer rendered the two template-based Word files. Both PDFs are exports of the supplied editable documents. Main PDF has 33 pages. Supplement has 5 pages. Both match the template’s 8 × 10.875 in page size within renderer rounding.

All 38 pages were inspected visually. The final proof incorporates revised figure scales, a sans-serif font substitution, a shortened equation layout and an explicit page start for the comparative-route subsection. The PDF index verifies all 47 figure and table caption locations. Full-width material intentionally retains some page whitespace to keep captions and detailed panels together.

The Office package was checked for native Office Math, consecutive equation numbers, editable Word tables, embedded figures and all eleven numbered article sections. Automated checks on the PDF text found all numbered article sections and figure captions, no blank pages and no replacement-character glyphs. The editable documents retain the supplied page geometry and hierarchy, with Arial used for the template’s sans-serif roles because its Helvetica Neue rendered with an unsuitable serif substitution in this environment. Font and layout differences can change pagination in another editor.

## Pending author verification

Confirm authors, affiliations, funding, acknowledgments and archival data/code statements. The project archive does not identify all historical product delivery dates, a Phase 3 processor model, actual sea-patrol observations or enforcement outcomes. See [author information](AUTHOR_INFORMATION_REQUIRED.md) and [reference verification](REFERENCE_VERIFICATION.md).
