# Phase 1 audit

The workspace contains the original Arabian Sea SPI scripts, 12 AIS CSVs, 12 SAR workbooks, an encounter workbook, legacy gridded outputs, figures, validation scripts, and a separate spatial-intelligence package. Routing and PPO are downstream consumers. No interactive Phase 1 viewer was present.

| Preserve | Correct or extend |
| --- | --- |
| Arabian Sea lattice, Natural Earth center-based marine mask, and annual SPI artifact | Reproduce the archived annual mean of independently normalized monthly SPI grids and export separate descriptive, causal and experiment-normalized grids. |
| Timestamp-based SAR bins and provider match labels in the original SPI script | Audit raw records, parse workbook contents by timestamp, inspect confidence fields separately, and preserve unsupported coverage as unknown. |
| Encounter participant suffix handling and marine adjacency | Audit event deduplication and alignment, validate graph indices and components, and export distances. |
| Lightweight GATv2 and chronological split | The legacy model used annual SPI in all snapshots and evaluated unmasked data. Recompute features after observation masking, fit on past or training months, and score identical held-out entries for all methods. |
| Task and mapping schema | Replace the heuristic gain and embedding-magnitude adjustment with Gaussian expected information gain. Replace the per-cell task export and shared noise labels with geodesic clusters, marine medoids, and explicit reward coverage. |
| Existing raw files, archived outputs and figures | Place versioned Phase 1 products under the existing spatial-intelligence output structure. |

The workbooks expose detection points, scene identifiers, timestamps and score columns. No acquisition geometry or cell-level coverage metadata was found alongside the raw files. A source record is evidence of availability at the corresponding cell and month. A missing record provides no verified coverage or zero-activity observation. The source exports do not include verified illegal-fishing labels or operational patrol effectiveness data.

Implementation files are under `spatial_intelligence/`. The runner and configuration are `phase1.py` and `phase1_config.json`. The `phase1_data.py`, `phase1_features.py`, `phase1_models.py`, `phase1_experiments.py`, `phase1_tasks.py` and `phase1_exports.py` modules support the revised workflow. The existing `graph_builder.py` gains geographic edge validation and distances. The work also adds figure generation, a local viewer, automated tests, updated requirements, and methods and results documentation. The raw-data audit and historical reconciliation are generated during preprocessing.
