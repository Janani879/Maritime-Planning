# Phase 1 execution report

The Arabian Sea Phase 1 research run used the supplied January–December 2022 files. The archive, raw data and existing routing and PPO workflow were preserved. The new runner produces causal and descriptive SPI separately, derives uncertainty from supported observations, trains spatial models chronologically, estimates information under Gaussian patrol observation scenarios, and exports marine task representatives and service footprints.

## Data verification

| Quantity | Recomputed |
| --- | ---: |
| AIS files, SAR files | 12, 12 |
| Study lattice and marine-center cells | 616, 505 |
| Marine cell-months | 6,060 |
| Regional SAR detections | 37,801 |
| Regional unmatched SAR detections | 28,167 |
| Classified matched SAR records | 9,611 |
| SAR records with unresolved categories | 23 |
| Unmatched SAR detections in marine-center cells | 26,134 |
| Encounter participant records / distinct events | 584 / 292 |
| Encounters in marine-center cells | 245 |
| Marine apparent AIS fishing hours | 608,678.0804 |
| Archived annual SPI cells at or above 0.30 | 7 |
| Maximum annual SPI | 0.7686187344 |

The independent annual reconstruction agreed with the archived grid to a maximum absolute difference of 9.93 × 10⁻¹⁷. The Natural Earth land-center test reproduced all 616 archived marine/land labels. Whole-cell area ranges from 2,871.02 to 3,059.09 km². Marine-center filtering excludes 2,033 unmatched detections, 47 events and 39,040.0756 AIS fishing hours in land-centered cells, some of which may be coastal water observations. The raw regional audit found no exact duplicate AIS or SAR observations and no duplicate participant rows. Encounter participant deduplication found no event with participants in different grid cells or months. AIS and SAR had no regional timestamp-to-filename month disagreement. The explicit `unmatched` category was used even when MMSI was populated. Matching scores exceeded 1 in 6,712 regional records and reached 1,524.58. Presence scores in these exports ranged from 0.70003 to approximately 1. The input contains 4,021 AIS, 1,185 SAR and 110 encounter marine cell-months with valid source records. Physical coverage remains unknown. See the generated [raw audit](spatial_intelligence/outputs/phase1/research/data_audit.json) and [data limitations](DATA_LIMITATIONS.md).

## Scientific and mathematical corrections

The reference SPI uses the original 50 km Gaussian procedure and monthly normalization before the annual mean. The separate monthly decision products use masked smoothing, historical maxima, and observation availability flags. Exponential persistence and trend use strictly earlier supported months, with an additional training-percentile benchmark. The graph exports marine node indexing, physical edge distances and connected components. Model training and validation use intentionally withheld valid source values. Retrospective annual SPI is excluded from model inputs. The Gaussian expected information term uses predictive variance plus validation residual evidence. Task rewards use physical-distance geodesic clustering and explicitly assigned service coverage. See [methodology](METHODOLOGY.md).

Across the causal monthly grid, the fixed threshold marked 76 hotspot cell-months and the rolling 90th percentile marked 300. With January–August frozen preprocessing, the fixed threshold marked 22 September–December hotspot cell-months and the training-derived 0.08471 percentile threshold marked 201. [Threshold comparison](spatial_intelligence/outputs/phase1/research/hotspot_threshold_comparison.csv)

## Model configuration and spatial comparison

The research profile used seeds 42, 133 and 251, January–August fitting, September–October model selection, and November–December testing. The GATv2 encoder uses two attention heads of 16 channels each, a distance edge feature and a 16-channel decoder. AdamW used learning rate 0.006, weight decay 0.0001 and a 55-epoch limit with patience 9. The reconstruction protocol used 20% intentional masking and 20 MC dropout passes with dropout 0.15. The graph has 505 nodes and 3,748 directed neighbor edges in one connected component. PyG adds self-loops internally.

Test metrics below pool the three normalized activity targets. Error values are the means and sample standard deviations across the three seeds. Inference refers to both held-out monthly snapshots for a given seed. Source-specific metrics are available separately.

| Model | MAE ± SD | RMSE ± SD | Mean R² | Mean fit time (s) | Mean inference time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical mean | 0.04911 ± 0.00491 | 0.10775 ± 0.02380 | 0.17732 | 0 | 0.39 |
| Neighbors | 0.03699 ± 0.00216 | 0.08629 ± 0.01676 | 0.46727 | 0 | 1.67 |
| Inverse-distance weighting | 0.03811 ± 0.00504 | 0.08774 ± 0.02417 | 0.46020 | 0 | 2.37 |
| GCN | 0.05119 ± 0.00622 | 0.10794 ± 0.02428 | 0.17409 | 0.77 | 2.26 |
| GATv2 | 0.05131 ± 0.00350 | 0.11073 ± 0.02493 | 0.13068 | 1.36 | 4.49 |

Neighborhood averaging had the lowest average error on the standard test masks. The controlled comparison did not support selecting GATv2 for its reconstruction accuracy alone.

The GATv2 fits stopped after 25, 27 and 31 epochs. Standard test masks contained 214 valid target entries per seed. Between 10% and 50% random missingness, mean GATv2 RMSE increased from 0.1068 to 0.1143 and neighbor RMSE from 0.0763 to 0.0932. Under contiguous missingness, GCN scored 0.0818 and 0.1051 at the same endpoints, with GATv2 at 0.0842 and 0.1068. Pooled errors under source-prioritized missingness were nonmonotonic because the hidden sample's source composition changes as the quota widens. Use per-source results to interpret those comparisons.

Retraining without uncertainty features increased mean RMSE from 0.11073 to 0.11922. The source-mask ablation scored 0.11337, the persistence ablation scored 0.11068, and the node-wise encoder scored 0.10767. These differences on two test months do not isolate a generalizable benefit. [Comparison](spatial_intelligence/outputs/phase1/research/comparison.csv), [robustness](spatial_intelligence/outputs/phase1/research/robustness.csv), [ablations](spatial_intelligence/outputs/phase1/research/ablation.csv)

## Observation acquisition and uncertainty reliability

With ten simulated observations, highest expected gain ranked first for analytical variance reduction and highest SPI produced the largest measured proxy reconstruction improvement. Values are means across both test months and three seeds.

| Strategy | Expected gain (nats) | Posterior variance reduction | Held-out RMSE improvement | Candidate priority covered |
| --- | ---: | ---: | ---: | ---: |
| Random | 0.57312 | 0.00555 | 0.00036 | 10.35% |
| Highest SPI | 1.12077 | 0.01329 | 0.00784 | 69.15% |
| Highest observational uncertainty | 0.27637 | 0.00065 | 0.00003 | 0.04% |
| Highest expected information gain | 1.80280 | 0.03718 | 0.00139 | 37.00% |

The variance reduction is calculated under the assumed observation model. Reconstruction improvement was computed separately against held-out records. Mean per-source Spearman correlation between MC standard deviation and error was 0.282 for fishing, 0.056 for SAR and 0.381 for encounters. Observational uncertainty correlations were negative for these samples. Empirical coverage of nominal 90% predictive intervals was 92.1% for fishing, 86.3% for SAR and 50.0% for encounters. These reliability results are limited to the particular test masks and recorded source entries. [Observation reveal](spatial_intelligence/outputs/phase1/research/observation_reveal.csv), [uncertainty reliability](spatial_intelligence/outputs/phase1/research/uncertainty_reliability.csv)

## Surveillance tasks and sensitivity

The archived task table had 5,126 information, 79 priority and five mixed rows. It exported one row per candidate and used a shared label for DBSCAN noise and unassigned cells. In the new model, 4,749 cell-months passed the default information threshold before screening. The uncapped scenario generated 23 aggregated tasks, with a maximum cluster size of 505 and mean monthly serviced area of 1.8%. Broad eligibility and DBSCAN connectivity made the task aggregation too coarse for the assumed service footprint.

The 30-candidate screening configuration exported 306 distinct tasks, including 282 information, 23 priority and one mixed. It retained 310 information candidate cell-months and assigned credit to 1,331 unique marine cell-months. There were 284 isolated tasks. Cluster size had a median of one and a maximum of 18. The mapped footprint serviced 174.47 total nats under the model and covered an average 22.0% of marine grid area per month across the year. Tasks were present February–December, ranging from 12 in August to 33 in May. January has no earlier calibration window or model prior.

Screening caps of 15 and 60 produced 182 and 480 tasks. Decreasing clustering epsilon from 80 km to 55 km increased the count from 306 to 379. Increasing the gain threshold from 0.05 to 0.10 nats yielded 196. Mean cell gain on modeled months was 0.352, 0.121 and 0.034 nats under observation noise variances 0.005, 0.02 and 0.08. The equal and availability-heavy uncertainty weights moved mean absolute observational uncertainty by 0.015 and 0.017, respectively. They left task counts unchanged because the selection thresholds use SPI and model-based gain. [Patrol tasks](spatial_intelligence/outputs/phase1/research/patrol_tasks.csv), [task service mapping](spatial_intelligence/outputs/phase1/research/task_cell_mapping.csv), [sensitivity](spatial_intelligence/outputs/phase1/research/task_sensitivity.csv)

## Outputs, runtime and verification

The runner creates versioned source tables, comparison and scenario results, 27 research checkpoints, 15 publication figures in 300 DPI PNG and PDF, and a local Streamlit viewer. The file layout and exact stage commands are in the [README](README.md). The main implementation comprises `spatial_intelligence/phase1.py`, the other `phase1_*.py` modules, `phase1_config.json`, and modifications to the existing graph builder. Tests are in `tests/test_phase1_research.py`. The root and package READMEs, dependency files and ignore rules were updated.

The uncached raw audit and aggregation took 137.8 seconds. The capped smoke and research runs took 38.4 and 69.2 seconds with the cache. The research run spent 23.1 seconds in comparative experiments, 12.2 in rolling deployment, 6.9 in task and sensitivity export and 18.8 rendering figures. These measurements used Python 3.14.4, PyTorch 2.11.0, PyTorch Geometric 2.8.1 and two CPU threads.

All 20 tests passed with a workspace-local pytest temporary directory. The research artifact check verified all 6,060 cell-month keys, unique credited cell-months, marine task coordinates, task mapping totals, nonnegative gain, posterior variance bounds and 15 PNG/PDF pairs. The local viewer was exercised through Streamlit AppTest. [Runtime and task totals](spatial_intelligence/outputs/phase1/research/run_summary.json), [figure captions](FIGURE_CAPTIONS.md)

~~~powershell
python -m pip install -r requirements.txt
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
python -m spatial_intelligence.phase1 all --profile smoke --device cpu --threads 2
python -m spatial_intelligence.phase1 all --profile research --device cpu --threads 2
python -m spatial_intelligence.phase1 figures --profile research
python -m streamlit run spatial_intelligence/phase1_viewer.py
$phase1TestDir = Join-Path (Resolve-Path outputs).Path ('pytest-phase1-' + [guid]::NewGuid().ToString('N'))
python -m pytest -q --basetemp $phase1TestDir
~~~

## Phase 2 readiness

The research CSV contract and Python loader are ready for a simulated multi-objective routing formulation. The available task fields distinguish intensity, cluster potential, individual service footprints and unique reward eligible cells. Treat the supplied noise, service duration and deadlines as scenario parameters and test routing sensitivity to the information candidate budget. Safe operational routes, vessel performance, multisensor coverage, repeated-year evidence and the dependence of information rewards across cells require further data and validation.

