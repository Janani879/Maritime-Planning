# Maritime surveillance research

The Arabian Sea Phase 1 runner reconstructs the archived surveillance priority index (SPI), builds monthly observation and hotspot products, compares spatial reconstruction models, and exports information-aware surveillance tasks. The study covers January–December 2022 on a 0.5° grid. The source files and original outputs are under `maritime project/Arabian_Sea_SPI/`.

## Reproduce Phase 1 on Windows

Run from the project root in PowerShell. Use a Python version with supported PyTorch and geospatial wheels.

~~~powershell
python -m pip install -r requirements.txt
python -m spatial_intelligence.phase1 all --profile smoke
python -m spatial_intelligence.phase1 all --profile research
python -m pytest -q
~~~

The profiles separate rapid verification, comparative research with three seeds, and extended evaluation with five seeds. Each profile has its own output directory. Use `--device cpu` to reproduce CPU runs or `--device cuda` for GPU execution. Defaults detect CUDA and bound CPU threads and raw workbook workers. Adjust these with `--threads` and `--workers`.

| Stage | Command |
| --- | --- |
| Raw audit and monthly source products | `python -m spatial_intelligence.phase1 preprocess --profile research` |
| Fit GATv2, GCN and the neural ablations | `python -m spatial_intelligence.phase1 train --profile research` |
| Compare models, export rolling priors and tasks, and run sensitivity | `python -m spatial_intelligence.phase1 evaluate --profile research` |
| Render figures from saved tables | `python -m spatial_intelligence.phase1 figures --profile research` |
| Run all stages | `python -m spatial_intelligence.phase1 all --profile research` |
| Open the local viewer | `python -m streamlit run spatial_intelligence/phase1_viewer.py` |

The runner fingerprints the research configuration, code, device and data audit to resume from completed checkpoints. `--restart` starts fresh model training and `--refresh-data` rebuilds the raw cache. Regional SAR records are cached as Parquet after reading the monthly workbooks. The shared monthly aggregate cache lives under `spatial_intelligence/outputs/phase1/cache/`. To specify another export root, use `--output PATH` for the runner and pass `-- PATH` after the viewer command.

## Products and handoff

Within `spatial_intelligence/outputs/phase1/<profile>/`:

- `monthly_spi.csv`, `annual_spi_baseline.csv`, `monthly_uncertainty.csv`, `temporal_persistence.csv` and `hotspot_threshold_comparison.csv` provide keyed cell observations and evidence.
- `graph_nodes.csv`, `graph_edges.csv`, `node_features.csv` and `spatial_graph.pt` provide the spatial graph and monthly inputs.
- `predictive_information.csv`, `gat_embeddings.csv`, `attention_coefficients.csv` and `checkpoints/` provide spatial estimates, model uncertainty, gain and reproducible model states. January causal SPI and GAT estimates carry explicit no-history handling.
- `comparison.csv`, `robustness.csv`, `ablation.csv`, `observation_reveal.csv`, `task_sensitivity.csv`, `uncertainty_reliability.csv`, and `figures/` contain evaluation and publication artifacts.
- `patrol_tasks.csv` and `task_cell_mapping.csv` provide unique task identities, marine representatives, candidate sets and modeled service rewards.

~~~python
from spatial_intelligence.phase1_tasks import load_monthly_tasks

tasks, cells = load_monthly_tasks("spatial_intelligence/outputs/phase1/research", 12)
credited = cells.loc[cells.reward_eligible]
~~~

`expected_information_gain` in the task export equals the deduplicated service reward in nats. `priority_score` is mean candidate SPI. `priority_mass`, `service_priority_mass` and `cluster_information_gain_nats` capture different aggregation quantities. A solver that models overlapping coverage can use `inside_footprint` and reward the union of visited task cells.

See [audit](PHASE1_AUDIT.md), [methods](METHODOLOGY.md), [results](PHASE1_RESULTS.md), [figure captions](FIGURE_CAPTIONS.md) and [data limitations](DATA_LIMITATIONS.md).

The pre-existing routing and PPO sources remain in `maritime_surveillance/` with their original runner, `run_experiment.py`. Western Pacific evaluation requires region-specific data.

## Phase 2 fleet optimization

The Phase 2 CLI uses the saved Phase 1 research export. It reads monthly cell rewards, raw task footprints, causal GAT embeddings and the archived marine graph. The run produces simulated plans and does not require the raw AIS or SAR datasets.

~~~powershell
python -m pip install -r requirements.txt
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m maritime_surveillance.phase2 all --profile smoke
python -m maritime_surveillance.phase2 all --profile research
python -m maritime_surveillance.phase2 figures --profile research
~~~

The `train` stage fits both PPO representations. The `evaluate` stage loads completed policies and generates comparisons and simulations. The `all` stage also renders the figures. Matching checkpoint and completed experiment stages resume automatically. Use `--restart` for a fresh run or `--config` for alternate fleet, objective, deadline, search and scenario settings. The `extended` profile is available for a larger intentional run.

Results are under `outputs/phase2/v1/<profile>/`. The output directory includes exact certificates and comparisons, route geometry, task assignments, unique covered cells, trail snapshots, policy checkpoints and training histories, plus simulation plans, executed legs and observation updates. The research runner uses February–August for PPO training, September–October for validation and November–December for held-out evaluation.

The dashboard-facing interfaces are `plan_month` and `simulate_month` in `maritime_surveillance.phase2_api`. A fleet specification names each vessel, its marine start and terminal cell IDs, speed in knots and active endurance in hours. The functions return the problem, water graph and structured results. Use the algorithm names listed in `phase2_search.ALGORITHMS` and supply the corresponding SB3 checkpoint for PPO.

The complete test suite includes the original Phase 1 raw-data audit. If its raw data tree is outside the workspace, set `MARITIME_RAW_ROOT` to the actual `Arabian_Sea_SPI` directory before running tests. The command below matches the current folder layout.

~~~powershell
$env:MARITIME_RAW_ROOT = (Resolve-Path '../maritime project/Arabian_Sea_SPI').Path
$phase2TestDir = Join-Path (Resolve-Path outputs).Path ('pytest-phase2-' + [guid]::NewGuid().ToString('N'))
python -m pytest -q --basetemp $phase2TestDir
~~~

See the [Phase 2 audit](PHASE2_AUDIT.md), [Phase 2 results](PHASE2_RESULTS.md) and [figure captions](FIGURE_CAPTIONS.md).


## Phase 3 final research and MARIS

Follow [Reproducibility](REPRODUCIBILITY.md) to resume experiments, generate figures and tables, run all tests, and launch MARIS. The principal outcomes and their limitations are in the [final report](FINAL_PROJECT_REPORT.md). The [final methodology](FINAL_METHODOLOGY.md) and [formal algorithms](ALGORITHMS.md) document the evaluated mechanisms.
