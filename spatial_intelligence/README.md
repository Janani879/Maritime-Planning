# Arabian Sea spatial intelligence

The research runner is `python -m spatial_intelligence.phase1`. See the [project README](../README.md) for stages and paths, [methodology](../METHODOLOGY.md) for equations, and [results](../PHASE1_RESULTS.md) for the measured run.

The research runner preserves the original annual SPI and places its products in `outputs/phase1/<profile>/`. The separate `run_week1`, `train_gat`, `task_generation`, `evaluation` and `generate_figures` modules are archived workflows for the original checkpoint and output layout.

For the Phase 2 handoff, import `load_monthly_tasks` from `spatial_intelligence.phase1_tasks`. It returns a task table and the month’s mapping. The mapping includes candidate cluster membership, geometric footprint and distinct credited rewards.

