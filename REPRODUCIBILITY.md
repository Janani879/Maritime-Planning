# Reproducing the final research

Run from the workspace root in PowerShell. Phase 3 reads the saved Phase 1 research profile and the Phase 2 reference. It does not need the raw observations for its experiments.

~~~powershell
python -m pip install -r requirements.txt
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
npm.cmd --prefix frontend ci
~~~

## Profiles and restart

~~~powershell
python -m maritime_surveillance.phase3 all --profile smoke
python -m maritime_surveillance.phase3 all --profile research
python -m maritime_surveillance.phase3_supplement --profile research
~~~

The same commands resume completed cases and policies, using the versioned manifests and individual run JSONs. The `train` and `evaluate` stages can be invoked separately. To reproduce in a clean output tree, pass the same `--output outputs/phase3/reproduction` to both modules. Preserve the original source fingerprints. Use `--workers 1` if process spawning is unavailable. The extended profile is optional and should be run deliberately.

~~~powershell
python -m maritime_surveillance.phase3_figures --output outputs/phase3/v1/research --write-captions
python -m maritime_surveillance.phase3_tables --profile research
~~~

The figure renderer reads saved CSV/JSON and disk-cached Natural Earth geometry. The tables command exports CSV and LaTeX and writes `FINAL_TABLES.md` and `FIGURE_MANIFEST.csv`. Missing evidence is recorded in the manifest. This stage has no optimizer training dependency.

## Tests

If the original Arabian Sea raw tree is a sibling of the workspace, set its actual path before running the preserved raw-data tests.

~~~powershell
$env:MARITIME_RAW_ROOT = (Resolve-Path '../maritime project/Arabian_Sea_SPI').Path
$marisTestPath = Join-Path (Resolve-Path outputs).Path ('pytest-phase3-' + [guid]::NewGuid().ToString('N'))
python -m pytest -q --basetemp $marisTestPath
npm.cmd --prefix frontend test
~~~

## Launch MARIS

~~~powershell
npm.cmd --prefix frontend run build
python -m uvicorn maritime_surveillance.phase3_api:app --host 127.0.0.1 --port 8000
~~~

Open http://127.0.0.1:8000. FastAPI serves the built app and API on one origin. For development, run `npm.cmd --prefix frontend run dev` in a second terminal and open the Vite local URL. It proxies API requests to port 8000. Interactive scenarios and job state are local to the running process. The research artifacts remain available across server restarts.

For a demonstration, open **Maritime intelligence**, compare December SPI and information gain, then open **Mission planner** and run fixed dual ACO. Inspect the trail matrices in **Pheromone intelligence**. Review held-out action and validation diagnostics in **PPO controller**. In **Dynamic simulator**, run a mission, advance the simulation, introduce a predefined event and replan the remaining route. Open **Research analytics** to compare the saved experiments and download a figure.

The browser integration script uses local Edge and its DevTools websocket. Start the backend first and set `MARIS_URL` to the local origin. `MARIS_BROWSER` can override the browser executable.

~~~powershell
$env:MARIS_URL = 'http://127.0.0.1:8000'
node frontend/scripts/browser-check.mjs
~~~

