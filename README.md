# GNN-based deep reinforcement learning for coastal emergency response (Lido di Venezia)

Anonymous code release accompanying a CCAI @ NeurIPS 2026 workshop submission.

Contents: the hourly storm-window environment (bathtub inundation on the DEM, plan-derived action set with legality mask, enforced mandates, outcome-based reward), the heterogeneous Lido graph builder (OSM, ISTAT 2021 census, Tinitaly DEM), the graph-attention actor-critic and PPO trainer, the rule-based baselines with tune-set selection, the event-based tune/test split, the evaluation harness, and the unit tests.

- `src/gnn_drl_ews/` — environment, plan loader and legality evaluator, graph builder, policy, trainer, baselines, evaluation
- `configs/` — Test 1 / Test 2 configurations (`lido_real.yaml` and switches)
- `plans/` — the plan-derived action set (`lido.yaml`) and its schema
- `scripts/` — data pulls (`pull_lido_gis.py`, `pull_lido_census.py`, `ingest_lido_hazards.py`), `build_split.py`, `eval_baselines_v2.py`, `smoke_test.py`
- `tests/` — pytest suite covering environment semantics, legality, reward, split, baselines and evaluation

Data sources are public: ISPRA Diga Sud Lido hourly water levels (1983–2024), ISTAT 2021 census, Tinitaly DEM, OpenStreetMap. Set `DATA_ROOT` to the folder holding the raw downloads. Install with `pip install -e .` and run `pytest tests/`.
