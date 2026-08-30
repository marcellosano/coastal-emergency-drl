# GNN-based deep reinforcement learning for coastal emergency response (Lido di Venezia)

Anonymous code release accompanying a CCAI @ NeurIPS 2026 workshop submission.

Contents: the hourly storm-window environment (bathtub inundation on the DEM, plan-derived action set with legality mask, enforced mandates, outcome-based reward), the heterogeneous Lido graph builder (OSM, ISTAT 2021 census, Tinitaly DEM), the graph-attention actor-critic and PPO trainer, the rule-based baselines with tune-set selection, the event-based tune/test split, the evaluation harness, and the unit tests.

- `src/gnn_drl_ews/` — environment, plan loader and legality evaluator, graph builder, policy, trainer, baselines, evaluation
- `configs/` — Test 1 / Test 2 configurations (`lido_real.yaml` and switches)
- `plans/` — the plan-derived action set (`lido.yaml`) and its schema
- `scripts/` — data pulls (`pull_lido_gis.py`, `pull_lido_census.py`, `ingest_lido_hazards.py`), `build_split.py`, `eval_baselines_v2.py`, `smoke_test.py`
- `tests/` — pytest suite covering environment semantics, legality, reward, split, baselines and evaluation

Data sources are public: ISPRA Diga Sud Lido hourly water levels (1983–2024), ISTAT 2021 census, Tinitaly DEM, OpenStreetMap. Set `DATA_ROOT` to the folder holding the raw downloads. Install with `pip install -e .` and run `pytest tests/`.

## Trained checkpoints and evaluation outputs (`release/`)

- `release/test1/checkpoints/{default,nomsg,wd0.1,wd0.4}/seed-{0..4}_checkpoint.pt` — Test 1 policies (5 seeds each): default reward (w_d = 0.2), no-message-passing ablation (Test 3), and the w_d = 0.1 / 0.4 scenarios. `applied_config_*.yaml` are the exact configurations used.
- `release/test2/checkpoints/{default,nomsg}/seed-{0..4}_checkpoint.pt` — Test 2 policies (emulated forecast error, capped protection); `lido_real_B.yaml` is the Test 2 configuration.
- `release/test{1,2}/eval/` — per-seed tune/test evaluations (JSON) and summaries; `release/test{1,2}/baselines/` — the baseline ladder, the 300-rule grid selection record (`tuned_trigger.json`) and the test tables.

Checkpoints are PyTorch state dicts for the graph-attention actor-critic in `src/gnn_drl_ews/`; load them with the evaluation harness (`eval_baselines_v2.py --checkpoint …`).
