"""Instance B (notes/STATUS.md [ccai-v2-instance-B-prereg] as amended by
[ccai-v2-instance-B-prereg-v2]).

Config switches, all OFF by default so instance A is unchanged:
  1. hazards.forecast_error   forecast emulator = ONE coherent perturbed
                              surface (single AR(1) error series over absolute
                              hours, sigma 2/4/6 cm at 1/6/12 h interpolated,
                              smooth peak bias -5 cm * clip((true-100)/20, 0, 1));
                              replicas: seeded from (window start, config seed)
  2. plan.action_caps         deploy_sandbags <= 2 per episode
     plan.no_stack_sandbags   a zone can be sandbagged once
  3. plan.mask_mandates_when_enforced  issue_alert / full_evacuation masked out
                              under enforced mandates (B only)
  (thresholds.transit_risk    code path kept + tested, but DROPPED from B)

Covered:
  (a) instance-A regression — all-monitor and evacuate-ASAP on 22 Nov 2022
      under configs/lido_real.yaml reproduce the per-step rewards AND reward
      components captured from the pre-instance-B code (hard-coded below)
  (b) forecast emulator — zero when disabled; coherence (max_12h >= max_6h >=
      forecast_tide at every step; at sigma = 0 / bias = 0 all equal the true
      values); smooth bias (0 at <= 100, -5 at >= 120, monotone between);
      sigma(h) interpolation; replica seeding (same window + seed -> same
      error, different seed -> different, policy-independent; replicas off ->
      seed-independent); AR(1) autocorrelation; wind = current wind under the
      emulator; the true tide, inundation and reward are unaffected; the
      per-node forecast depth follows the perturbed forecast; enforced
      mandates trigger on the perturbed forecast
  (c) sandbag cap — a policy that always deploys sandbags when legal deploys
      exactly 2 under B and 5 under A; no-stack: two deployments never land on
      the same zone (A stacks all five on the lowest zone); an agent that
      ignores the mask past the cap gets a free no-op; protected zones are
      observed with exposure 0
  (d) transit risk — an in-transit zone whose junction is flooded counts as
      exposed only when the flag is on (unit case on the synthetic graph; a
      constructed dynamic case on the real graph; and the documented fact
      that on the pinned Lido graph no zone uses the only road that floods)
  (e) mandate masking — issue_alert / full_evacuation never legal under B
      (reset and every step), still legal under A; the tiered comparator
      falls through to its discretionary branches under B
  (f) configs/lido_real_B.yaml loads, flags on, transit risk OFF, everything
      else equal to lido_real.yaml; eval_baselines_v2 reference selection

Real-Lido tests skip when the caches are absent; the synthetic tests run
everywhere.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest
import torch

from gnn_drl_ews.baselines.rule_based import (
    build_all_monitor_policy_fn,
    build_evacuate_asap_policy_fn,
    build_tiered_static_policy_fn,
)
from gnn_drl_ews.config import load_config
from gnn_drl_ews.env import (
    EWSEnv,
    FORECAST_ERROR_DEFAULTS,
    PEAK_BIAS_RAMP_START_CM,
    PEAK_BIAS_RAMP_WIDTH_CM,
)
from gnn_drl_ews.plan.effects import IN_TRANSIT_EVACUATED

REPO_ROOT = Path(__file__).resolve().parent.parent
REAL_CFG = REPO_ROOT / "configs" / "lido_real.yaml"
B_CFG = REPO_ROOT / "configs" / "lido_real_B.yaml"
SYNTH_CFG = REPO_ROOT / "configs" / "lido_synthetic.yaml"

SEVERE_WINDOW = "2022-11-22 00:00:00"      # 177 cm peak (test-severe)
OTHER_WINDOW = "1992-12-07 23:00:00"       # 157 cm peak (test-severe)

ALERT_CM, FULL_EVAC_CM = 110.0, 150.0
DATUM_CM = 23.56
ROAD_IMPASSABLE_CM = 30.0
PEAK_BIAS_CM = -5.0
SIGMAS = {1: 2.0, 6: 4.0, 12: 6.0}
RHO = 0.8
FE_B = {"enabled": True, "sigma_1h": 2.0, "sigma_6h": 4.0, "sigma_12h": 6.0,
        "rho": 0.8, "peak_bias_cm": -5.0, "replicas": True}
SCRIPTS = REPO_ROOT / "scripts"

REAL_AVAILABLE = (REPO_ROOT / "data" / "cache" / "lido" / "census" / "sezioni_lido.gpkg").exists()
needs_real = pytest.mark.skipif(not REAL_AVAILABLE, reason="real Lido caches not built")

V2_COMPONENT_KEYS = {
    "harm", "displaced", "displaced_total", "cost", "connectivity", "compliance",
    "unsafe_pop", "evacuated_pop", "displaced_needless_pop", "depth_max",
    "resource_cost", "safety",
}

# ---------------------------------------------------------------------------
# (a) Reference values captured from the pre-instance-B code (2026-08-29):
# all-monitor and evacuate-ASAP on 22 Nov 2022 under configs/lido_real.yaml,
# env.reset_cached(seed=0), one entry per step: (action_id, reward,
# info["reward_components"]). Regenerate ONLY if instance A is deliberately
# changed — that is a paper-level decision, not a refactor.
# ---------------------------------------------------------------------------
REF_A: dict[str, list[tuple[str, float, dict[str, float]]]] = {
    'all_monitor': [
        ('monitor', 0.0, {'harm': 0.0, 'displaced': 0.0, 'displaced_total': 0.0, 'cost': 0.0, 'connectivity': 1.0, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 0.0, 'displaced_needless_pop': 0.0, 'depth_max': 0.0, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', 0.0, {'harm': 0.0, 'displaced': 0.0, 'displaced_total': 0.0, 'cost': 0.0, 'connectivity': 1.0, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 0.0, 'displaced_needless_pop': 0.0, 'depth_max': 0.0, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', 0.0, {'harm': 0.0, 'displaced': 0.0, 'displaced_total': 0.0, 'cost': 0.0, 'connectivity': 1.0, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 0.0, 'displaced_needless_pop': 0.0, 'depth_max': 0.0, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', 0.0, {'harm': 0.0, 'displaced': 0.0, 'displaced_total': 0.0, 'cost': 0.0, 'connectivity': 1.0, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 0.0, 'displaced_needless_pop': 0.0, 'depth_max': 0.0, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', 0.0, {'harm': 0.0, 'displaced': 0.0, 'displaced_total': 0.0, 'cost': 0.0, 'connectivity': 1.0, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 0.0, 'displaced_needless_pop': 0.0, 'depth_max': 0.0, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.25224847105065124, {'harm': 0.06531061785370249, 'displaced': 0.9346892659847437, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 0.7407407164573669, 'compliance': 0.0, 'unsafe_pop': 1029.4913330078125, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 14733.5078125, 'depth_max': 26.04840850830078, 'resource_cost': 0.0, 'safety': -1029.4913330078125}),
        ('monitor', -0.14342095962081897, {'harm': 0.0, 'displaced': 0.7171047981040948, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 0.7407407164573669, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 11303.7236328125, 'depth_max': 56.04840850830078, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.09385336868196535, {'harm': 0.0, 'displaced': 0.4692668434098267, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 0.7407407164573669, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 7397.0537109375, 'depth_max': 62.04840850830078, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.09255396385659581, {'harm': 0.0, 'displaced': 0.462769819282979, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 0.7407407164573669, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 7294.64111328125, 'depth_max': 79.04840850830078, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.08393472079997458, {'harm': 0.0, 'displaced': 0.41967360399987286, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 0.7407407164573669, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 6615.3154296875, 'depth_max': 81.04840850830078, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.09385336868196535, {'harm': 0.0, 'displaced': 0.4692668434098267, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 0.7407407164573669, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 7397.0537109375, 'depth_max': 64.04840850830078, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.18693785319694875, {'harm': 0.0, 'displaced': 0.9346892659847437, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 0.7407407164573669, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 14733.5078125, 'depth_max': 24.04840850830078, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.2, {'harm': 0.0, 'displaced': 1.0, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 0.7407407164573669, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 15763.0009765625, 'depth_max': 1.0484085083007812, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.2, {'harm': 0.0, 'displaced': 1.0, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 1.0, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 15763.0009765625, 'depth_max': 0.0, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.2, {'harm': 0.0, 'displaced': 1.0, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 1.0, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 15763.0009765625, 'depth_max': 0.0, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.2, {'harm': 0.0, 'displaced': 1.0, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 1.0, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 15763.0009765625, 'depth_max': 0.0, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.2, {'harm': 0.0, 'displaced': 1.0, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 1.0, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 15763.0009765625, 'depth_max': 0.0, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.2, {'harm': 0.0, 'displaced': 1.0, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 1.0, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 15763.0009765625, 'depth_max': 0.0, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.2, {'harm': 0.0, 'displaced': 1.0, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 0.7407407164573669, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 15763.0009765625, 'depth_max': 7.048408508300781, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.2, {'harm': 0.0, 'displaced': 1.0, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 0.7407407164573669, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 15763.0009765625, 'depth_max': 5.048408508300781, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.2, {'harm': 0.0, 'displaced': 1.0, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 0.7407407164573669, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 15763.0009765625, 'depth_max': 0.0, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.2, {'harm': 0.0, 'displaced': 1.0, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 1.0, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 15763.0009765625, 'depth_max': 0.0, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.2, {'harm': 0.0, 'displaced': 1.0, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 1.0, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 15763.0009765625, 'depth_max': 0.0, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.2, {'harm': 0.0, 'displaced': 1.0, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 1.0, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 15763.0009765625, 'depth_max': 0.0, 'resource_cost': 0.0, 'safety': -0.0}),
    ],
    'evacuate_asap': [
        ('assisted_evacuation', -0.0230621235707405, {'harm': 0.0, 'displaced': 0.06531061785370249, 'displaced_total': 0.06531061785370249, 'cost': 0.2, 'connectivity': 1.0, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 1029.4913330078125, 'displaced_needless_pop': 1029.4913330078125, 'depth_max': 0.0, 'resource_cost': 1.0, 'safety': -0.0}),
        ('assisted_evacuation', -0.026037508844540716, {'harm': 0.0, 'displaced': 0.08018754422270356, 'displaced_total': 0.08018754422270356, 'cost': 0.2, 'connectivity': 1.0, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 1263.996337890625, 'displaced_needless_pop': 1263.996337890625, 'depth_max': 0.0, 'resource_cost': 1.0, 'safety': -0.0}),
        ('assisted_evacuation', -0.0401545512437557, {'harm': 0.0, 'displaced': 0.15077275621877848, 'displaced_total': 0.15077275621877848, 'cost': 0.2, 'connectivity': 1.0, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 2376.631103515625, 'displaced_needless_pop': 2376.631103515625, 'depth_max': 0.0, 'resource_cost': 1.0, 'safety': -0.0}),
        ('assisted_evacuation', -0.06657902798861531, {'harm': 0.0, 'displaced': 0.2828951399430765, 'displaced_total': 0.2828951399430765, 'cost': 0.2, 'connectivity': 1.0, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 4459.2763671875, 'displaced_needless_pop': 4459.2763671875, 'depth_max': 0.0, 'resource_cost': 1.0, 'safety': -0.0}),
        ('assisted_evacuation', -0.07422931641310718, {'harm': 0.0, 'displaced': 0.3211465820655358, 'displaced_total': 0.3211465820655358, 'cost': 0.2, 'connectivity': 1.0, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 5062.23388671875, 'displaced_needless_pop': 5062.23388671875, 'depth_max': 0.0, 'resource_cost': 1.0, 'safety': -0.0}),
        ('monitor', -0.18693785319694875, {'harm': 0.0, 'displaced': 0.9346892659847437, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 0.7407407164573669, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 14733.5078125, 'depth_max': 26.04840850830078, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.14342095962081897, {'harm': 0.0, 'displaced': 0.7171047981040948, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 0.7407407164573669, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 11303.7236328125, 'depth_max': 56.04840850830078, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.09385336868196535, {'harm': 0.0, 'displaced': 0.4692668434098267, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 0.7407407164573669, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 7397.0537109375, 'depth_max': 62.04840850830078, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.09255396385659581, {'harm': 0.0, 'displaced': 0.462769819282979, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 0.7407407164573669, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 7294.64111328125, 'depth_max': 79.04840850830078, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.08393472079997458, {'harm': 0.0, 'displaced': 0.41967360399987286, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 0.7407407164573669, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 6615.3154296875, 'depth_max': 81.04840850830078, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.09385336868196535, {'harm': 0.0, 'displaced': 0.4692668434098267, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 0.7407407164573669, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 7397.0537109375, 'depth_max': 64.04840850830078, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.18693785319694875, {'harm': 0.0, 'displaced': 0.9346892659847437, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 0.7407407164573669, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 14733.5078125, 'depth_max': 24.04840850830078, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.2, {'harm': 0.0, 'displaced': 1.0, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 0.7407407164573669, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 15763.0009765625, 'depth_max': 1.0484085083007812, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.2, {'harm': 0.0, 'displaced': 1.0, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 1.0, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 15763.0009765625, 'depth_max': 0.0, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.2, {'harm': 0.0, 'displaced': 1.0, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 1.0, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 15763.0009765625, 'depth_max': 0.0, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.2, {'harm': 0.0, 'displaced': 1.0, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 1.0, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 15763.0009765625, 'depth_max': 0.0, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.2, {'harm': 0.0, 'displaced': 1.0, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 1.0, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 15763.0009765625, 'depth_max': 0.0, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.2, {'harm': 0.0, 'displaced': 1.0, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 1.0, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 15763.0009765625, 'depth_max': 0.0, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.2, {'harm': 0.0, 'displaced': 1.0, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 0.7407407164573669, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 15763.0009765625, 'depth_max': 7.048408508300781, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.2, {'harm': 0.0, 'displaced': 1.0, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 0.7407407164573669, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 15763.0009765625, 'depth_max': 5.048408508300781, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.2, {'harm': 0.0, 'displaced': 1.0, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 0.7407407164573669, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 15763.0009765625, 'depth_max': 0.0, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.2, {'harm': 0.0, 'displaced': 1.0, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 1.0, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 15763.0009765625, 'depth_max': 0.0, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.2, {'harm': 0.0, 'displaced': 1.0, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 1.0, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 15763.0009765625, 'depth_max': 0.0, 'resource_cost': 0.0, 'safety': -0.0}),
        ('monitor', -0.2, {'harm': 0.0, 'displaced': 1.0, 'displaced_total': 1.0, 'cost': 0.0, 'connectivity': 1.0, 'compliance': 0.0, 'unsafe_pop': 0.0, 'evacuated_pop': 15763.0009765625, 'displaced_needless_pop': 15763.0009765625, 'depth_max': 0.0, 'resource_cost': 0.0, 'safety': -0.0}),
    ],
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _cfg(path: Path, window: str | None = None) -> dict:
    cfg = load_config(path)
    if window is not None:
        cfg["hazards"]["mode"] = "named_event"
        cfg["hazards"]["named_event"] = window
    return cfg


def _real_env(path: Path = REAL_CFG, window: str = SEVERE_WINDOW, **overrides: Any) -> EWSEnv:
    """Real-Lido env on a named window. `overrides` are (section, key) pairs
    written as section__key=value."""
    cfg = _cfg(path, window)
    for k, v in overrides.items():
        section, key = k.split("__", 1)
        cfg[section][key] = v
    return EWSEnv(cfg)


def _rollout(
    env: EWSEnv,
    policy_fn: Callable,
    *,
    seed: int = 0,
    cached: bool = True,
    post_reset: Callable[[EWSEnv], None] | None = None,
) -> list[dict[str, Any]]:
    """Run one episode; per step return the action id, reward, the state
    AFTER the step and the info dict (plus the state the agent acted on)."""
    rng = np.random.default_rng(seed)
    graph, state, mask = env.reset_cached(seed=seed) if cached else env.reset(seed=seed)
    if post_reset is not None:
        post_reset(env)
        graph, state, mask = env.graph, dict(env.state), mask
    steps: list[dict[str, Any]] = []
    done = False
    while not done:
        seen = dict(state)
        a = int(policy_fn(graph, state, mask, rng))
        graph, state, reward, done, info = env.step(a)
        steps.append({
            "action": env.plan.actions[a].id,
            "reward": float(reward),
            "state_seen": seen,
            "state": dict(state),
            "info": info,
            "mask_before": mask,
        })
        mask = info["mask"]
    return steps


def _sandbags_when_legal(plan) -> Callable:
    """Selects deploy_sandbags whenever the mask allows it, else monitor."""
    sb = plan.action_ids.index("deploy_sandbags")
    mon = plan.action_ids.index("monitor")

    def policy_fn(graph, state, mask, rng) -> int:
        return sb if bool(mask[sb]) else mon

    return policy_fn


def _col(graph, node_type: str, attr: str) -> int:
    return list(graph[node_type].feature_names).index(attr)


def _zone_junctions(graph) -> dict[int, int]:
    ei = graph[("residential", "uses", "road")].edge_index
    out: dict[int, int] = {}
    for s, d in zip(ei[0].tolist(), ei[1].tolist()):
        out.setdefault(int(s), int(d))
    return out


# ---------------------------------------------------------------------------
# (a) instance-A regression
# ---------------------------------------------------------------------------

@needs_real
@pytest.mark.parametrize("policy_name", ["all_monitor", "evacuate_asap"])
def test_instance_a_regression_against_pre_instance_b_reference(policy_name):
    env = _real_env()
    # Every instance-B switch is OFF under lido_real.yaml.
    assert env.forecast_error_enabled is False
    assert env.action_caps == {}
    assert env.no_stack_sandbags is False
    assert env.transit_risk is False
    assert env.mask_mandates_when_enforced is False

    builder = {"all_monitor": build_all_monitor_policy_fn,
               "evacuate_asap": build_evacuate_asap_policy_fn}[policy_name]
    steps = _rollout(env, builder(env.plan), seed=0)
    ref = REF_A[policy_name]
    assert len(steps) == len(ref) == 24
    for k, (step, (ref_action, ref_reward, ref_components)) in enumerate(zip(steps, ref)):
        assert step["action"] == ref_action, f"step {k}: action {step['action']} != {ref_action}"
        assert step["reward"] == pytest.approx(ref_reward, abs=1e-6), f"step {k}: reward"
        comp = step["info"]["reward_components"]
        assert set(comp) == set(ref_components) == V2_COMPONENT_KEYS, f"step {k}: component keys"
        for key, ref_val in ref_components.items():
            assert float(comp[key]) == pytest.approx(ref_val, abs=1e-6), f"step {k}: {key}"
    assert sum(s["reward"] for s in steps) == pytest.approx(sum(r for _, r, _ in ref), abs=1e-6)


@needs_real
def test_instance_a_exposure_column_untouched_and_no_action_counts():
    """Under instance A the no-stack machinery never writes the exposure
    column and there are no capped actions to count."""
    env = _real_env()
    graph, _, _ = env.reset_cached(seed=0)
    exp_col = _col(graph, "residential", "exposure")
    before = graph["residential"].x[:, exp_col].clone()
    steps = _rollout(env, _sandbags_when_legal(env.plan), seed=0)
    after = env.graph["residential"].x[:, exp_col]
    assert torch.equal(before, after)
    assert all(s["info"]["action_counts"] == {} for s in steps)
    assert all(s["info"]["transit_exposed_pop"] == 0.0 for s in steps)


# ---------------------------------------------------------------------------
# (b) forecast emulator
# ---------------------------------------------------------------------------

def _expected_bias(true_cm: float) -> float:
    return PEAK_BIAS_CM * float(np.clip((true_cm - PEAK_BIAS_RAMP_START_CM) / PEAK_BIAS_RAMP_WIDTH_CM, 0.0, 1.0))


def _load_script(name: str):
    """Import scripts/<name>.py as a module (main() is guarded)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"_script_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_forecast_error_defaults_are_prereg_v2():
    assert FORECAST_ERROR_DEFAULTS == {"enabled": False, "sigma_1h": 2.0, "sigma_6h": 4.0, "sigma_12h": 6.0,
                                       "rho": 0.8, "peak_bias_cm": -5.0, "replicas": True}
    assert (PEAK_BIAS_RAMP_START_CM, PEAK_BIAS_RAMP_WIDTH_CM) == (100.0, 20.0)


@needs_real
def test_forecast_error_zero_when_disabled():
    env = _real_env()
    steps = _rollout(env, build_all_monitor_policy_fn(env.plan), seed=0)
    tide = env.hazards["tide"]
    for step in steps:
        info, state = step["info"], step["state"]
        assert set(info["forecast_error"]) == {"forecast_tide", "forecast_max_6h", "forecast_max_12h"}
        assert all(v == 0.0 for v in info["forecast_error"].values())
        assert info["forecast_true"]["forecast_tide"] == state["forecast_tide"]
        t = int(state["t"])
        assert state["forecast_tide"] == float(tide[min(t + 1, env.T - 1)])
        assert state["forecast_max_12h"] == float(np.max(tide[t + 1:min(t + 12, env.T - 1) + 1]))
    assert env._forecast_z is None
    assert env.forecast_path == {}


def test_sigma_interpolates_between_knots_and_extrapolates_flat():
    cfg = _cfg(SYNTH_CFG)
    cfg["hazards"]["forecast_error"] = dict(FE_B)
    env = EWSEnv(cfg)
    assert env.forecast_error_sigma == {1: 2.0, 6: 4.0, 12: 6.0}
    got = env._sigma_at_lead(np.array([1, 3, 6, 9, 12, 20, 0.5]))
    assert np.allclose(got, [2.0, 2.8, 4.0, 5.0, 6.0, 6.0, 2.0])
    assert env.forecast_lead_max == 12
    # No knots configured -> zero error everywhere.
    cfg2 = _cfg(SYNTH_CFG)
    cfg2["hazards"]["forecast_error"] = {"enabled": True, "sigma_1h": None, "sigma_6h": None, "sigma_12h": None}
    env2 = EWSEnv(cfg2)
    assert np.all(env2._sigma_at_lead(np.array([1, 6, 12])) == 0.0)
    with pytest.raises(ValueError):
        cfg3 = _cfg(SYNTH_CFG)
        cfg3["hazards"]["forecast_error"] = {"enabled": True, "sigma_6h": -1.0}
        EWSEnv(cfg3)


@needs_real
def test_forecast_surface_is_coherent_at_every_step():
    """One perturbed path -> forecast_max_12h >= forecast_max_6h >= forecast_tide
    at every step, and the maxima are the maxima OF the path the env exposes."""
    for window in (SEVERE_WINDOW, OTHER_WINDOW):
        env = _real_env(B_CFG, window=window)
        steps = _rollout(env, build_all_monitor_policy_fn(env.plan), seed=0)
        seen_noise = False
        for step in steps:
            st = step["state"]
            assert st["forecast_max_12h"] >= st["forecast_max_6h"] - 1e-9 >= st["forecast_tide"] - 2e-9
            t = int(st["t"])
            path = env.forecast_path if t == steps[-1]["state"]["t"] else None
            if step["info"]["forecast_error"]["forecast_tide"] != 0.0:
                seen_noise = True
        assert seen_noise
        # The live path at the final hour reproduces the state exactly.
        path = env.forecast_path
        t = env.t
        ks = sorted(path)
        assert ks[0] == t + 1 and ks[-1] == min(t + 12, env.T - 1)
        assert env.state["forecast_tide"] == pytest.approx(path[t + 1])
        assert env.state["forecast_max_6h"] == pytest.approx(max(path[k] for k in ks if k <= t + 6))
        assert env.state["forecast_max_12h"] == pytest.approx(max(path.values()))


@needs_real
def test_forecast_surface_equals_truth_at_zero_sigma_and_zero_bias():
    fe = dict(FE_B, sigma_1h=0.0, sigma_6h=0.0, sigma_12h=0.0, peak_bias_cm=0.0)
    env = _real_env(REAL_CFG, hazards__forecast_error=fe)
    env_a = _real_env(REAL_CFG)
    steps = _rollout(env, build_all_monitor_policy_fn(env.plan), seed=0)
    steps_a = _rollout(env_a, build_all_monitor_policy_fn(env_a.plan), seed=0)
    assert env._forecast_z is not None
    for sb, sa in zip(steps, steps_a):
        for key in ("forecast_tide", "forecast_max_6h", "forecast_max_12h"):
            assert sb["state"][key] == pytest.approx(sa["state"][key], abs=1e-6)
            assert sb["info"]["forecast_error"][key] == pytest.approx(0.0, abs=1e-6)
        assert sb["reward"] == pytest.approx(sa["reward"], abs=1e-6)


@needs_real
def test_peak_bias_is_smooth_zero_below_100_full_above_120_monotone_between():
    """sigma = 0 isolates the bias: forecast_tide - true = bias(true(t+1)),
    with bias(x) = -5 * clip((x - 100)/20, 0, 1); the maxima are the maxima of
    the biased path (true + bias is monotone in true, slope 0.75)."""
    fe = dict(FE_B, sigma_1h=0.0, sigma_6h=0.0, sigma_12h=0.0)
    seen = {"zero": False, "full": False, "ramp": False}
    for window in (SEVERE_WINDOW, OTHER_WINDOW):
        env = _real_env(B_CFG, hazards__forecast_error=fe, window=window)
        steps = _rollout(env, build_all_monitor_policy_fn(env.plan), seed=0)
        for step in steps:
            for key in ("forecast_tide", "forecast_max_6h", "forecast_max_12h"):
                true_v = step["info"]["forecast_true"][key]
                err = step["info"]["forecast_error"][key]
                assert err == pytest.approx(_expected_bias(true_v), abs=1e-6), (key, true_v, err)
                if true_v <= 100.0:
                    assert err == 0.0
                    seen["zero"] = True
                elif true_v >= 120.0:
                    assert err == pytest.approx(PEAK_BIAS_CM, abs=1e-6)
                    seen["full"] = True
                else:
                    assert PEAK_BIAS_CM < err < 0.0
                    seen["ramp"] = True
    assert all(seen.values()), seen
    # Monotone (non-increasing) in the true value, linear on the ramp.
    xs = np.linspace(80.0, 140.0, 61)
    b = np.array([_expected_bias(x) for x in xs])
    assert np.all(np.diff(b) <= 1e-12)
    assert _expected_bias(110.0) == pytest.approx(-2.5)


@needs_real
def test_replica_seeding_same_window_and_seed_same_error_policy_independent():
    """replicas: true (B): the error series depends on (window start, config
    seed) only — same seed + window -> identical z for two envs / two
    policies; a different seed -> a different replica; a different window
    -> a different draw; re-reset with the same seed reproduces."""
    env1 = _real_env(B_CFG)
    env2 = _real_env(B_CFG)
    env3 = _real_env(B_CFG, window=OTHER_WINDOW)
    assert env1.forecast_error_replicas is True
    s1 = _rollout(env1, build_all_monitor_policy_fn(env1.plan), seed=0)
    s2 = _rollout(env2, build_evacuate_asap_policy_fn(env2.plan), seed=0)
    assert np.array_equal(env1._forecast_z, env2._forecast_z)
    for a, b in zip(s1, s2):
        assert a["info"]["forecast_error"] == b["info"]["forecast_error"]
        assert a["info"]["forecast_true"] == b["info"]["forecast_true"]
    z0 = env1._forecast_z.copy()
    env2.reset_cached(seed=1)
    assert not np.array_equal(z0, env2._forecast_z)          # another replica
    env3.reset_cached(seed=0)
    assert not np.array_equal(z0, env3._forecast_z)          # another window
    env1.reset_cached(seed=0)
    assert np.array_equal(z0, env1._forecast_z)              # reproducible
    assert z0.shape == (max(env1.T, env1.episode_steps + 1 + 12),)


@needs_real
def test_replica_seeding_matches_run_eval_k_seeds():
    """run_eval composes env_seed from (k, window, n) and calls
    env.reset_cached(seed=env_seed): the same k gives the same replica for
    every policy; different k -> different replicas."""
    from gnn_drl_ews.eval.run_eval import _compose_seed
    env = _real_env(B_CFG)
    zs = []
    for k in range(3):
        env.reset_cached(seed=_compose_seed(k, SEVERE_WINDOW, 0))
        zs.append(env._forecast_z.copy())
    assert not np.array_equal(zs[0], zs[1]) and not np.array_equal(zs[1], zs[2])
    env.reset_cached(seed=_compose_seed(1, SEVERE_WINDOW, 0))
    assert np.array_equal(zs[1], env._forecast_z)


@needs_real
def test_replicas_off_is_seed_independent():
    env = _real_env(B_CFG, hazards__forecast_error=dict(FE_B, replicas=False))
    assert env.forecast_error_replicas is False
    env.reset_cached(seed=0)
    z0 = env._forecast_z.copy()
    env.reset_cached(seed=123)
    assert np.array_equal(z0, env._forecast_z)
    env_b = _real_env(B_CFG)
    env_b.reset_cached(seed=0)
    assert not np.array_equal(z0, env_b._forecast_z)         # a different key space


def test_forecast_error_synthetic_fallback_seed_is_config_seed():
    """Without hazards['_meta'] (synthetic) the emulator seeds from the
    config seed: same seed -> same series, different seed -> different."""
    cfg = _cfg(SYNTH_CFG)
    cfg["hazards"]["forecast_error"] = {"enabled": True}
    env = EWSEnv(copy.deepcopy(cfg))
    env.reset(seed=3)
    assert "_meta" not in env.hazards
    a = env._forecast_z.copy()
    env.reset(seed=3)
    assert np.array_equal(a, env._forecast_z)
    env.reset(seed=4)
    assert not np.array_equal(a, env._forecast_z)
    assert a.shape == (max(env.T, env.episode_steps + 1 + 12),)


@needs_real
def test_forecast_error_ar1_positive_unit_variance_and_sigma_scaling():
    """Pool z over many real windows (mixture sampling, graph cached): unit
    variance, lag-1 autocorrelation clearly positive (rho = 0.8); the 12-h
    error at hour 0 (bias removed) has std ~ sigma_12h = 6 cm."""
    cfg = _cfg(B_CFG)               # hazards.mode: mixture (inherited)
    env = EWSEnv(cfg)
    zs: list[np.ndarray] = []
    err12: list[float] = []
    starts: set[str] = set()
    for seed in range(60):
        env.reset(seed=seed, cache_graph=True)
        starts.add(env.hazards["_meta"]["window_start"])
        zs.append(env._forecast_z.copy())
        k = 12
        true_k = float(env.hazards["tide"][k])
        err12.append(env.forecast_path[k] - true_k - _expected_bias(true_k))
    assert len(starts) >= 40, "expected many distinct windows"
    pooled = np.concatenate(zs)
    assert abs(float(np.std(pooled)) - 1.0) < 0.15
    num = sum(float(np.sum(z[1:] * z[:-1])) for z in zs)
    den = sum(float(np.sum(z * z)) for z in zs)
    assert num / den > 0.6
    assert abs(float(np.std(err12)) - SIGMAS[12]) < 2.0, float(np.std(err12))


@needs_real
def test_forecast_wind_is_current_wind_under_emulator_and_next_hour_under_a():
    env_b = _real_env(B_CFG)
    env_a = _real_env(REAL_CFG)
    steps_b = _rollout(env_b, build_all_monitor_policy_fn(env_b.plan), seed=0)
    steps_a = _rollout(env_a, build_all_monitor_policy_fn(env_a.plan), seed=0)
    wind = env_b.hazards["wind_wave"]
    assert np.array_equal(wind, env_a.hazards["wind_wave"])
    assert env_b.state is not None
    for sb, sa in zip(steps_b, steps_a):
        t = int(sb["state"]["t"])
        assert sb["state"]["forecast_wind_wave"] == float(wind[min(t, env_b.T - 1)])
        assert sa["state"]["forecast_wind_wave"] == float(wind[min(t + 1, env_a.T - 1)])
    # Reset state too.
    _, st_b, _ = env_b.reset_cached(seed=0)
    _, st_a, _ = env_a.reset_cached(seed=0)
    assert st_b["forecast_wind_wave"] == float(wind[0]) and st_a["forecast_wind_wave"] == float(wind[1])


@needs_real
def test_forecast_error_true_values_and_tide_unaffected():
    env_b = _real_env(B_CFG)
    env_a = _real_env(REAL_CFG)
    steps_b = _rollout(env_b, build_all_monitor_policy_fn(env_b.plan), seed=0)
    steps_a = _rollout(env_a, build_all_monitor_policy_fn(env_a.plan), seed=0)
    assert np.array_equal(env_a.hazards["tide"], env_b.hazards["tide"])
    tide = env_b.hazards["tide"]
    for sa, sb in zip(steps_a, steps_b):
        t = int(sb["state"]["t"])
        assert sb["info"]["tide"] == sa["info"]["tide"] == float(tide[min(t, env_b.T - 1)])
        for key in ("forecast_tide", "forecast_max_6h", "forecast_max_12h"):
            true_v = sb["info"]["forecast_true"][key]
            assert true_v == sa["state"][key]              # true == instance-A forecast
            err = sb["info"]["forecast_error"][key]
            assert sb["state"][key] == pytest.approx(true_v + err, abs=1e-6)


@needs_real
def test_forecast_error_perturbs_node_forecast_depth_but_not_inundation():
    """forecast_water_level follows the PERTURBED 1-h forecast; water_level
    (inundation), road flooding and the modeled depth follow the TRUE tide.
    The reward can still differ from instance A — only through the timing of
    the enforced mandates, which trigger on the perturbed forecast — so the
    exposure is compared up to the first mandate trigger of either env and
    the physical state at every step."""
    env_b = _real_env(REAL_CFG, hazards__forecast_error={"enabled": True})
    env_a = _real_env(REAL_CFG)
    steps_b = _rollout(env_b, build_all_monitor_policy_fn(env_b.plan), seed=0)
    steps_a = _rollout(env_a, build_all_monitor_policy_fn(env_a.plan), seed=0)
    graph = env_b.graph
    elev_col, fwl_col, wl_col = (_col(graph, "residential", a)
                                 for a in ("elevation", "forecast_water_level", "water_level"))
    # Final-hour check of the node features (graph is the live object).
    elev = graph["residential"].x[:, elev_col]
    state = steps_b[-1]["state"]
    expected_fwl = torch.clamp(float(state["forecast_tide"]) - DATUM_CM - elev, min=0.0)
    assert torch.allclose(graph["residential"].x[:, fwl_col], expected_fwl)
    true_fwl = torch.clamp(steps_b[-1]["info"]["forecast_true"]["forecast_tide"] - DATUM_CM - elev, min=0.0)
    assert torch.allclose(env_a.graph["residential"].x[:, fwl_col], true_fwl)
    assert torch.equal(graph["residential"].x[:, wl_col], env_a.graph["residential"].x[:, wl_col])
    # Physical state identical at every step (only the observation changed);
    # exposure and reward identical until a mandate fires in either env.
    first_trigger = min(ms["trigger_step"] for env in (env_a, env_b) for ms in env._mandate_state.values())
    assert first_trigger >= 1
    for sa, sb in zip(steps_a, steps_b):
        assert sb["info"]["tide"] == sa["info"]["tide"]
        assert sb["info"]["reward_components"]["depth_max"] == sa["info"]["reward_components"]["depth_max"]
        assert sb["info"]["roads_flooded"] == sa["info"]["roads_flooded"]
        if int(sb["state"]["t"]) < first_trigger:
            assert sb["reward"] == pytest.approx(sa["reward"], abs=1e-6)
            assert sb["info"]["reward_components"]["unsafe_pop"] == sa["info"]["reward_components"]["unsafe_pop"]
    # Every env-level difference is a mandate-timing difference.
    trig_a = {m: ms["trigger_step"] for m, ms in env_a._mandate_state.items()}
    trig_b = {m: ms["trigger_step"] for m, ms in env_b._mandate_state.items()}
    if trig_a == trig_b:
        for sa, sb in zip(steps_a, steps_b):
            assert sb["reward"] == pytest.approx(sa["reward"], abs=1e-6)


@needs_real
def test_enforced_mandates_trigger_on_perturbed_forecast():
    env = _real_env(B_CFG)
    steps = _rollout(env, build_all_monitor_policy_fn(env.plan), seed=0)
    ms = env._mandate_state
    assert {"issue_alert", "full_evacuation"} <= set(ms)
    for mid, threshold in (("issue_alert", ALERT_CM), ("full_evacuation", FULL_EVAC_CM)):
        trig = int(ms[mid]["trigger_step"])
        step = steps[trig - 1]                     # step k advances to hour k+1
        assert int(step["state"]["t"]) == trig
        perturbed = step["state"]["forecast_tide"]
        assert ms[mid]["forecast_tide"] == perturbed
        assert perturbed >= threshold
        assert step["info"]["mandates"]["forecast_tide"] == perturbed
        # The perturbed value is what triggered, not the true one.
        assert perturbed != step["info"]["forecast_true"]["forecast_tide"]
        # No earlier hour had the perturbed forecast over the threshold.
        for earlier in steps[:trig - 1]:
            assert earlier["state"]["forecast_tide"] < threshold


# ---------------------------------------------------------------------------
# (c) sandbag cap + no-stack
# ---------------------------------------------------------------------------

@needs_real
def test_sandbag_cap_two_under_b_five_under_a_and_no_stack():
    env_a = _real_env(REAL_CFG)
    env_b = _real_env(B_CFG)
    steps_a = _rollout(env_a, _sandbags_when_legal(env_a.plan), seed=0)
    steps_b = _rollout(env_b, _sandbags_when_legal(env_b.plan), seed=0)
    sb_idx = env_b.plan.action_ids.index("deploy_sandbags")

    applied_a = [s for s in steps_a if s["action"] == "deploy_sandbags" and s["info"]["applied"]]
    applied_b = [s for s in steps_b if s["action"] == "deploy_sandbags" and s["info"]["applied"]]
    assert len(applied_a) == 5
    assert len(applied_b) == 2
    assert steps_b[-1]["info"]["action_counts"] == {"deploy_sandbags": 2}
    assert steps_b[-1]["state"]["resources"] == 3.0
    assert steps_a[-1]["state"]["resources"] == 0.0

    # Instance A stacks every bag on the same (lowest) zone; B never repeats.
    targets_a = [int(s["info"]["target_idx"]) for s in applied_a]
    targets_b = [int(s["info"]["target_idx"]) for s in applied_b]
    assert len(set(targets_a)) == 1
    assert len(set(targets_b)) == 2
    assert targets_b[0] == targets_a[0]            # first bag: same lowest zone

    # After the cap the action is masked out for the rest of the episode.
    last_applied = max(i for i, s in enumerate(steps_b) if s["action"] == "deploy_sandbags")
    for s in steps_b[last_applied:]:
        assert not bool(s["info"]["mask"][sb_idx])
    for s in steps_b[:last_applied]:
        assert bool(s["mask_before"][sb_idx])

    # Protected zones are observed with exposure 0; every other zone keeps
    # its build-time exposure (identical to instance A's column).
    exp_col = _col(env_b.graph, "residential", "exposure")
    exp_b = env_b.graph["residential"].x[:, exp_col]
    exp_a = env_a.graph["residential"].x[:, exp_col]
    for z in range(exp_b.shape[0]):
        if z in targets_b:
            assert exp_b[z].item() == 0.0
        else:
            assert exp_b[z].item() == exp_a[z].item() > 0.0
    lft_col = _col(env_b.graph, "residential", "local_flood_threshold")
    lft = env_b.graph["residential"].x[:, lft_col]
    for z in targets_b:
        assert lft[z].item() == pytest.approx(90.0 + 40.0)


@needs_real
def test_cap_ignored_mask_is_free_noop():
    env = _real_env(B_CFG)
    sb = env.plan.action_ids.index("deploy_sandbags")
    env.reset_cached(seed=0)
    for _ in range(2):
        _, state, _, _, info = env.step(sb)
        assert info["applied"] is True
    assert state["resources"] == 3.0
    assert env._action_counts["deploy_sandbags"] == 2
    _, state, _, _, info = env.step(sb)          # agent ignores the mask
    assert info["applied"] is False
    assert info["trace"]["reason"] == "action cap reached"
    assert info["resource_cost_charged"] == 0.0
    assert info["reward_components"]["cost"] == 0.0
    assert state["resources"] == 3.0
    assert info["action_counts"] == {"deploy_sandbags": 2}
    assert not bool(info["mask"][sb])


@needs_real
def test_no_stack_without_cap_spreads_five_bags_over_five_zones():
    env = _real_env(B_CFG, plan__action_caps={})
    steps = _rollout(env, _sandbags_when_legal(env.plan), seed=0)
    applied = [s for s in steps if s["action"] == "deploy_sandbags" and s["info"]["applied"]]
    assert len(applied) == 5
    targets = [int(s["info"]["target_idx"]) for s in applied]
    assert len(set(targets)) == 5
    assert steps[-1]["info"]["action_counts"] == {}


def test_action_caps_validated_against_plan():
    cfg = _cfg(SYNTH_CFG)
    cfg["plan"]["action_caps"] = {"not_an_action": 1}
    with pytest.raises(ValueError):
        EWSEnv(cfg)


def test_sandbag_cap_and_no_stack_on_synthetic_graph():
    """Runs without the real caches: cap 2 + no-stack on the synthetic graph."""
    cfg = _cfg(SYNTH_CFG)
    cfg["plan"]["action_caps"] = {"deploy_sandbags": 2}
    cfg["plan"]["no_stack_sandbags"] = True
    env = EWSEnv(cfg)
    steps = _rollout(env, _sandbags_when_legal(env.plan), seed=0, cached=False)
    applied = [s for s in steps if s["action"] == "deploy_sandbags" and s["info"]["applied"]]
    assert len(applied) == 2
    assert len({int(s["info"]["target_idx"]) for s in applied}) == 2
    assert steps[-1]["info"]["action_counts"] == {"deploy_sandbags": 2}


# ---------------------------------------------------------------------------
# (d) transit risk
# ---------------------------------------------------------------------------

def test_transit_risk_unit_case_synthetic():
    """Synthetic graph, state set by hand: a dry zone with people in transit
    whose junction is flooded is exposed iff the flag is on."""
    cfg = _cfg(SYNTH_CFG)
    env = EWSEnv(cfg)
    graph, _, _ = env.reset(seed=0)
    res, road = graph["residential"], graph["road"]
    zone = 0
    junction = _zone_junctions(graph)[zone]
    evac_col = _col(graph, "residential", "evacuated")
    wl_col = _col(graph, "residential", "water_level")
    pop_col = _col(graph, "residential", "population")
    road_wl_col = _col(graph, "road", "water_level")
    # Dry zone, in transit, junction flooded; every other zone dry and home.
    res.x[:, wl_col] = 0.0
    res.x[:, evac_col] = 0.0
    res.x[zone, evac_col] = IN_TRANSIT_EVACUATED
    road.x[:, road_wl_col] = 0.0
    road.x[junction, road_wl_col] = ROAD_IMPASSABLE_CM
    pop = float(res.x[zone, pop_col].item())
    assert pop > 0

    env.transit_risk = False
    assert env._residential_stats()["unsafe_pop"] == 0.0
    assert env._transit_exposed_pop() == 0.0
    env.transit_risk = True
    assert env._residential_stats()["unsafe_pop"] == pytest.approx(pop)
    assert env._transit_exposed_pop() == pytest.approx(pop)
    # Junction just below the flood depth -> not exposed.
    road.x[junction, road_wl_col] = ROAD_IMPASSABLE_CM - 0.5
    assert env._residential_stats()["unsafe_pop"] == 0.0
    # Fully evacuated (landed) -> not in transit -> not exposed.
    road.x[junction, road_wl_col] = ROAD_IMPASSABLE_CM
    res.x[zone, evac_col] = 1.0
    assert env._residential_stats()["unsafe_pop"] == 0.0
    # Home (not evacuated) -> the transit rule does not apply.
    res.x[zone, evac_col] = 0.0
    assert env._residential_stats()["unsafe_pop"] == 0.0


@needs_real
def test_transit_risk_dynamic_case_real_graph():
    """Constructed case on the real graph: lower junction road 7 (used by
    eight zones) to road 0's elevation so it floods at hours 6-13 of 22 Nov
    2022. At hour 6 every zone is in transit (the enforced full evacuation
    triggered at that hour lands at hour 7): under A only the inundated
    zone counts; with transit_risk the zones using road 7 count too."""
    def lower_road_7(env: EWSEnv) -> None:
        road = env.graph["road"]
        elev_col = _col(env.graph, "road", "elevation")
        road.x[7, elev_col] = road.x[0, elev_col]

    env_a = _real_env(REAL_CFG)
    env_b = _real_env(REAL_CFG, thresholds__transit_risk=True)
    steps_a = _rollout(env_a, build_all_monitor_policy_fn(env_a.plan), seed=0, post_reset=lower_road_7)
    steps_b = _rollout(env_b, build_all_monitor_policy_fn(env_b.plan), seed=0, post_reset=lower_road_7)
    graph = env_b.graph
    pop = graph["residential"].x[:, _col(graph, "residential", "population")]
    users_of_7 = [z for z, r in _zone_junctions(graph).items() if r == 7]
    assert len(users_of_7) >= 2
    hour6_a, hour6_b = steps_a[5], steps_b[5]
    assert hour6_a["info"]["hazard_idx"] == hour6_b["info"]["hazard_idx"] == 6
    assert "full_evacuation" in hour6_b["info"]["mandates_auto"]
    assert 7 in hour6_b["info"]["roads_flooded"]
    transit_pop = float(pop[users_of_7].sum().item())
    unsafe_a = hour6_a["info"]["reward_components"]["unsafe_pop"]
    unsafe_b = hour6_b["info"]["reward_components"]["unsafe_pop"]
    assert hour6_a["info"]["transit_exposed_pop"] == 0.0
    assert hour6_b["info"]["transit_exposed_pop"] == pytest.approx(transit_pop)
    inundated_users = [z for z in users_of_7
                       if graph["residential"].x[z, _col(graph, "residential", "elevation")].item()
                       <= 122.0 - DATUM_CM - 20.0]
    assert inundated_users == []                   # none of them is inundated at 122 cm
    assert unsafe_b == pytest.approx(unsafe_a + transit_pop)
    assert unsafe_a > 0.0                          # zone 7 (72 cm) is inundated at hour 6
    # Hour 7: the evacuation landed -> nobody in transit -> no transit exposure.
    assert steps_b[6]["info"]["transit_exposed_pop"] == 0.0
    assert steps_b[6]["info"]["reward_components"]["unsafe_pop"] == steps_a[6]["info"]["reward_components"]["unsafe_pop"]
    # The extra exposure reaches the reward.
    assert steps_b[5]["reward"] < steps_a[5]["reward"]


@needs_real
def test_transit_risk_inert_on_pinned_lido_graph_severe_window():
    """Documents the pinned-graph geometry (2026-08-29): the only junction
    that floods on 22 Nov 2022 is road 0 (37 cm) and no residential zone
    uses it (zones attach to roads 1/3/5/6/7 at 143-235 cm), so the transit
    rule cannot fire on this window with the unmodified graph. If this test
    starts failing the graph changed — re-read the instance-B pre-registration."""
    env_a = _real_env(REAL_CFG)
    env_b = _real_env(REAL_CFG, thresholds__transit_risk=True)
    graph, _, _ = env_a.reset_cached(seed=0)
    assert 0 not in set(_zone_junctions(graph).values())
    steps_a = _rollout(env_a, build_all_monitor_policy_fn(env_a.plan), seed=0)
    steps_b = _rollout(env_b, build_all_monitor_policy_fn(env_b.plan), seed=0)
    flooded = set()
    for sa, sb in zip(steps_a, steps_b):
        flooded.update(sb["info"]["roads_flooded"])
        assert sb["info"]["transit_exposed_pop"] == 0.0
        assert sb["reward"] == pytest.approx(sa["reward"], abs=1e-6)
    assert flooded == {0}


# ---------------------------------------------------------------------------
# (e) mandate masking under enforced mandates
# ---------------------------------------------------------------------------

@needs_real
def test_mandates_masked_under_b_but_legal_under_a():
    """B (plan.mask_mandates_when_enforced): issue_alert / full_evacuation are
    never legal — not at reset, not at any step, whatever the forecast — yet
    the env still auto-applies them. A: full_evacuation becomes legal when the
    forecast crosses 150 cm (issue_alert is consumed by the auto-fire first)."""
    env_b = _real_env(B_CFG)
    env_a = _real_env(REAL_CFG)
    assert env_b.mask_mandates_when_enforced is True and env_b.mandate_mode == "enforced"
    ia, fe = (env_b.plan.action_ids.index(a) for a in ("issue_alert", "full_evacuation"))
    _, _, mask0 = env_b.reset_cached(seed=0)
    assert not bool(mask0[ia]) and not bool(mask0[fe])
    steps_b = _rollout(env_b, build_all_monitor_policy_fn(env_b.plan), seed=0)
    for s in steps_b:
        assert not bool(s["mask_before"][ia]) and not bool(s["mask_before"][fe])
        assert not bool(s["info"]["mask"][ia]) and not bool(s["info"]["mask"][fe])
    assert {"issue_alert", "full_evacuation"} <= set(env_b._mandate_state)
    assert all(ms["auto_applied"] for ms in env_b._mandate_state.values())
    steps_a = _rollout(env_a, build_all_monitor_policy_fn(env_a.plan), seed=0)
    assert any(bool(s["info"]["mask"][fe]) for s in steps_a)
    # Same masking, synthetic graph (no real caches needed for the mechanism).


def test_mandate_masking_only_in_enforced_mode_synthetic():
    from gnn_drl_ews.env import compute_mask
    for mode, expect_masked in (("enforced", True), ("shaped", False), ("legacy", False)):
        cfg = _cfg(SYNTH_CFG)
        cfg["plan"]["mandate_mode"] = mode
        cfg["plan"]["mask_mandates_when_enforced"] = True
        env = EWSEnv(cfg)
        graph, state, mask = env.reset(seed=0)
        raw = compute_mask(graph, env.plan, state)
        ia, fe = (env.plan.action_ids.index(a) for a in ("issue_alert", "full_evacuation"))
        if expect_masked:
            assert not bool(mask[ia]) and not bool(mask[fe])
        else:
            assert bool(mask[ia]) == bool(raw[ia]) and bool(mask[fe]) == bool(raw[fe])
        # every other action untouched
        for i, aid in enumerate(env.plan.action_ids):
            if aid not in ("issue_alert", "full_evacuation"):
                assert bool(mask[i]) == bool(raw[i])
    cfg = _cfg(SYNTH_CFG)
    cfg["plan"]["mask_mandates_when_enforced"] = False
    env = EWSEnv(cfg)
    graph, state, mask = env.reset(seed=0)
    assert torch.equal(mask, compute_mask(graph, env.plan, state))


@needs_real
def test_tiered_policy_falls_through_to_discretionary_branches_under_b():
    """On the 177-cm window the tiered rule (τ1=110, τ2=130, τe=150, qe=1)
    fires bag 1, bag 2 and one assisted evacuation on the 12-h forecast max
    and never selects a mandate (masked); the env still auto-applies both."""
    env = _real_env(B_CFG)
    fn = build_tiered_static_policy_fn(env.plan, 110.0, 130.0, 150.0, 1)
    steps = _rollout(env, fn, seed=0)
    chosen = [s["action"] for s in steps]
    assert "issue_alert" not in chosen and "full_evacuation" not in chosen
    assert chosen.count("deploy_sandbags") == 2
    assert chosen.count("assisted_evacuation") == 1
    assert steps[-1]["info"]["action_counts"] == {"deploy_sandbags": 2}
    assert len(env._mandate_state) == 2
    # Each firing happened at a step whose 12-h forecast max was over its threshold.
    for s, thr in zip((s for s in steps if s["action"] != "monitor"), (110.0, 130.0, 150.0)):
        assert s["state_seen"]["forecast_max_12h"] >= thr


# ---------------------------------------------------------------------------
# (f) config + eval-script reference selection
# ---------------------------------------------------------------------------

def test_lido_real_b_config_flags_on_everything_else_equal():
    a = load_config(REAL_CFG)
    b = load_config(B_CFG)
    assert b["scenario"] == "lido_real_B" and a["scenario"] == "lido_real"
    assert a["hazards"]["forecast_error"]["enabled"] is False
    assert b["hazards"]["forecast_error"] == FE_B
    assert a["plan"]["action_caps"] == {} and b["plan"]["action_caps"] == {"deploy_sandbags": 2}
    assert a["plan"]["no_stack_sandbags"] is False and b["plan"]["no_stack_sandbags"] is True
    assert a["plan"]["mask_mandates_when_enforced"] is False and b["plan"]["mask_mandates_when_enforced"] is True
    # Transit risk is DROPPED from instance B (prereg-v2 §3): off in both.
    assert a["thresholds"]["transit_risk"] is False and b["thresholds"]["transit_risk"] is False

    a2, b2 = copy.deepcopy(a), copy.deepcopy(b)
    for cfg in (a2, b2):
        cfg.pop("scenario")
        cfg["hazards"].pop("forecast_error")
        cfg["plan"].pop("action_caps")
        cfg["plan"].pop("no_stack_sandbags")
        cfg["plan"].pop("mask_mandates_when_enforced")
    assert a2 == b2


def test_default_config_switches_off():
    """default.yaml carries the new keys with their OFF values, so every
    scenario that extends it (instance A included) is unchanged."""
    d = load_config(REPO_ROOT / "configs" / "default.yaml")
    assert d["hazards"]["forecast_error"] == dict(FE_B, enabled=False)
    assert d["plan"]["action_caps"] == {}
    assert d["plan"]["no_stack_sandbags"] is False
    assert d["plan"]["mask_mandates_when_enforced"] is False
    assert d["thresholds"]["transit_risk"] is False


def test_eval_baselines_v2_reference_selection_and_tiered_helpers():
    eb = _load_script("eval_baselines_v2")
    from gnn_drl_ews.baselines.rule_based import TIERED_STATIC_GRID, tiered_static_name
    inf = float("inf")
    # reference = the tune-selected rule with the higher tune return; exact tie -> one-threshold
    r = eb.choose_reference(("static_sandbag_t120_q1_h12", -0.30), ("static_tiered_t110_130_e150_q1_h12", -0.25))
    assert (r["family"], r["name"], r["tune_return"]) == ("tiered", "static_tiered_t110_130_e150_q1_h12", -0.25)
    assert set(r["candidates"]) == {"one_threshold", "tiered"}
    r = eb.choose_reference(("static_sandbag_t120_q1_h12", -0.25), ("static_tiered_t110_130_e150_q1_h12", -0.25))
    assert r["family"] == "one_threshold"
    r = eb.choose_reference(("static_sandbag_t120_q1_h12", -0.20), ("static_tiered_t110_130_e150_q1_h12", -0.25))
    assert r["family"] == "one_threshold"
    assert eb.choose_reference(None, ("x", -1.0))["family"] == "tiered"
    assert eb.choose_reference(("x", None), ("y", -1.0))["family"] == "tiered"
    assert eb.choose_reference(None, None) is None
    # tiered helpers
    assert eb._norm_tiered_key((110, 130, inf, 2)) == (110.0, 130.0, inf, 2, 12)
    assert eb._tiered_label((110.0, inf, 150.0, 1, 12)) == "τ1=110, τ2=inf, τe=150, qe=1, h=12"
    blk = eb._selected_tiered_block((110.0, inf, 150.0, 2, 12))
    assert blk == {"family": "tiered", "tau1_cm": 110.0, "tau2_cm": None, "tau2_never": True,
                   "tau_e_cm": 150.0, "tau_e_never": False, "q_e": 2, "horizon": 12,
                   "name": "static_tiered_t110_inf_e150_q2_h12"}
    assert eb._wanted_tiered(None, TIERED_STATIC_GRID) == list(TIERED_STATIC_GRID)
    assert eb._wanted_tiered({"tiered"}, TIERED_STATIC_GRID) == list(TIERED_STATIC_GRID)
    one = tiered_static_name(*TIERED_STATIC_GRID[3])
    assert eb._wanted_tiered({one, "all_monitor"}, TIERED_STATIC_GRID) == [TIERED_STATIC_GRID[3]]
    assert eb._wanted_tiered({"all_monitor"}, TIERED_STATIC_GRID) == []
    assert eb._wants_tiered_tuned(None) and eb._wants_tiered_tuned({"static_tiered"})
    assert eb._wants_tiered_tuned({eb.TIERED_TUNED_NAME}) and not eb._wants_tiered_tuned({"all_monitor"})
    assert eb._wants_reference(None) and eb._wants_reference({eb.REFERENCE_NAME}) and not eb._wants_reference({"fixed"})
    # the JSON writer must accept the ∞-bearing blocks (inf -> null)
    import json
    json.dumps(eb.json_safe(blk), allow_nan=False)
    # table renders the tiered block + replica note
    fake = {"mean": {"success": 1.0, "harm_ph": 0.0, "harm_person_hours": 0.0, "displaced_ph": 0.5,
                     "displaced_person_hours": 1234.5, "peak_unsafe_pop": 0.0, "return": -0.1,
                     "plan_compliance": 1.0, "mandates_auto": None, "evac_lead_h": None},
            "n_valid": {"evac_lead_h": 0}, "n_windows": 3}
    md = eb.render_table([("all_monitor", fake)], "unit", 3, tiered_rows=[("static_tiered_t100_100_e130_q1_h12", fake)],
                         k_seeds=5, n_rollouts=1)
    assert "k_seeds=5, n_rollouts=1" in md and "Tiered static grid (1 policies" in md
    assert "averaged over 5 episodes" in md
