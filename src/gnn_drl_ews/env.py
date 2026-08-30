"""GNN_DRL_EWS environment.

The environment composes:
  - a graph (HeteroData) built from config
  - a hazard trajectory dict (e.g. {"tide": [T], "wind_wave": [T]})
  - a plan (action set + thresholds)

State exposed to the agent / mask:
  state = {
    "t": <int step>,
    "T": <int hazard horizon (>= episode_steps + 1)>,
    "forecast_tide": <float, lookahead 1, cm ZMPS>,   # canonical name in mask DSL
    "forecast_wind_wave": <float, optional>,
    "forecast_max_<h>h": <float, max tide over hours t+1..t+h, cm ZMPS>  # per hazards.forecast_horizons
    "storm_phase": <t / episode_steps, 0..1>,
    "time_remaining": <0..1>,
    "resources": <float>,
    "preparedness": <0/1, set by issue_alert; always present (0.0 at reset)>,
    "flag_<x>": <mirror of global_flag_set effects>,
  }

Hour accounting. The hazard array has `hazards.T` hours (default 37 =
25 + 12 h of forecast horizon) and the episode has `env.episode_steps` (24)
decisions. Reset exposes hour 0; step k (k = 0..23) applies the agent's
action, advances to hour k+1 and scores it. Hours 1..24 are therefore each
scored exactly once (`info["hazard_idx"]`); hours 25..36 only feed the
forecast features.

Order of operations inside `step(action_idx)` (state hour k -> k+1):
  1. compliance signal for the agent's choice (shaped / legacy modes)
  2. queued delayed effects due at this step land (`plan.apply_latency`)
  3. the agent's action is applied (or staged, if it has latency)
  4. hazard advances to hour k+1; water levels, road flooding and edge
     passability are recomputed
  5. mandate obligations are evaluated on the NEW state (`plan.mandate_mode`);
     in `enforced` mode the env auto-applies newly triggered mandates
  6. reward on the new state; mask on the new state

Mandate modes (`plan.mandate_mode`):
  enforced (default) — obligations trigger one-shot from the plan thresholds
      (issue_alert: forecast_tide >= alert_tide; full_evacuation:
      forecast_tide >= full_evac, cm ZMPS as stored in the state). At the
      trigger step the env applies the mandate effect itself, resources
      exempt, independent of the mask; the agent's own action still applies.
      compliance component == 0 and its weight is forced to 0.
  shaped   — same threshold triggers; +1 when the agent picks the mandate
      within COMPLIANCE_K steps of the trigger (inclusive), -1 one-shot when
      the window closes unused, else 0. The mask may still forbid the
      action (resources): that is the agent's problem.
  legacy   — the pre-wave-2 mask-flip detection (false->true transition of
      the mandate's mask bit), kept verbatim for the reward-diagnosis tests.

Reward versions (`reward.version`, see the reward-v2 design spec §2):
  1 (legacy, default) — safety/connectivity/damage/resource_cost weights in
    `reward.weights` (+ optional compliance shaping). Kept verbatim so old
    checkpoints and the reward-diagnosis tests reproduce exactly.
  2 — population-normalised harm/displaced/cost/connectivity/compliance
    terms in `reward.weights_v2`; |r_t| is O(1) by construction.
    displaced_t counts only NEEDLESS displacement: people evacuated
    (evacuated >= 0.5) from a zone that is NOT currently inundated.

Datum + habitability (config-switchable, legacy = 0):
  `hazards.datum_offset_cm`      subtracted from the tide (cm ZMPS) before it
                                 is compared with DEM elevations. The scalar
                                 state `forecast_tide` stays in cm ZMPS (plan
                                 thresholds are ZMPS).
  `thresholds.habitability_depth_cm`  a residential node is *unsafe* iff its
                                 effective depth (after barrier) >= this and it
                                 is not (fully) evacuated. 0 = legacy (any depth > 0).
  `thresholds.road_impassable_depth_cm`  a road node is flooded iff its modeled
                                 depth >= this; edge passability of every
                                 transport edge touching a road is recomputed
                                 every hour as NOT(flooded OR blocked). 0 =
                                 legacy (edge passability only changes via
                                 close_road and is never restored).

Instance B (STATUS [ccai-v2-instance-B-prereg] as amended by
[ccai-v2-instance-B-prereg-v2]; config switches, all OFF by default so
instance A is byte-for-byte unchanged; configs/lido_real_B.yaml turns them on):
  `hazards.forecast_error`   forecast emulator = ONE coherent forecast surface
      (prereg-v2 §1). At reset one AR(1) unit-variance error series z over the
      episode's ABSOLUTE hours (z_0 ~ N(0,1); z_k = rho z_{k-1} +
      sqrt(1-rho^2) eps_k; length >= episode_steps + 12) is drawn from the
      emulator RNG. At hour t the policy sees the perturbed future path
          p_t(k) = true(k) + sigma(k-t) * z_k + bias(k),  k = t+1 .. t+12,
      sigma(h) linearly interpolated between the configured `sigma_<h>h`
      knots (1 h, 6 h, 12 h; flat beyond the last knot) and the SMOOTH peak
      bias bias(k) = peak_bias_cm * clip((true(k) - 100) / 20, 0, 1). Every
      forecast quantity is derived from that path: state["forecast_tide"] =
      p_t(t+1); state["forecast_max_<h>h"] = max p_t(t+1..t+h); the per-node
      `forecast_water_level` feature from p_t(t+1); the enforced-mandate
      trigger reads the perturbed forecast_tide. Hence forecast_max_12h >=
      forecast_max_6h >= forecast_tide always. Future wind is not shown:
      state["forecast_wind_wave"] = the CURRENT wind (hour t) when the
      emulator is on (hour t+1, as in instance A, when off).
      Seeding (`replicas`): sha256 of "<window_start>|<config seed>" when
      `replicas` is true (default) — run_eval's k_seeds therefore give
      distinct forecast replicas per window, identical across policies for
      the same k; sha256 of the window start alone when false (one draw per
      window); config `seed` when the hazard dict carries no `_meta`
      (synthetic). The TRUE tide still drives inundation
      (`_propagate_hazard_to_graph` current level, `_update_road_passability`)
      and the reward. info["forecast_true"] / info["forecast_error"] carry
      the true values and the errors (zeros when disabled).
  `plan.mask_mandates_when_enforced`  (prereg-v2 §4) when `plan.mandate_mode`
      is enforced and this flag is on, issue_alert and full_evacuation are
      masked out of the mask the env returns (reset and step): the mandates
      are the environment's job, so static rules fall through to their
      discretionary branches instead of paying for a redundant evacuation.
  `plan.action_caps`         {action_id: max selections per episode}. The env
      counts the agent's selections of each capped action (only when the
      action actually applied / was queued — a stale-mask no-op does not
      count; env-enforced mandates never count) and masks the action out once
      the cap is reached (post-processing of compute_mask in reset and step;
      an agent that ignores the mask gets a no-op, nothing charged).
  `plan.no_stack_sandbags`   a zone that is already protected — its
      `local_flood_threshold` exceeds thresholds.road_flood_default (a landed
      sandbag) or a deploy_sandbags effect targeting it is pending in the
      latency queue — is not a legal sandbag target. Implemented by zeroing
      the zone's `exposure` feature while protected (the plan precondition is
      `node.exposure > 0`, so compute_mask / select_target skip it and fall
      through to the next-ranked zone) and restoring the build-time value
      otherwise. Side effect, by design: in instance B a protected zone is
      OBSERVED with exposure 0 — a reasonable "this zone is handled" signal.
  `thresholds.transit_risk`  in `_residential_exposure` a zone with people in
      transit (0 < evacuated < 1, the latency hour after an evacuation order)
      counts as exposed with its full population if its junction — the road
      it `uses` (first residential->road edge) — is flooded (depth >=
      road_impassable_depth_cm) that hour, in addition to the normal rule.
      info["transit_exposed_pop"] reports that population.
"""

from __future__ import annotations

import copy
import hashlib
import re
from typing import Any

import numpy as np
import torch
from torch_geometric.data import HeteroData

from .data import build_graph
from .graph.schema import EDGE_FEATURES, feature_index
from .hazards import generate_hazard
from .plan import Plan, load_plan
from .plan.effects import apply_action, begin_delayed_action, complete_delayed_action
from .plan.mask import compute_mask


# Mandate set + window K must mirror eval (`gnn_drl_ews.eval.plan_compliance`).
# A mandate is the subset of plan actions whose firing within K steps of the
# obligation trigger is what the eval metric scores. Keeping these as
# module-level constants ensures train-time shaping and test-time scoring
# agree on the trigger semantics.
COMPLIANCE_K = 2
MANDATE_ACTION_IDS = frozenset({"issue_alert", "full_evacuation"})
# Plan threshold that triggers each mandate's obligation (threshold modes).
MANDATE_THRESHOLDS: dict[str, str] = {
    "issue_alert": "alert_tide",
    "full_evacuation": "full_evac",
}
MANDATE_MODES = ("enforced", "shaped", "legacy")

# Edge relations that carry traffic; their passability is derived from the
# road nodes they touch (forward and rev_* mirrors alike).
TRANSPORT_RELATIONS = frozenset({"connects", "uses", "leads_to"})

# Reward v2 default weights (REWARD_V2_DESIGN.md §2, §8: w_c dropped to 0).
# Overridden per key by `reward.weights_v2` in the config.
DEFAULT_WEIGHTS_V2: dict[str, float] = {
    "harm": 1.0,
    "displaced": 0.2,
    "cost": 0.05,
    "connectivity": 0.0,
    "compliance": 1.0,
}

# Instance-B forecast emulator defaults (`hazards.forecast_error`; STATUS
# [ccai-v2-instance-B-prereg-v2] §1: ISPRA 48-h sigma 7-8 cm overall, 12 cm in
# high-water events, scaled to a 12-h lead -> 2/4/6 cm at 1/6/12 h; peaks
# underestimated). `enabled` defaults to False so instance A is untouched.
FORECAST_ERROR_DEFAULTS: dict[str, float | bool] = {
    "enabled": False,
    "sigma_1h": 2.0,
    "sigma_6h": 4.0,
    "sigma_12h": 6.0,
    "rho": 0.8,
    "peak_bias_cm": -5.0,
    "replicas": True,
}
# Smooth peak bias (prereg-v2 §1): bias(k) = peak_bias_cm * clip((true(k) -
# PEAK_BIAS_RAMP_START_CM) / PEAK_BIAS_RAMP_WIDTH_CM, 0, 1) — 0 at <= 100 cm,
# the full bias at >= 120 cm, linear between.
PEAK_BIAS_RAMP_START_CM = 100.0
PEAK_BIAS_RAMP_WIDTH_CM = 20.0
# Longest lead (hours) of the perturbed future path p_t(k), k = t+1..t+LEAD.
FORECAST_LEAD_MAX_H = 12
_SIGMA_KNOT_RE = re.compile(r"^sigma_(\d+)h$")


class EWSEnv:
    def __init__(self, config: dict):
        self.config = config
        self.plan: Plan = load_plan(config["plan"]["path"])
        self.T: int = int(config["hazards"]["T"])
        self.episode_steps: int = int(config["env"]["episode_steps"])
        self.reward_weights = config["reward"]["weights"]

        # Reward version switch (1 = legacy path, kept verbatim; 2 = v2).
        self.reward_version: int = int(config["reward"].get("version", 1))
        self.reward_weights_v2: dict[str, float] = dict(DEFAULT_WEIGHTS_V2)
        self.reward_weights_v2.update(
            {k: float(v) for k, v in (config["reward"].get("weights_v2") or {}).items()}
        )
        self.initial_budget: float = float(config["resources"]["initial_budget"])

        # Environment-fidelity switches (all 0.0 = legacy behaviour).
        self.datum_offset_cm: float = float(config["hazards"].get("datum_offset_cm", 0.0) or 0.0)
        self.habitability_depth_cm: float = float(
            config["thresholds"].get("habitability_depth_cm", 0.0) or 0.0
        )
        self.road_impassable_depth_cm: float = float(
            config["thresholds"].get("road_impassable_depth_cm", 0.0) or 0.0
        )
        # Forecast horizons (hours) exposed as state["forecast_max_<h>h"].
        self.forecast_horizons: list[int] = sorted(
            {int(h) for h in (config["hazards"].get("forecast_horizons") or []) if int(h) >= 1}
        )

        # Wave-2 plan mechanics.
        plan_cfg = config["plan"]
        self.mandate_mode: str = str(plan_cfg.get("mandate_mode", "enforced")).lower()
        if self.mandate_mode not in MANDATE_MODES:
            raise ValueError(
                f"plan.mandate_mode must be one of {MANDATE_MODES}, got {self.mandate_mode!r}"
            )
        self.apply_latency: bool = bool(plan_cfg.get("apply_latency", True))

        # ---- Instance-B switches (module docstring; all OFF by default) ----
        fe_cfg = dict(FORECAST_ERROR_DEFAULTS)
        fe_cfg.update(dict(config["hazards"].get("forecast_error") or {}))
        self.forecast_error_enabled: bool = bool(fe_cfg.get("enabled", False))
        self.forecast_error_rho: float = float(fe_cfg.get("rho", 0.8))
        self.forecast_error_peak_bias_cm: float = float(fe_cfg.get("peak_bias_cm", 0.0) or 0.0)
        self.forecast_error_replicas: bool = bool(fe_cfg.get("replicas", True))
        # sigma(h) knots (cm) from every `sigma_<h>h` key, sorted by lead h;
        # `_sigma_at_lead` interpolates linearly between them and extrapolates
        # flat beyond the first / last knot.
        knots: dict[int, float] = {}
        for key, val in fe_cfg.items():
            m = _SIGMA_KNOT_RE.match(str(key))
            if m:
                knots[int(m.group(1))] = float(val or 0.0)
        self.forecast_error_sigma: dict[int, float] = dict(sorted(knots.items()))
        # Longest lead of the perturbed path (>= 12 h and every forecast_max horizon).
        self.forecast_lead_max: int = max([FORECAST_LEAD_MAX_H] + list(self.forecast_horizons))
        if self.forecast_error_enabled:
            if not (0.0 <= self.forecast_error_rho < 1.0):
                raise ValueError(
                    f"hazards.forecast_error.rho must be in [0, 1), got {self.forecast_error_rho}"
                )
            bad = {h: s for h, s in self.forecast_error_sigma.items() if s < 0.0 or h < 1}
            if bad:
                raise ValueError(f"hazards.forecast_error sigma_<h>h must have h >= 1 and sigma >= 0, got {bad}")
        # {action_id: cap}; only ids present in the plan are kept.
        raw_caps = dict(plan_cfg.get("action_caps") or {})
        self.action_caps: dict[str, int] = {}
        for aid, cap in raw_caps.items():
            if aid not in self.plan.action_ids:
                raise ValueError(f"plan.action_caps: unknown action id {aid!r} "
                                 f"(plan actions: {list(self.plan.action_ids)})")
            if int(cap) < 0:
                raise ValueError(f"plan.action_caps[{aid!r}] must be >= 0, got {cap}")
            self.action_caps[str(aid)] = int(cap)
        self.no_stack_sandbags: bool = bool(plan_cfg.get("no_stack_sandbags", False))
        # prereg-v2 §4: mask issue_alert / full_evacuation out under enforced mandates.
        self.mask_mandates_when_enforced: bool = bool(plan_cfg.get("mask_mandates_when_enforced", False))
        self.transit_risk: bool = bool(config["thresholds"].get("transit_risk", False))

        # Total residential population P (sum of the population column), read
        # from the graph at every reset. Normaliser for the v2 harm/displaced
        # terms; 0.0 until the first reset or when the graph has no population.
        self.total_population: float = 0.0

        self.graph: HeteroData | None = None
        self.hazards: dict[str, np.ndarray] | None = None
        self.state: dict[str, Any] | None = None
        self.t: int = 0

        # Caches for reset_cached() — populated lazily on first call.
        self._cached_graph: HeteroData | None = None
        self._cached_hazards: dict[str, np.ndarray] | None = None

        # Mandate-action indices for the compliance signal / auto-fire.
        # Restricted to actions that actually exist in the loaded plan.
        self._mandate_action_idx: dict[str, int] = {
            a.id: i
            for i, a in enumerate(self.plan.actions)
            if a.id in MANDATE_ACTION_IDS
        }
        # Threshold (cm ZMPS) that triggers each mandate's obligation.
        self._mandate_threshold: dict[str, float] = {
            mid: float(self.plan.thresholds[MANDATE_THRESHOLDS[mid]])
            for mid in self._mandate_action_idx
            if MANDATE_THRESHOLDS.get(mid) in self.plan.thresholds
        }
        # Per-episode compliance bookkeeping (reset on each episode start).
        self._mandate_state: dict[str, dict] = {}
        self._prev_obs_mask: torch.Tensor | None = None
        self._last_obs_mask: torch.Tensor | None = None
        # Delayed-effect queue: entries {"due", "action_id", "target_idx", "queued_at"}.
        self._effect_queue: list[dict[str, Any]] = []
        # Mandates the env auto-applied while building the initial state.
        self.mandates_auto_at_reset: list[str] = []
        # Road nodes flooded at the current hour (indices), for diagnostics.
        self._roads_flooded: list[int] = []

        # ---- Instance-B per-episode buffers (reset in _initialize_state) ----
        # Forecast emulator: ONE unit-variance AR(1) error series z over the
        # episode's absolute hours (None when disabled); sigma(lead) and the
        # smooth bias are applied per hour in `_forecast_path`.
        self._forecast_z: np.ndarray | None = None
        # The perturbed future path seen at the current hour: {k: p_t(k)} for
        # k = t+1 .. t+forecast_lead_max (empty when disabled). Diagnostics.
        self.forecast_path: dict[int, float] = {}
        # True forecast quantities / applied errors at the current hour,
        # keyed like the state ("forecast_tide", "forecast_max_<h>h").
        self.forecast_true: dict[str, float] = {}
        self.forecast_error: dict[str, float] = {}
        # Agent selections per capped action this episode.
        self._action_counts: dict[str, int] = {}
        # Build-time `exposure` column (restored when a zone is unprotected).
        self._exposure_orig: torch.Tensor | None = None
        # Zone -> junction road index (first residential-uses-road edge; -1 = none).
        self._zone_junction: torch.Tensor | None = None

    # ------------------------------------------------------------------
    def reset(
        self,
        seed: int | None = None,
        *,
        cache_graph: bool = False,
    ) -> tuple[HeteroData, dict, torch.Tensor]:
        """Reset the environment.

        Args:
            seed: episode seed (controls hazard sampling for synthetic /
                uniform / severity modes).
            cache_graph: if True, build the graph once on first call, then
                deep-copy from the cache on subsequent resets. Use during
                training when the graph is deterministic from the OSM
                geometry (lido_real) — saves the per-episode build_graph
                cost. Hazards are always regenerated from the seed so
                training stochasticity is preserved.
        """
        if seed is not None:
            self.config["seed"] = int(seed)
        if cache_graph:
            if self._cached_graph is None:
                self._cached_graph = build_graph(self.config)
            self.graph = copy.deepcopy(self._cached_graph)
        else:
            self.graph = build_graph(self.config)
        self.hazards = generate_hazard(self.config, self.T)
        return self._initialize_state()

    # ------------------------------------------------------------------
    def reset_cached(self, seed: int | None = None) -> tuple[HeteroData, dict, torch.Tensor]:
        """Reset reusing graph + hazards built on first call.

        Only safe when graph and hazards are deterministic across episodes —
        e.g., real-data named_event mode used by the eval harness. First call
        builds the graph (slow for OSM-backed configs); subsequent calls deep-
        copy the cached graph and reuse the hazard trajectory.
        """
        if seed is not None:
            self.config["seed"] = int(seed)
        if self._cached_graph is None or self._cached_hazards is None:
            self._cached_graph = build_graph(self.config)
            self._cached_hazards = generate_hazard(self.config, self.T)
        self.graph = copy.deepcopy(self._cached_graph)
        self.hazards = self._cached_hazards
        return self._initialize_state()

    # ------------------------------------------------------------------
    def _initialize_state(self) -> tuple[HeteroData, dict, torch.Tensor]:
        assert self.graph is not None and self.hazards is not None
        self.t = 0
        self.state = {
            "t": 0,
            "T": self.T,
            "storm_phase": 0.0,
            "time_remaining": 1.0,
            "resources": float(self.config["resources"]["initial_budget"]),
            "preparedness": 0.0,
        }
        # Per-episode bookkeeping resets here, not in __init__, so
        # multi-episode rollouts on the same env instance start clean.
        self._mandate_state = {}
        self._prev_obs_mask = None
        self._effect_queue = []
        self._roads_flooded = []
        # Instance-B buffers: the forecast-error series must exist before the
        # first forecast write; the zone->junction map and the exposure
        # snapshot come from the freshly built / copied graph.
        self._forecast_z = self._build_forecast_z()
        self._action_counts = {aid: 0 for aid in self.action_caps}
        self._exposure_orig = self._snapshot_exposure()
        self._zone_junction = self._zone_junction_map()

        self._write_forecast_features()

        self.total_population = self._total_population()

        self._propagate_hazard_to_graph()
        # Obligations already due at hour 0 (window starts above threshold).
        self.mandates_auto_at_reset = self._update_mandates_after_advance()
        self._refresh_sandbag_eligibility()
        mask = self._postprocess_mask(compute_mask(self.graph, self.plan, self.state))
        self._last_obs_mask = mask
        return self.graph, dict(self.state), mask

    # ------------------------------------------------------------------
    def step(self, action_idx: int) -> tuple[HeteroData, dict, float, bool, dict]:
        assert self.graph is not None and self.state is not None and self.hazards is not None
        action = self.plan.actions[action_idx]

        # 1. Compliance signal computed BEFORE state changes — scores the
        #    action the agent picked on the state it saw (hour self.t).
        compliance_signal = self._compute_compliance_signal(action_idx)
        # Roll the obs-mask history forward for the legacy detection.
        self._prev_obs_mask = self._last_obs_mask

        prev_unsafe = self._unsafe_population_count()

        # 2. Delayed effects due at the start of this step land first.
        landed = self._apply_due_effects()

        # 3. Apply (or stage) the agent's effect. Instance B: a capped-out
        #    action (agent ignored the mask) is a no-op, nothing charged; an
        #    applied / queued selection of a capped action is counted.
        self._refresh_sandbag_eligibility()
        cap = self.action_caps.get(action.id)
        if cap is not None and self._action_counts.get(action.id, 0) >= cap:
            info = {
                "action_id": action.id,
                "target_idx": None,
                "applied": False,
                "resource_cost_charged": 0.0,
                "trace": {"reason": "action cap reached", "cap": int(cap)},
            }
        else:
            self.graph, self.state, info = self._dispatch_action(
                action, charge_resources=True, due=self.t + int(action.latency)
            )
            if cap is not None and bool(info.get("applied", False)):
                self._action_counts[action.id] = self._action_counts.get(action.id, 0) + 1
        self._refresh_sandbag_eligibility()
        info["effects_landed"] = landed

        # 4. Advance hazard to hour t+1.
        self.t += 1
        self.state["t"] = self.t
        self.state["time_remaining"] = max(0.0, 1.0 - self.t / max(1, self.episode_steps))
        self.state["storm_phase"] = float(min(1.0, self.t / max(1, self.episode_steps)))
        idx_now = min(self.t, self.T - 1)
        self._write_forecast_features()

        self._propagate_hazard_to_graph()

        # 5. Obligations on the new state (+ auto-fire in enforced mode).
        auto = self._update_mandates_after_advance()

        # 6. Reward.
        if self.reward_version == 2:
            reward, components, terms = self._compute_reward_v2(action, info, compliance_signal)
            info["reward_components"] = components
            info["reward_terms"] = terms
        else:
            # ---- Legacy v1 path: byte-for-byte the pre-v2 computation. ----
            new_unsafe = self._unsafe_population_count()
            damage = max(0.0, new_unsafe - prev_unsafe) if prev_unsafe is not None else 0.0
            reward, components = self._compute_reward(action, info, damage, new_unsafe)

            # Compliance shaping. Default weight is 0 in configs/default.yaml,
            # so legacy training is unaffected. When non-zero, training reward
            # gains a per-step ±1 signal aligned with the eval metric.
            w_comp = float(self.reward_weights.get("compliance", 0.0))
            reward += w_comp * compliance_signal
            components["compliance"] = compliance_signal
            info["reward_components"] = components
            # Weighted contributions (diagnostics only; not used in `reward`).
            w = self.reward_weights
            info["reward_terms"] = {
                "safety": float(w["safety"]) * components["safety"] / 100.0,
                "connectivity": float(w["connectivity"]) * components["connectivity"],
                "damage": float(w["damage"]) * (-components["damage"]) / 100.0,
                "cost": -float(w["resource_cost"]) * components["resource_cost"],
                "compliance": w_comp * compliance_signal,
            }

        # Diagnostics for the eval harness / traces.
        info["hazard_idx"] = int(idx_now)
        info["tide"] = float(self.hazards["tide"][idx_now])
        info["forecast_tide"] = float(self.state["forecast_tide"])
        for h in self.forecast_horizons:
            info[f"forecast_max_{h}h"] = float(self.state[f"forecast_max_{h}h"])
        info["mandates_auto"] = list(auto)
        info["mandates"] = {
            "mode": self.mandate_mode,
            "forecast_tide": float(self.state["forecast_tide"]),
            "triggered": [mid for mid, ms in self._mandate_state.items()
                          if ms.get("trigger_step") == self.t],
            "state": copy.deepcopy(self._mandate_state),
        }
        info["roads_flooded"] = list(self._roads_flooded)
        info["effect_queue"] = [dict(e) for e in self._effect_queue]
        # Instance-B diagnostics (zeros / empty when the switches are off).
        info["forecast_true"] = dict(self.forecast_true)
        info["forecast_error"] = dict(self.forecast_error)
        info["action_counts"] = dict(self._action_counts)
        info["transit_exposed_pop"] = self._transit_exposed_pop()

        done = self.t >= self.episode_steps
        self._refresh_sandbag_eligibility()
        mask = self._postprocess_mask(compute_mask(self.graph, self.plan, self.state))
        info["mask"] = mask
        # Cache for the next step's compliance detection.
        self._last_obs_mask = mask
        return self.graph, dict(self.state), reward, done, info

    # ------------------------------------------------------------------
    # Forecast features
    # ------------------------------------------------------------------
    def _write_forecast_features(self) -> None:
        """forecast_tide (hour t+1), forecast_wind_wave, and
        forecast_max_<h>h = max tide over hours t+1..t+h, all clamped to the
        end of the hazard array. Units: cm ZMPS (no datum shift).

        Instance B (`hazards.forecast_error.enabled`): every tide quantity is
        derived from ONE perturbed future path p_t(k) (`_forecast_path`):
        forecast_tide = p_t(t+1), forecast_max_<h>h = max p_t(t+1..t+h), so
        the maxima are coherent with the 1-h value by construction; the wind
        shown is the CURRENT wind (no future wind). The true values / errors
        are kept in `self.forecast_true` / `self.forecast_error`
        (diagnostics; zeros when disabled)."""
        assert self.state is not None and self.hazards is not None
        tide = self.hazards["tide"]
        idx_fwd = min(self.t + 1, self.T - 1)
        path = self._forecast_path()
        true_1h = float(tide[idx_fwd])
        self.state["forecast_tide"] = true_1h if path is None else float(path[0])
        self.forecast_true["forecast_tide"] = true_1h
        self.forecast_error["forecast_tide"] = self.state["forecast_tide"] - true_1h
        if "wind_wave" in self.hazards:
            idx_wind = min(self.t, self.T - 1) if self.forecast_error_enabled else idx_fwd
            self.state["forecast_wind_wave"] = float(self.hazards["wind_wave"][idx_wind])
        for h in self.forecast_horizons:
            hi = min(self.t + h, self.T - 1)
            true_h = float(np.max(tide[idx_fwd:hi + 1]))
            key = f"forecast_max_{h}h"
            if path is None:
                self.state[key] = true_h
            else:
                self.state[key] = float(np.max(path[:hi - idx_fwd + 1]))
            self.forecast_true[key] = true_h
            self.forecast_error[key] = self.state[key] - true_h

    def _sigma_at_lead(self, lead: np.ndarray | float) -> np.ndarray | float:
        """sigma(h) in cm for lead(s) h: linear interpolation between the
        configured `sigma_<h>h` knots, flat beyond the first / last knot;
        0 when no knot is configured."""
        if not self.forecast_error_sigma:
            return np.zeros_like(np.asarray(lead, dtype=np.float64))
        hs = np.array(sorted(self.forecast_error_sigma), dtype=np.float64)
        ss = np.array([self.forecast_error_sigma[int(h)] for h in hs], dtype=np.float64)
        return np.interp(np.asarray(lead, dtype=np.float64), hs, ss)

    def _peak_bias(self, true_value: np.ndarray | float) -> np.ndarray | float:
        """Smooth peak bias: peak_bias_cm * clip((true - 100) / 20, 0, 1)."""
        ramp = np.clip(
            (np.asarray(true_value, dtype=np.float64) - PEAK_BIAS_RAMP_START_CM) / PEAK_BIAS_RAMP_WIDTH_CM,
            0.0, 1.0,
        )
        return self.forecast_error_peak_bias_cm * ramp

    def _forecast_path(self) -> np.ndarray | None:
        """The perturbed future path at the current hour t:
        p_t(k) = true(k) + sigma(k - t) * z_k + bias(k) for k = t+1 ..
        min(t + forecast_lead_max, T-1), as a float64 array indexed from k =
        t+1. None when the emulator is disabled. Also refreshes
        `self.forecast_path` ({k: p_t(k)}, diagnostics)."""
        if not self.forecast_error_enabled or self._forecast_z is None:
            self.forecast_path = {}
            return None
        assert self.hazards is not None
        tide = self.hazards["tide"]
        k0 = min(self.t + 1, self.T - 1)
        k1 = min(self.t + self.forecast_lead_max, self.T - 1)
        ks = np.arange(k0, k1 + 1)
        true = np.asarray(tide, dtype=np.float64)[ks]
        leads = np.maximum(ks - self.t, 1).astype(np.float64)
        z = self._forecast_z[np.minimum(ks, len(self._forecast_z) - 1)]
        path = true + self._sigma_at_lead(leads) * z + self._peak_bias(true)
        self.forecast_path = {int(k): float(v) for k, v in zip(ks, path)}
        return path

    def _forecast_error_seed(self) -> int:
        """Deterministic emulator seed (prereg-v2 §2). Real hazards
        (`hazards["_meta"]["window_start"]` present): sha256 of
        "<window_start>|<config seed>" when `replicas` is on — the eval
        harness's k_seeds then give distinct forecast replicas per window,
        identical across policies for the same k — or of the window start
        alone when off (one draw per window). Synthetic hazards (no `_meta`):
        config `seed`."""
        assert self.hazards is not None
        meta = self.hazards.get("_meta") if isinstance(self.hazards, dict) else None
        window_start = meta.get("window_start") if isinstance(meta, dict) else None
        if window_start:
            key = str(window_start)
            if self.forecast_error_replicas:
                key = f"{key}|{int(self.config.get('seed', 0))}"
            digest = hashlib.sha256(key.encode("utf-8")).digest()
            return int.from_bytes(digest[:8], "big") & 0x7FFF_FFFF_FFFF_FFFF
        return int(self.config.get("seed", 0))

    def _build_forecast_z(self) -> np.ndarray | None:
        """ONE unit-variance AR(1) error series over the episode's absolute
        hours: z_0 ~ N(0,1); z_k = rho z_{k-1} + sqrt(1 - rho^2) eps_k, length
        max(T, episode_steps + 1 + forecast_lead_max) so every k the path can
        reach is covered. None when the emulator is disabled."""
        if not self.forecast_error_enabled:
            return None
        rng = np.random.default_rng(self._forecast_error_seed())
        rho = self.forecast_error_rho
        innov = float(np.sqrt(max(0.0, 1.0 - rho * rho)))
        n = max(int(self.T), int(self.episode_steps) + 1 + int(self.forecast_lead_max))
        z = np.empty(n, dtype=np.float64)
        z[0] = rng.standard_normal()
        eps = rng.standard_normal(max(0, n - 1))
        for t in range(1, n):
            z[t] = rho * z[t - 1] + innov * eps[t - 1]
        return z

    # ------------------------------------------------------------------
    # Action dispatch + latency queue
    # ------------------------------------------------------------------
    def _dispatch_action(
        self, action, *, charge_resources: bool, due: int
    ) -> tuple[HeteroData, dict, dict]:
        """Apply `action` now (latency 0 or latency disabled) or stage it and
        queue its landing for the START of step `due`."""
        assert self.graph is not None and self.state is not None
        if self.apply_latency and int(action.latency) >= 1:
            graph, state, info, pending = begin_delayed_action(
                action, self.graph, self.plan, self.state, charge_resources=charge_resources
            )
            if pending is not None:
                self._effect_queue.append({
                    "due": int(due),
                    "action_id": pending["action_id"],
                    "target_idx": pending["target_idx"],
                    "queued_at": int(self.t),
                })
                info["queued_until"] = int(due)
            return graph, state, info
        return apply_action(
            action, self.graph, self.plan, self.state, charge_resources=charge_resources
        )

    def _apply_due_effects(self) -> list[dict[str, Any]]:
        """Land every queued effect with due <= current step, in queue order."""
        if not self._effect_queue:
            return []
        landed: list[dict[str, Any]] = []
        keep: list[dict[str, Any]] = []
        for entry in self._effect_queue:
            if entry["due"] <= self.t:
                action = self.plan.action_by_id(entry["action_id"])
                self.graph, self.state, info = complete_delayed_action(
                    action, self.graph, self.plan, self.state, entry["target_idx"]
                )
                landed.append({
                    "action_id": entry["action_id"],
                    "target_idx": entry["target_idx"],
                    "queued_at": entry["queued_at"],
                    "applied": bool(info.get("applied", False)),
                })
            else:
                keep.append(entry)
        self._effect_queue = keep
        return landed

    # ------------------------------------------------------------------
    # Mandate state machine
    # ------------------------------------------------------------------
    def _update_mandates_after_advance(self) -> list[str]:
        """Threshold-based obligation triggers on the CURRENT state (called on
        the initial state and after every hazard advance). One-shot per
        mandate per episode. In `enforced` mode newly triggered mandates are
        auto-applied immediately (resources exempt; latency honoured via the
        queue so a latency-1 mandate lands one hour after the trigger hour).
        Returns the list of mandate ids auto-applied by this call."""
        if self.mandate_mode == "legacy" or not self._mandate_threshold:
            return []
        assert self.state is not None
        forecast = float(self.state["forecast_tide"])
        auto: list[str] = []
        for mid, threshold in self._mandate_threshold.items():
            if mid in self._mandate_state:
                continue
            if forecast < threshold:
                continue
            ms = {
                "trigger_step": int(self.t),
                "forecast_tide": forecast,
                "threshold": threshold,
                "fired": False,
                "scored": False,
                "auto_applied": False,
            }
            self._mandate_state[mid] = ms
            if self.mandate_mode == "enforced":
                action = self.plan.action_by_id(mid)
                # Immediate part now; delayed part at the start of the next
                # step for latency 1 (visible one hour after the trigger).
                due = self.t + max(0, int(action.latency) - 1)
                self.graph, self.state, _info = self._dispatch_action(
                    action, charge_resources=False, due=due
                )
                ms["fired"] = True
                ms["scored"] = True
                ms["auto_applied"] = True
                auto.append(mid)
        return auto

    def _compute_compliance_signal(self, action_idx: int) -> float:
        """±1 shaping signal for the agent's choice (see module docstring).

        enforced: always 0.0 (obligations are met by the env).
        shaped:   +1 if the agent picks a mandate within COMPLIANCE_K steps
                  (inclusive) of its threshold trigger, -1 one-shot when the
                  window closes unused, else 0.
        legacy:   mask-flip detection, unchanged from the frozen code.
        """
        if self.mandate_mode == "legacy":
            return self._compute_compliance_signal_legacy(action_idx)
        if not self._mandate_state:
            return 0.0
        action_id = self.plan.actions[action_idx].id
        signal = 0.0
        for mid, ms in self._mandate_state.items():
            if action_id == mid and "agent_fired_step" not in ms:
                ms["agent_fired_step"] = int(self.t)
            if self.mandate_mode == "enforced" or ms["scored"]:
                continue
            window_age = self.t - ms["trigger_step"]
            if action_id == mid and window_age <= COMPLIANCE_K:
                ms["fired"] = True
                ms["scored"] = True
                signal += 1.0
            elif window_age > COMPLIANCE_K:
                ms["scored"] = True
                signal -= 1.0
        return signal

    def _compute_compliance_signal_legacy(self, action_idx: int) -> float:
        """Detect mandate triggers and emit a ±1 shaping signal (LEGACY,
        `plan.mandate_mode: legacy`; kept verbatim from the frozen code).

        Trigger semantics mirror the mask-based `eval.plan_compliance`:
          - A mandate fires *on time* if the agent picks the mandate action
            within `COMPLIANCE_K` steps of its mask flipping false→true.
          - A mandate fires *late* (or not at all) once the K-step window
            has passed without the action being taken.

        Returns:
            +1.0 — mandate fired on time this step (one-shot per trigger).
            -1.0 — mandate window just closed without firing (one-shot per trigger).
             0.0 — no scoring event this step.
        """
        if not self._mandate_action_idx:
            return 0.0  # Plan has no mandates — no signal possible.
        cur_mask = self._last_obs_mask
        if cur_mask is None:
            return 0.0  # Defensive: reset() should have set this.

        signal = 0.0
        for mandate_id, m_idx in self._mandate_action_idx.items():
            was_legal_before = (
                bool(self._prev_obs_mask[m_idx])
                if self._prev_obs_mask is not None
                else False
            )
            is_legal_now = bool(cur_mask[m_idx])

            # New trigger: false→true transition, first time only.
            if not was_legal_before and is_legal_now and mandate_id not in self._mandate_state:
                self._mandate_state[mandate_id] = {
                    "trigger_step": self.t,
                    "fired": False,
                    "scored": False,
                }

            ms = self._mandate_state.get(mandate_id)
            if ms is None or ms["scored"]:
                continue

            window_age = self.t - ms["trigger_step"]
            action_id = self.plan.actions[action_idx].id

            if not ms["fired"] and action_id == mandate_id and window_age <= COMPLIANCE_K:
                ms["fired"] = True
                ms["scored"] = True
                signal += 1.0
            elif not ms["fired"] and window_age > COMPLIANCE_K:
                ms["scored"] = True
                signal -= 1.0
        return signal

    # ------------------------------------------------------------------
    # Hazard propagation
    # ------------------------------------------------------------------
    def _propagate_hazard_to_graph(self) -> None:
        """Lift the current tide level onto exposed residential and road
        nodes so node.water_level reflects the hazard. Local barriers raise
        local_flood_threshold and partly absorb the level. Then (wave 2)
        recompute road flooding and transport-edge passability.

        The tide series is in cm ZMPS; DEM elevations are in the DEM datum.
        `hazards.datum_offset_cm` (IGM42 zero = ZMPS + 23.56 cm on Lido) is
        subtracted from the tide before the comparison, for both the current
        level and the one-step forecast. With offset 0.0 (legacy) the maths
        is unchanged: `x - 0.0 == x` exactly."""
        assert self.graph is not None and self.hazards is not None
        idx_now = min(self.t, self.T - 1)
        tide_now = float(self.hazards["tide"][idx_now]) - self.datum_offset_cm

        for nt in ("residential", "road"):
            if nt not in self.graph.node_types:
                continue
            wl_col = self._col(nt, "water_level")
            fwl_col = self._col(nt, "forecast_water_level")
            elev_col = self._col(nt, "elevation")
            local_th_col = self._col(nt, "local_flood_threshold")

            if wl_col is None or elev_col is None:
                continue

            elev = self.graph[nt].x[:, elev_col]
            # Effective inundation = max(tide - elev, 0), softened by local barrier.
            level = torch.clamp(tide_now - elev, min=0.0)
            if local_th_col is not None:
                # If a barrier raised local threshold, subtract that delta.
                base = float(self.config["thresholds"]["road_flood_default"])
                barrier = torch.clamp(self.graph[nt].x[:, local_th_col] - base, min=0.0)
                level = torch.clamp(level - barrier, min=0.0)
            self.graph[nt].x[:, wl_col] = level

            if fwl_col is not None:
                idx_fwd = min(self.t + 1, self.T - 1)
                if self.forecast_error_enabled:
                    # Instance B: the per-node forecast depth is what the
                    # forecast SAYS (perturbed 1-h forecast in the state).
                    tide_fwd = float(self.state["forecast_tide"]) - self.datum_offset_cm
                else:
                    tide_fwd = float(self.hazards["tide"][idx_fwd]) - self.datum_offset_cm
                fwd = torch.clamp(tide_fwd - elev, min=0.0)
                self.graph[nt].x[:, fwl_col] = fwd

        self._update_road_passability()

    def _update_road_passability(self) -> None:
        """Road flooding + derived edge passability (wave 2, design §8).

        A road node is *flooded* iff its modeled depth (water_level column =
        max(0, tide_eff - elev)) >= `thresholds.road_impassable_depth_cm`,
        and *closed* iff flooded OR manually blocked (node feature `blocked`,
        latched by close_road). Node feature `passability` = 1 - closed so the
        encoder sees it. For every transport edge type touching road nodes
        (road-connects-road, residential-uses-road, road-leads_to-shelter and
        their rev_* mirrors): passability = 1.0 iff no road endpoint is
        closed; the edge `blocked` attr mirrors the manual closure. No-op
        when the threshold is 0 (legacy)."""
        assert self.graph is not None
        if self.road_impassable_depth_cm <= 0.0 or "road" not in self.graph.node_types:
            return
        wl_col = self._col("road", "water_level")
        if wl_col is None:
            return
        x = self.graph["road"].x
        if x.shape[0] == 0:
            return
        flooded = x[:, wl_col] >= self.road_impassable_depth_cm
        blk_col = self._col("road", "blocked")
        blocked = (x[:, blk_col] > 0.5) if blk_col is not None else torch.zeros_like(flooded)
        closed = flooded | blocked
        pass_col = self._col("road", "passability")
        if pass_col is not None:
            x[:, pass_col] = 1.0 - closed.float()
        self._roads_flooded = [int(i) for i in torch.nonzero(flooded).flatten().tolist()]

        e_pass = EDGE_FEATURES.index("passability")
        e_blk = EDGE_FEATURES.index("blocked")
        for et in self.graph.edge_types:
            if not self._is_transport_edge_type(et):
                continue
            ei = self.graph[et].edge_index
            ea = self.graph[et].edge_attr
            if ei.shape[1] == 0:
                continue
            closed_e = torch.zeros(ei.shape[1], dtype=torch.bool)
            blocked_e = torch.zeros(ei.shape[1], dtype=torch.bool)
            if et[0] == "road":
                closed_e |= closed[ei[0]]
                blocked_e |= blocked[ei[0]]
            if et[2] == "road":
                closed_e |= closed[ei[1]]
                blocked_e |= blocked[ei[1]]
            ea[:, e_pass] = (~closed_e).float()
            ea[:, e_blk] = blocked_e.float()

    @staticmethod
    def _is_transport_edge_type(et: tuple[str, str, str]) -> bool:
        src, rel, dst = et
        if "road" not in (src, dst):
            return False
        base = rel[4:] if rel.startswith("rev_") else rel
        return base in TRANSPORT_RELATIONS

    # ------------------------------------------------------------------
    # Exposure statistics
    # ------------------------------------------------------------------
    def _residential_exposure(self):
        """Per-residential-node exposure tensors, or None if the graph has
        no residential population / water level.

        Returns (x, pop_col, inundated, evacuated, unsafe):
          inundated — effective depth >= habitability_depth_cm (legacy: > 0)
          evacuated — the `evacuated` column (0 = home, 0.5 = in transit,
                      1 = evacuated); zeros when the column is absent
          unsafe    — inundated AND evacuated < 1.0 (in transit still counts
                      as exposed). The barrier conjunction is kept from the
                      legacy code (a no-op for any inundated node, retained
                      for exact reproducibility). Instance B
                      (`thresholds.transit_risk`): OR a zone in transit
                      (0 < evacuated < 1) whose junction road is flooded this
                      hour (`_transit_exposed_mask`)."""
        assert self.graph is not None
        if "residential" not in self.graph.node_types:
            return None
        pop_col = self._col("residential", "population")
        evac_col = self._col("residential", "evacuated")
        wl_col = self._col("residential", "water_level")
        local_th_col = self._col("residential", "local_flood_threshold")
        if pop_col is None or wl_col is None:
            return None
        x = self.graph["residential"].x
        wl = x[:, wl_col]
        if self.habitability_depth_cm > 0.0:
            inundated = wl >= self.habitability_depth_cm
        else:
            inundated = wl > 0  # any inundation
        unsafe_mask = inundated
        if local_th_col is not None:
            base = float(self.config["thresholds"]["road_flood_default"])
            barrier = torch.clamp(x[:, local_th_col] - base, min=0.0)
            unsafe_mask = inundated & ((wl + barrier) > 1e-3)
        evacuated = x[:, evac_col] if evac_col is not None else torch.zeros_like(wl)
        unsafe_mask = unsafe_mask & (evacuated < 1.0)
        if self.transit_risk:
            transit = self._transit_exposed_mask(evacuated)
            if transit is not None:
                unsafe_mask = unsafe_mask | transit
        return x, pop_col, inundated, evacuated, unsafe_mask

    def _transit_exposed_mask(self, evacuated: torch.Tensor) -> torch.Tensor | None:
        """Instance B transit risk: residential nodes with people in transit
        (0 < evacuated < 1, the latency hour after an evacuation order) whose
        junction road (first residential-uses-road edge) is flooded at the
        current hour (road water_level >= road_impassable_depth_cm). None when
        the switch is off, roads never flood (threshold 0), or the graph has
        no road water level / uses edges."""
        assert self.graph is not None
        if not self.transit_risk or self.road_impassable_depth_cm <= 0.0:
            return None
        if self._zone_junction is None or "road" not in self.graph.node_types:
            return None
        road_wl_col = self._col("road", "water_level")
        if road_wl_col is None:
            return None
        road_x = self.graph["road"].x
        if road_x.shape[0] == 0 or self._zone_junction.shape[0] != evacuated.shape[0]:
            return None
        flooded = road_x[:, road_wl_col] >= self.road_impassable_depth_cm
        has_junction = self._zone_junction >= 0
        junction_flooded = torch.zeros_like(has_junction)
        junction_flooded[has_junction] = flooded[self._zone_junction[has_junction]]
        in_transit = (evacuated > 0.0) & (evacuated < 1.0)
        return in_transit & junction_flooded

    def _transit_exposed_pop(self) -> float:
        """Population counted exposed by the transit rule at the current hour
        (0.0 when `thresholds.transit_risk` is off)."""
        if not self.transit_risk or self.graph is None:
            return 0.0
        if "residential" not in self.graph.node_types:
            return 0.0
        pop_col = self._col("residential", "population")
        evac_col = self._col("residential", "evacuated")
        if pop_col is None or evac_col is None:
            return 0.0
        x = self.graph["residential"].x
        transit = self._transit_exposed_mask(x[:, evac_col])
        if transit is None:
            return 0.0
        return float(x[transit, pop_col].sum().item())

    def _zone_junction_map(self) -> torch.Tensor | None:
        """Residential index -> road index of the FIRST residential-uses-road
        edge (-1 when a zone has none); None when the types/edges are absent."""
        assert self.graph is not None
        et = ("residential", "uses", "road")
        if "residential" not in self.graph.node_types or et not in self.graph.edge_types:
            return None
        n = int(self.graph["residential"].x.shape[0])
        junction = torch.full((n,), -1, dtype=torch.long)
        ei = self.graph[et].edge_index
        for src, dst in zip(ei[0].tolist(), ei[1].tolist()):
            if 0 <= src < n and junction[src] < 0:
                junction[src] = int(dst)
        return junction

    def _residential_unsafe_mask(self) -> tuple[torch.Tensor, torch.Tensor, int] | None:
        """(x, unsafe_mask, pop_col) for residential nodes, or None."""
        r = self._residential_exposure()
        if r is None:
            return None
        x, pop_col, _inundated, _evacuated, unsafe_mask = r
        return x, unsafe_mask, pop_col

    def _unsafe_population_count(self) -> float | None:
        r = self._residential_unsafe_mask()
        if r is None:
            return None
        x, unsafe_mask, pop_col = r
        return float((x[unsafe_mask, pop_col]).sum().item())

    def _total_population(self) -> float:
        """Sum of the residential population column (0.0 if absent)."""
        assert self.graph is not None
        if "residential" not in self.graph.node_types:
            return 0.0
        pop_col = self._col("residential", "population")
        if pop_col is None:
            return 0.0
        return float(self.graph["residential"].x[:, pop_col].sum().item())

    def _residential_stats(self) -> dict[str, float]:
        """Population-level exposure stats for reward v2 / diagnostics.

        unsafe_pop             — population on inundated (>= habitability depth),
                                 not-fully-evacuated residential nodes (+ the
                                 instance-B transit-exposed zones when
                                 `thresholds.transit_risk` is on)
        evacuated_pop          — population on nodes with evacuated >= 0.5 (all,
                                 incl. in transit), for reporting
        displaced_needless_pop — evacuated_pop restricted to nodes that are NOT
                                 currently inundated (the reward's displaced term)
        depth_max              — max effective depth (cm) over residential nodes
        """
        r = self._residential_exposure()
        if r is None:
            return {"unsafe_pop": 0.0, "evacuated_pop": 0.0,
                    "displaced_needless_pop": 0.0, "depth_max": 0.0}
        x, pop_col, inundated, evacuated, unsafe_mask = r
        pop = x[:, pop_col]
        unsafe_pop = float(pop[unsafe_mask].sum().item())
        evac_mask = evacuated >= 0.5
        evacuated_pop = float(pop[evac_mask].sum().item())
        displaced_needless_pop = float(pop[evac_mask & ~inundated].sum().item())
        wl_col = self._col("residential", "water_level")
        depth_max = float(x[:, wl_col].max().item()) if (wl_col is not None and x.shape[0] > 0) else 0.0
        return {
            "unsafe_pop": unsafe_pop,
            "evacuated_pop": evacuated_pop,
            "displaced_needless_pop": displaced_needless_pop,
            "depth_max": depth_max,
        }

    # ------------------------------------------------------------------
    # Rewards
    # ------------------------------------------------------------------
    def _compute_reward_v2(
        self,
        action,
        info: dict,
        compliance_signal: float,
    ) -> tuple[float, dict, dict]:
        """Reward v2 (REWARD_V2_DESIGN.md §2 + §8 refinements).

            r_t = - w_h*harm_t - w_d*displaced_t - w_r*cost_t
                  - w_c*(1 - conn_t) + w_m*m_t

        harm_t = unsafe_pop/P, displaced_t = displaced_needless_pop/P (people
        evacuated from zones that are NOT currently inundated), cost_t =
        resources actually charged for the agent's action / initial_budget,
        conn_t = passable fraction of road<->road edges, m_t = compliance
        signal (weight forced to 0 in `enforced` mandate mode). No damage term.

        Returns (reward, components, terms). `components` keeps the legacy
        key "safety" = -unsafe_pop so eval code that reads it keeps working.
        """
        w = self.reward_weights_v2
        stats = self._residential_stats()
        P = self.total_population
        harm = stats["unsafe_pop"] / P if P > 0.0 else 0.0
        displaced = stats["displaced_needless_pop"] / P if P > 0.0 else 0.0
        displaced_total = stats["evacuated_pop"] / P if P > 0.0 else 0.0
        resource_cost = float(info.get("resource_cost_charged", action.resource_cost))
        cost = resource_cost / self.initial_budget if self.initial_budget > 0.0 else 0.0
        connectivity = self._connectivity_score()
        m = float(compliance_signal)
        w_m = 0.0 if self.mandate_mode == "enforced" else float(w["compliance"])

        terms = {
            "harm": -float(w["harm"]) * harm,
            "displaced": -float(w["displaced"]) * displaced,
            "cost": -float(w["cost"]) * cost,
            "connectivity": -float(w["connectivity"]) * (1.0 - connectivity),
            "compliance": w_m * m,
        }
        reward = (
            terms["harm"]
            + terms["displaced"]
            + terms["cost"]
            + terms["connectivity"]
            + terms["compliance"]
        )
        components = {
            "harm": harm,
            "displaced": displaced,
            "displaced_total": displaced_total,
            "cost": cost,
            "connectivity": connectivity,
            "compliance": m,
            "unsafe_pop": stats["unsafe_pop"],
            "evacuated_pop": stats["evacuated_pop"],
            "displaced_needless_pop": stats["displaced_needless_pop"],
            "depth_max": stats["depth_max"],
            "resource_cost": resource_cost,
            # Legacy key: run_eval reads -rc["safety"] as the unsafe population.
            "safety": -stats["unsafe_pop"],
        }
        return reward, components, terms

    def _compute_reward(
        self,
        action,
        info: dict,
        damage: float,
        unsafe_pop: float | None,
    ) -> tuple[float, dict]:
        w = self.reward_weights
        # safety: negative of new unsafe population (normalised). Higher is
        # better.
        safety_raw = -(unsafe_pop or 0.0)

        # connectivity: fraction of road nodes still passable from a "spine"
        # perspective (passability > 0 on at least one outgoing edge).
        connectivity = self._connectivity_score()

        # damage already computed (positive number is bad).
        damage_term = -damage

        # resource cost (non-negative).
        resource_cost = float(action.resource_cost)

        scale_pop = 100.0  # normalise hundreds of people
        reward = (
            float(w["safety"]) * safety_raw / scale_pop
            + float(w["connectivity"]) * connectivity
            + float(w["damage"]) * damage_term / scale_pop
            - float(w["resource_cost"]) * resource_cost
        )
        return reward, {
            "safety": safety_raw,
            "connectivity": connectivity,
            "damage": damage,
            "resource_cost": resource_cost,
        }

    def _connectivity_score(self) -> float:
        assert self.graph is not None
        et = ("road", "connects", "road")
        if et not in self.graph.edge_types or self.graph[et].edge_index.shape[1] == 0:
            return 0.0
        pass_col = EDGE_FEATURES.index("passability")
        a = self.graph[et].edge_attr
        return float((a[:, pass_col] > 0).float().mean().item())

    # ------------------------------------------------------------------
    # Instance B: action caps + no-stack sandbags (module docstring)
    # ------------------------------------------------------------------
    def _postprocess_mask(self, mask: torch.Tensor) -> torch.Tensor:
        """Instance-B mask post-processing (identity under instance A):
          - mask out every capped action whose per-episode selection count
            has reached `plan.action_caps[action_id]`;
          - `plan.mask_mandates_when_enforced` + enforced mandate mode: mask
            out the mandate actions (issue_alert, full_evacuation) — the env
            applies them itself at their thresholds."""
        if self.action_caps:
            for i, action in enumerate(self.plan.actions):
                cap = self.action_caps.get(action.id)
                if cap is not None and self._action_counts.get(action.id, 0) >= cap:
                    mask[i] = False
        if self.mask_mandates_when_enforced and self.mandate_mode == "enforced":
            for idx in self._mandate_action_idx.values():
                mask[idx] = False
        return mask

    @staticmethod
    def _is_sandbag_action(action) -> bool:
        """An action whose effect raises a residential zone's
        `local_flood_threshold` (deploy_sandbags in plans/lido.yaml)."""
        eff = action.effect or {}
        return (
            action.target_node_type == "residential"
            and eff.get("type") == "node_attribute_set"
            and eff.get("target") == "local_flood_threshold"
        )

    def _snapshot_exposure(self) -> torch.Tensor | None:
        """Build-time `exposure` column of the residential nodes (the value
        restored while a zone is unprotected); None when absent / switch off."""
        assert self.graph is not None
        if not self.no_stack_sandbags:
            return None
        col = self._col("residential", "exposure")
        if col is None:
            return None
        return self.graph["residential"].x[:, col].clone()

    def _protected_zones(self) -> torch.Tensor | None:
        """Bool over residential nodes: local_flood_threshold above
        thresholds.road_flood_default (a landed sandbag) OR a sandbag effect
        targeting the zone pending in the latency queue."""
        assert self.graph is not None
        if "residential" not in self.graph.node_types:
            return None
        local_th_col = self._col("residential", "local_flood_threshold")
        x = self.graph["residential"].x
        n = int(x.shape[0])
        protected = torch.zeros(n, dtype=torch.bool)
        if local_th_col is not None:
            base = float(self.config["thresholds"]["road_flood_default"])
            protected |= x[:, local_th_col] > base + 1e-6
        for entry in self._effect_queue:
            action = self.plan.action_by_id(entry["action_id"])
            tgt = entry.get("target_idx")
            if tgt is not None and 0 <= int(tgt) < n and self._is_sandbag_action(action):
                protected[int(tgt)] = True
        return protected

    def _refresh_sandbag_eligibility(self) -> None:
        """`plan.no_stack_sandbags`: write exposure = 0 on protected zones and
        the build-time exposure on the others, so the plan precondition
        `node.exposure > 0` (compute_mask / select_target, plan/mask.py, not
        edited) skips already-protected zones. No-op when the switch is off
        (instance A: the exposure column is never touched)."""
        if not self.no_stack_sandbags or self._exposure_orig is None:
            return
        assert self.graph is not None
        col = self._col("residential", "exposure")
        if col is None:
            return
        protected = self._protected_zones()
        if protected is None or protected.shape[0] != self._exposure_orig.shape[0]:
            return
        x = self.graph["residential"].x
        x[:, col] = torch.where(protected, torch.zeros_like(self._exposure_orig), self._exposure_orig)

    def _col(self, node_type: str, attr: str) -> int | None:
        assert self.graph is not None
        if node_type not in self.graph.node_types:
            return None
        names = list(self.graph[node_type].feature_names)
        try:
            return feature_index(names, attr)
        except KeyError:
            return None
