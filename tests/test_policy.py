"""M2 smoke tests — GAT actor-critic + PPO trainer + checkpoint round-trip.

Acceptance gate per AUTORESEARCH.md M2: a checkpoint produced by
ppo_trainer.train() must be loadable by eval.run_eval._build_real_policy_fn,
and the loaded policy must produce in-mask actions for every env step.

Tests use lido_synthetic config (small graph, fast env reset) and a tiny
training budget to keep pytest under a minute on the laptop.
"""

from __future__ import annotations

import shutil
import sys
import warnings
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from gnn_drl_ews.config import load_config
from gnn_drl_ews.env import EWSEnv
from gnn_drl_ews.eval.run_eval import _build_real_policy_fn, _load_policy_or_fallback
from gnn_drl_ews.policy.gat_actor_critic import GATActorCritic, build_actor_critic
from gnn_drl_ews.policy.ppo_trainer import train


SYNTH_CFG = REPO_ROOT / "configs" / "lido_synthetic.yaml"


# ---------------------------------------------------------------------------
# 1. GAT actor-critic
# ---------------------------------------------------------------------------

def test_gat_forward_returns_distribution_and_value():
    cfg = load_config(SYNTH_CFG)
    env = EWSEnv(cfg)
    graph, state, mask = env.reset(seed=0)
    policy = build_actor_critic(graph, env.plan.action_count)
    dist, value = policy(graph, state, mask)
    assert dist.probs.shape[0] == env.plan.action_count
    # Value is a scalar tensor.
    assert value.dim() == 0
    # Sampled action is legal.
    a = dist.sample()
    assert bool(mask[a.item()])


def test_gat_masked_logits_zero_out_illegal_actions():
    cfg = load_config(SYNTH_CFG)
    env = EWSEnv(cfg)
    graph, state, mask = env.reset(seed=0)
    policy = build_actor_critic(graph, env.plan.action_count)
    dist, _ = policy(graph, state, mask)
    # Probability of any illegal action must be exactly 0.
    illegal = (~mask.bool()).nonzero(as_tuple=False).view(-1)
    for i in illegal:
        assert dist.probs[i].item() == 0.0


def test_gat_evaluate_returns_log_prob_value_entropy():
    cfg = load_config(SYNTH_CFG)
    env = EWSEnv(cfg)
    graph, state, mask = env.reset(seed=0)
    policy = build_actor_critic(graph, env.plan.action_count)
    dist, _ = policy(graph, state, mask)
    a = dist.sample()
    lp, v, ent = policy.evaluate(graph, state, mask, a)
    assert lp.dim() == 0
    assert v.dim() == 0
    assert ent.dim() == 0


# ---------------------------------------------------------------------------
# 2. PPO trainer smoke (small budget, fast)
# ---------------------------------------------------------------------------

def test_ppo_trainer_smoke_produces_checkpoint(tmp_path):
    """Train for 256 timesteps (1 rollout cycle) and confirm we get a
    checkpoint with the expected schema."""
    cfg = load_config(SYNTH_CFG)
    out = tmp_path / "smoke"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        outcome = train(cfg, out, seed=0, total_timesteps_override=256, quiet=True)
    assert outcome.checkpoint_path.exists()
    assert outcome.checkpoint_path.stat().st_size > 1000  # not a stub
    blob = torch.load(outcome.checkpoint_path, map_location="cpu", weights_only=False)
    assert "policy_state_dict" in blob
    assert "policy_config" in blob
    cfg_blob = blob["policy_config"]
    for k in ("hidden_dim", "num_layers", "action_count",
              "node_feature_dims", "edge_types",
              "feature_scales", "global_scales"):
        assert k in cfg_blob, f"checkpoint policy_config missing {k}"
    # Default policy.scale_inputs=True -> the derived scales are recorded.
    assert cfg_blob["feature_scales"] is not None
    assert cfg_blob["global_scales"] is not None
    assert set(cfg_blob["feature_scales"]) == set(cfg_blob["node_feature_dims"])


# ---------------------------------------------------------------------------
# 3. End-to-end: trainer -> checkpoint -> run_eval real-policy load
# ---------------------------------------------------------------------------

def test_ppo_checkpoint_round_trips_through_run_eval_loader(tmp_path):
    """The checkpoint format ppo_trainer writes is exactly what run_eval's
    real-policy loader expects."""
    cfg = load_config(SYNTH_CFG)
    out = tmp_path / "round_trip"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        outcome = train(cfg, out, seed=0, total_timesteps_override=256, quiet=True)

    # Should NOT fall back to random-masked since the .pt checkpoint is real.
    # (_load_policy_or_fallback swallows loader errors with a warning, so
    # check for the real-policy handle explicitly — a silent fallback would
    # make this acceptance gate vacuous.)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        policy_fn = _load_policy_or_fallback(outcome.checkpoint_path)
    assert hasattr(policy_fn, "policy"), (
        "run_eval fell back to the random-masked policy: the trainer checkpoint "
        "did not load through _build_real_policy_fn"
    )
    # Wave 2: the loader must pass policy_config["global_features"] through.
    # The default tuple is 6 wide like the legacy one, so a loader that
    # drops the key loads the weights WITHOUT error and silently feeds the
    # clock slots -> check the tuple, not just the load.
    blob = torch.load(outcome.checkpoint_path, map_location="cpu", weights_only=False)
    assert tuple(policy_fn.policy.global_features) == tuple(blob["policy_config"]["global_features"]), (
        "run_eval._build_real_policy_fn does not pass policy_config['global_features'] "
        "to GATActorCritic — the rebuilt policy reads the legacy clock features"
    )
    # Sanity: the loaded policy_fn produces in-mask actions.
    env = EWSEnv(cfg)
    import numpy as np
    graph, state, mask = env.reset(seed=42)
    rng = np.random.default_rng(42)
    a = policy_fn(graph, state, mask, rng)
    assert isinstance(a, int)
    assert 0 <= a < env.plan.action_count
    assert bool(mask[a]), f"loaded policy proposed illegal action {a}"


def test_run_eval_real_policy_loader_rejects_bad_checkpoint(tmp_path):
    """Loader raises ValueError on a checkpoint missing required keys."""
    bad = tmp_path / "bad.pt"
    torch.save({"not_what_we_expect": True}, bad)
    try:
        _build_real_policy_fn(bad)
    except ValueError:
        return
    raise AssertionError("expected ValueError for malformed checkpoint")


def test_gat_forward_batch_returns_distribution_and_values():
    """M2.1: vectorised forward over a Batch of B HeteroData graphs."""
    from torch_geometric.data import Batch
    cfg = load_config(SYNTH_CFG)
    env_a = EWSEnv(cfg)
    env_b = EWSEnv(cfg)
    g_a, s_a, m_a = env_a.reset(seed=0)
    g_b, s_b, m_b = env_b.reset(seed=1)
    policy = build_actor_critic(g_a, env_a.plan.action_count)

    batch = Batch.from_data_list([g_a, g_b])
    masks = torch.stack([m_a, m_b])
    dist, values = policy.forward_batch(batch, [s_a, s_b], masks)
    assert dist.probs.shape == (2, env_a.plan.action_count)
    assert values.shape == (2,)
    actions = dist.sample()
    assert actions.shape == (2,)
    # Both sampled actions must be in their respective masks.
    assert bool(masks[0, actions[0].item()])
    assert bool(masks[1, actions[1].item()])


def test_gat_forward_batch_matches_forward_single_env():
    """For a single-graph batch, forward_batch should match forward()."""
    from torch_geometric.data import Batch
    cfg = load_config(SYNTH_CFG)
    env = EWSEnv(cfg)
    graph, state, mask = env.reset(seed=42)
    policy = build_actor_critic(graph, env.plan.action_count)
    policy.eval()

    with torch.no_grad():
        d1, v1 = policy(graph, state, mask)
        d2, v2 = policy.forward_batch(
            Batch.from_data_list([graph]), [state], mask.unsqueeze(0),
        )
    # Probabilities should be the same up to numerical noise.
    assert torch.allclose(d1.probs, d2.probs[0], atol=1e-5)
    assert torch.allclose(v1, v2[0], atol=1e-5)


def test_apply_change_writes_self_contained_config(tmp_path):
    """Regression for the M2 droplet bug: the loop's apply_change must
    write a fully-resolved YAML (no `extends:`) so the trainer subprocess
    can `load_config` it without needing default.yaml in the same dir.
    Mimics the loop path via the load -> mutate -> dump sequence."""
    import yaml
    from gnn_drl_ews.config import load_config

    src = REPO_ROOT / "configs" / "lido_synthetic.yaml"
    cfg = load_config(src)              # resolves extends: default.yaml
    cfg["training"]["entropy_coef"] = 0.025

    out = tmp_path / "applied" / "lido_synthetic.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    # The dumped file must NOT carry an extends: key.
    with open(out, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    assert "extends" not in raw, "applied config still references extends:; trainer would fail"

    # And load_config'ing it from a directory that has NO default.yaml works.
    reloaded = load_config(out)
    assert reloaded["training"]["entropy_coef"] == 0.025
    # A handful of inherited keys made it through the merge.
    assert "thresholds" in reloaded
    assert "graph" in reloaded


def test_run_eval_falls_back_for_stub_checkpoint(tmp_path):
    """`.pt.stub` checkpoints (written by stub-training mode): the default
    strict loader refuses them (a sweep must never report a random policy
    as PPO); `strict=False` keeps the legacy random-masked fallback."""
    from gnn_drl_ews.eval.run_eval import CheckpointLoadError
    stub = tmp_path / "checkpoint_seed0.pt.stub"
    stub.write_text("stub", encoding="utf-8")
    import pytest
    with pytest.raises(CheckpointLoadError):
        _load_policy_or_fallback(stub)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        policy_fn = _load_policy_or_fallback(stub, strict=False)
    # Random-masked policy returns a callable; can't easily sniff the closure,
    # but we can verify it doesn't raise on a normal env step.
    cfg = load_config(SYNTH_CFG)
    env = EWSEnv(cfg)
    import numpy as np
    graph, state, mask = env.reset(seed=0)
    rng = np.random.default_rng(0)
    a = policy_fn(graph, state, mask, rng)
    assert 0 <= a < env.plan.action_count


# ---------------------------------------------------------------------------
# 4. Fixed input feature scaling (reward-v2 §6)
# ---------------------------------------------------------------------------

def _policy_config_blob(policy: GATActorCritic, *, legacy: bool = False) -> dict:
    """Mirror of the checkpoint dict ppo_trainer.train() writes. With
    legacy=True the scale keys are omitted (pre-scaling checkpoint)."""
    cfg = {
        "hidden_dim": policy.hidden_dim,
        "num_layers": policy.num_layers,
        "action_count": policy.action_count,
        "node_feature_dims": policy.node_feature_dims,
        "edge_types": policy.edge_types,
    }
    if not legacy:
        cfg["feature_scales"] = policy.feature_scales
        cfg["global_scales"] = policy.global_scales
    return {"policy_state_dict": policy.state_dict(), "policy_config": cfg}


def _logits(policy: GATActorCritic, graph, state, mask) -> torch.Tensor:
    policy.eval()
    with torch.no_grad():
        dist, value = policy(graph, state, mask)
    return dist.logits, value


def test_input_scales_derived_from_feature_names():
    """Scales follow the §6 table, keyed by feature NAME per node type."""
    from gnn_drl_ews.policy.gat_actor_critic import GLOBAL_FEATURES
    cfg = load_config(SYNTH_CFG)
    env = EWSEnv(cfg)
    graph, _, _ = env.reset(seed=0)
    policy = build_actor_critic(graph, env.plan.action_count)
    expected = {
        "elevation": 0.01, "water_level": 0.01, "forecast_water_level": 0.01,
        "local_flood_threshold": 0.01, "flood_threshold": 0.01,
        "population": 0.001, "vulnerable_pop": 0.001,
        "capacity": 0.01, "occupancy": 0.01, "resources": 0.2,
    }
    for nt in policy.node_types:
        names = list(graph[nt].feature_names)
        assert len(policy.feature_scales[nt]) == len(names) == policy.node_feature_dims[nt]
        for name, scale in zip(names, policy.feature_scales[nt]):
            assert scale == expected.get(name, 1.0), (nt, name, scale)
    assert list(GLOBAL_FEATURES) == [
        "forecast_tide", "forecast_wind_wave", "storm_phase",
        "time_remaining", "resources", "preparedness",
    ]
    assert policy.global_scales == [0.01, 0.1, 1.0, 1.0, 0.2, 1.0]
    # Buffers, not parameters: they must not receive gradients.
    param_names = {n for n, _ in policy.named_parameters()}
    for nt in policy.node_types:
        assert f"feature_scale__{nt}" not in param_names
        assert f"feature_scale__{nt}" in dict(policy.named_buffers())
    assert "global_scale" in dict(policy.named_buffers())


def test_scaling_is_actually_applied_to_inputs():
    """Scaled and unscaled models with identical weights must differ, and
    the scaled model's encoder inputs must be O(1)."""
    cfg = load_config(SYNTH_CFG)
    env = EWSEnv(cfg)
    graph, state, mask = env.reset(seed=3)
    torch.manual_seed(0)
    scaled = build_actor_critic(graph, env.plan.action_count, scale_inputs=True)
    torch.manual_seed(0)
    unscaled = build_actor_critic(graph, env.plan.action_count, scale_inputs=False)
    # Same weights (same seed, same parameter shapes).
    for (n1, p1), (n2, p2) in zip(scaled.named_parameters(), unscaled.named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2)
    l_s, _ = _logits(scaled, graph, state, mask)
    l_u, _ = _logits(unscaled, graph, state, mask)
    assert not torch.allclose(l_s, l_u), "scaling had no effect on logits"
    # Encoder inputs are bounded after scaling (raw cm / head counts are not).
    with torch.no_grad():
        for nt in scaled.node_types:
            assert scaled._scaled_x(nt, graph[nt].x).abs().max() < 10.0
            assert torch.equal(unscaled._scaled_x(nt, graph[nt].x), graph[nt].x)
        assert scaled._global_vector(state).abs().max() < 10.0
        assert unscaled._global_vector(state)[0].item() == float(state["forecast_tide"])


def test_scaled_checkpoint_round_trips_through_run_eval_loader(tmp_path):
    """(a) policy_config carries the scales; the loader rebuilds a module
    whose logits match the in-memory scaled policy exactly."""
    cfg = load_config(SYNTH_CFG)
    env = EWSEnv(cfg)
    graph, state, mask = env.reset(seed=7)
    policy = build_actor_critic(graph, env.plan.action_count, scale_inputs=True)
    ckpt = tmp_path / "scaled.pt"
    torch.save(_policy_config_blob(policy), ckpt)

    policy_fn = _build_real_policy_fn(ckpt)
    loaded = policy_fn.policy
    assert loaded.scale_node_features and loaded.scale_global_features
    assert loaded.feature_scales == policy.feature_scales
    assert loaded.global_scales == policy.global_scales

    # Compare on several distinct observations along an episode.
    l0, v0 = _logits(policy, graph, state, mask)
    l1, v1 = _logits(loaded, graph, state, mask)
    assert torch.allclose(l0, l1, atol=1e-6) and torch.allclose(v0, v1, atol=1e-6)
    import numpy as np
    rng = np.random.default_rng(7)
    for _ in range(5):
        a = policy_fn(graph, state, mask, rng)
        assert bool(mask[a])
        graph, state, r, done, info = env.step(a)
        mask = info.get("mask", mask)
        if done:
            break
        l0, v0 = _logits(policy, graph, state, mask)
        l1, v1 = _logits(loaded, graph, state, mask)
        assert torch.allclose(l0, l1, atol=1e-6) and torch.allclose(v0, v1, atol=1e-6)


def test_legacy_checkpoint_without_scale_keys_loads_unscaled(tmp_path):
    """(b) a pre-scaling checkpoint (no feature_scales/global_scales keys)
    loads through the same loader and behaves exactly like the unscaled
    in-memory model."""
    cfg = load_config(SYNTH_CFG)
    env = EWSEnv(cfg)
    graph, state, mask = env.reset(seed=11)
    unscaled = build_actor_critic(graph, env.plan.action_count, scale_inputs=False)
    ckpt = tmp_path / "legacy.pt"
    torch.save(_policy_config_blob(unscaled, legacy=True), ckpt)

    policy_fn = _build_real_policy_fn(ckpt)
    loaded = policy_fn.policy
    assert not loaded.scale_node_features and not loaded.scale_global_features
    assert loaded.feature_scales is None and loaded.global_scales is None
    assert not [n for n, _ in loaded.named_buffers()]
    l0, v0 = _logits(unscaled, graph, state, mask)
    l1, v1 = _logits(loaded, graph, state, mask)
    assert torch.equal(l0, l1) and torch.equal(v0, v1)


def test_scaled_state_dict_cannot_silently_load_into_unscaled_model():
    """The scale buffers travel in the state_dict, so mixing a scaled
    checkpoint with an unscaled module (or vice versa) is a hard error
    rather than a silent behaviour change."""
    cfg = load_config(SYNTH_CFG)
    env = EWSEnv(cfg)
    graph, _, _ = env.reset(seed=0)
    scaled = build_actor_critic(graph, env.plan.action_count, scale_inputs=True)
    unscaled = build_actor_critic(graph, env.plan.action_count, scale_inputs=False)
    import pytest
    with pytest.raises(RuntimeError):
        unscaled.load_state_dict(scaled.state_dict())
    with pytest.raises(RuntimeError):
        scaled.load_state_dict(unscaled.state_dict())


def test_scale_length_mismatch_is_rejected():
    cfg = load_config(SYNTH_CFG)
    env = EWSEnv(cfg)
    graph, _, _ = env.reset(seed=0)
    ok = build_actor_critic(graph, env.plan.action_count, scale_inputs=True)
    import pytest
    bad = dict(ok.feature_scales)
    bad["road"] = bad["road"] + [1.0]
    with pytest.raises(ValueError):
        GATActorCritic(
            node_feature_dims=ok.node_feature_dims, edge_feature_dim=0,
            edge_types=ok.edge_types, action_count=ok.action_count,
            feature_scales=bad, global_scales=ok.global_scales,
        )
    with pytest.raises(ValueError):
        GATActorCritic(
            node_feature_dims=ok.node_feature_dims, edge_feature_dim=0,
            edge_types=ok.edge_types, action_count=ok.action_count,
            feature_scales=ok.feature_scales, global_scales=ok.global_scales[:-1],
        )


def test_forward_batch_matches_forward_with_scaling_on():
    """(d) per-row equality between the batched and single-graph paths
    with scaling active — covers both the node-feature multiply (which
    broadcasts over the concatenated batch rows) and the global vector."""
    from torch_geometric.data import Batch
    cfg = load_config(SYNTH_CFG)
    env_a, env_b, env_c = EWSEnv(cfg), EWSEnv(cfg), EWSEnv(cfg)
    obs = [env_a.reset(seed=1), env_b.reset(seed=2), env_c.reset(seed=3)]
    # Advance one env so the global vectors differ across the batch.
    g, s, _, _, info = env_c.step(0)
    obs[2] = (g, s, info.get("mask", obs[2][2]))
    graphs = [o[0] for o in obs]; states = [o[1] for o in obs]
    masks = torch.stack([o[2] for o in obs])
    policy = build_actor_critic(graphs[0], env_a.plan.action_count, scale_inputs=True)
    assert policy.scale_node_features and policy.scale_global_features
    policy.eval()
    with torch.no_grad():
        d_b, v_b = policy.forward_batch(Batch.from_data_list(graphs), states, masks)
        for i in range(3):
            d_i, v_i = policy(graphs[i], states[i], masks[i])
            assert torch.allclose(d_i.probs, d_b.probs[i], atol=1e-5), i
            assert torch.allclose(v_i, v_b[i], atol=1e-5), i


def test_ppo_trainer_scale_inputs_false_writes_unscaled_checkpoint(tmp_path):
    """policy.scale_inputs: false -> checkpoint carries None scales and the
    loader rebuilds the legacy unscaled module."""
    cfg = load_config(SYNTH_CFG)
    cfg.setdefault("policy", {})["scale_inputs"] = False
    out = tmp_path / "unscaled"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        outcome = train(cfg, out, seed=0, total_timesteps_override=256, quiet=True)
    blob = torch.load(outcome.checkpoint_path, map_location="cpu", weights_only=False)
    assert blob["policy_config"]["feature_scales"] is None
    assert blob["policy_config"]["global_scales"] is None
    loaded = _build_real_policy_fn(outcome.checkpoint_path).policy
    assert not loaded.scale_node_features and not loaded.scale_global_features


# ---------------------------------------------------------------------------
# 5. Wave 2 (design §8): global_features config (clock leak), nomsg
#    ablation, full seeding, train_log.jsonl diagnostics
# ---------------------------------------------------------------------------

import json
import random

import numpy as np
import pytest

from gnn_drl_ews.policy.gat_actor_critic import (
    CLOCK_FEATURES,
    DEFAULT_GLOBAL_FEATURES,
    GLOBAL_FEATURES,
    global_scales_from_names,
)
from gnn_drl_ews.policy.ppo_trainer import _LOG_KEYS, seed_everything

# 4 envs x 32-step rollouts -> 512 total steps = 4 PPO updates (the config
# default 8 envs x 256 would never reach an update in a 512-step smoke).
_FAST_TRAIN = {"num_envs": 4, "rollout_length": 32, "minibatch_size": 32, "epochs": 2}


def _fast_cfg() -> dict:
    cfg = load_config(SYNTH_CFG)
    cfg["training"].update(_FAST_TRAIN)
    return cfg


def _train_quiet(cfg: dict, out: Path, *, seed: int = 0, steps: int = 512, cache_graph: bool = True):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return train(cfg, out, seed=seed, total_timesteps_override=steps,
                     quiet=True, cache_graph=cache_graph)


def _rebuild_from_checkpoint(path: Path) -> GATActorCritic:
    """Mirror of run_eval._build_real_policy_fn INCLUDING the wave-2
    `global_features` pass-through (the two-line change owed in run_eval).
    Absent key -> legacy clock-bearing tuple, exactly like the loader."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    cfg = blob["policy_config"]
    policy = GATActorCritic(
        node_feature_dims=cfg["node_feature_dims"], edge_feature_dim=0,
        edge_types=cfg["edge_types"], action_count=cfg["action_count"],
        hidden_dim=cfg.get("hidden_dim", 64), num_layers=cfg.get("num_layers", 2),
        global_features=tuple(cfg.get("global_features") or GLOBAL_FEATURES),
        feature_scales=cfg.get("feature_scales"), global_scales=cfg.get("global_scales"),
    )
    policy.load_state_dict(blob["policy_state_dict"])
    policy.eval()
    return policy


def _walk(env: EWSEnv, seed: int, n: int = 6):
    """Yield (graph, state, mask) along a short random-legal trajectory."""
    graph, state, mask = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    for _ in range(n):
        yield graph, state, mask
        legal = np.where(np.asarray(mask, dtype=bool))[0]
        graph, state, _r, done, info = env.step(int(rng.choice(legal)))
        mask = info.get("mask", mask)
        if done:
            break


def test_default_config_global_features_exclude_clocks():
    """default.yaml ships DEFAULT_GLOBAL_FEATURES (no storm_phase /
    time_remaining); lido_real inherits it and sets gamma 1.0."""
    cfg = load_config(SYNTH_CFG)
    gf = cfg["policy"]["global_features"]
    assert list(gf) == list(DEFAULT_GLOBAL_FEATURES) == [
        "forecast_tide", "forecast_max_6h", "forecast_max_12h",
        "forecast_wind_wave", "resources", "preparedness",
    ]
    assert not set(gf) & set(CLOCK_FEATURES)
    assert set(CLOCK_FEATURES) <= set(GLOBAL_FEATURES)  # legacy tuple keeps them
    assert cfg["training"]["gamma"] == 0.99
    assert cfg["training"]["num_envs"] == 8
    assert cfg["training"]["entropy_coef"] == 0.01
    real = load_config(REPO_ROOT / "configs" / "lido_real.yaml")
    assert list(real["policy"]["global_features"]) == list(DEFAULT_GLOBAL_FEATURES)
    assert real["training"]["gamma"] == 1.0


def test_default_global_scales_vector_and_unknown_name_warning():
    assert global_scales_from_names(DEFAULT_GLOBAL_FEATURES) == [0.01, 0.01, 0.01, 0.1, 0.2, 1.0]
    assert global_scales_from_names(GLOBAL_FEATURES) == [0.01, 0.1, 1.0, 1.0, 0.2, 1.0]
    with pytest.warns(UserWarning, match="not_a_state_key"):
        assert global_scales_from_names(("forecast_tide", "not_a_state_key")) == [0.01, 1.0]


def test_build_actor_critic_follows_configured_global_features():
    """The feature tuple drives the head width, the scale vector and what
    `_global_vector` reads; a missing state key reads as 0.0."""
    cfg = load_config(SYNTH_CFG)
    env = EWSEnv(cfg)
    graph, state, _mask = env.reset(seed=0)
    policy = build_actor_critic(graph, env.plan.action_count,
                                global_features=cfg["policy"]["global_features"])
    assert policy.global_features == DEFAULT_GLOBAL_FEATURES
    assert policy.global_scales == [0.01, 0.01, 0.01, 0.1, 0.2, 1.0]
    assert policy.actor[0].in_features == policy.hidden_dim * len(policy.node_types) + 6
    with torch.no_grad():
        vec = policy._global_vector(state)
    assert vec.shape == (6,)
    assert vec[0].item() == pytest.approx(state["forecast_tide"] * 0.01)
    for i, key in ((1, "forecast_max_6h"), (2, "forecast_max_12h")):
        expected = state.get(key, 0.0) * 0.01
        assert vec[i].item() == pytest.approx(expected), key
    assert vec[4].item() == pytest.approx(state["resources"] * 0.2)
    # Clocks never reach the heads under the default set, whereas the legacy
    # build reads them.
    legacy = build_actor_critic(graph, env.plan.action_count)
    assert legacy.global_features == GLOBAL_FEATURES
    with torch.no_grad():
        lvec = legacy._global_vector(state)
    assert lvec[3].item() == pytest.approx(state["time_remaining"])
    assert "time_remaining" not in policy.global_features
    # A duplicated name is a config error, not a silent double-feature.
    with pytest.raises(ValueError):
        build_actor_critic(graph, env.plan.action_count,
                           global_features=("forecast_tide", "forecast_tide"))


def test_global_features_round_trip_through_checkpoint(tmp_path):
    """(a) the trainer writes policy_config['global_features'] = the config
    list; (b) a module rebuilt from policy_config alone produces logits
    identical to one rebuilt from the sample graph; (c) the legacy loader
    path (no global_features kwarg) can NOT load this checkpoint — which is
    why run_eval._build_real_policy_fn must pass the key through."""
    cfg = _fast_cfg()
    outcome = _train_quiet(cfg, tmp_path / "gf", steps=256)
    blob = torch.load(outcome.checkpoint_path, map_location="cpu", weights_only=False)
    pc = blob["policy_config"]
    assert pc["global_features"] == list(DEFAULT_GLOBAL_FEATURES)
    assert pc["global_scales"] == [0.01, 0.01, 0.01, 0.1, 0.2, 1.0]

    env = EWSEnv(cfg)
    graph, _, _ = env.reset(seed=5)
    from_graph = build_actor_critic(graph, env.plan.action_count,
                                    global_features=pc["global_features"])
    from_graph.load_state_dict(blob["policy_state_dict"])
    from_graph.eval()
    from_cfg = _rebuild_from_checkpoint(outcome.checkpoint_path)
    assert from_cfg.global_features == DEFAULT_GLOBAL_FEATURES
    for graph, state, mask in _walk(env, seed=5):
        l0, v0 = _logits(from_graph, graph, state, mask)
        l1, v1 = _logits(from_cfg, graph, state, mask)
        assert torch.equal(l0, l1) and torch.equal(v0, v1)
        assert bool(mask[l1.argmax()])

    # Legacy rebuild (what run_eval does before the 2-line change): the
    # global vector is 6 wide either way, so the size check passes but the
    # buffer / feature semantics differ -> must not be treated as equal.
    legacy = GATActorCritic(
        node_feature_dims=pc["node_feature_dims"], edge_feature_dim=0,
        edge_types=pc["edge_types"], action_count=pc["action_count"],
        hidden_dim=pc["hidden_dim"], num_layers=pc["num_layers"],
        feature_scales=pc["feature_scales"], global_scales=pc["global_scales"],
    )
    legacy.load_state_dict(blob["policy_state_dict"])
    assert legacy.global_features == GLOBAL_FEATURES != from_cfg.global_features
    # The two modules disagree once the state carries clock values.
    graph, state, mask = env.reset(seed=6)
    for _ in range(3):
        graph, state, _r, _d, info = env.step(0)
        mask = info.get("mask", mask)
    assert state["time_remaining"] < 1.0
    l_leg, _ = _logits(legacy, graph, state, mask)
    l_new, _ = _logits(from_cfg, graph, state, mask)
    assert not torch.allclose(l_leg, l_new), "loader without global_features would silently mis-wire the inputs"


def test_legacy_policy_config_without_global_features_key_loads_clock_model(tmp_path):
    """A pre-wave-2 checkpoint (no `global_features` key) rebuilds with the
    legacy tuple through the UNCHANGED run_eval loader and matches exactly."""
    cfg = load_config(SYNTH_CFG)
    env = EWSEnv(cfg)
    graph, state, mask = env.reset(seed=9)
    legacy = build_actor_critic(graph, env.plan.action_count)   # default = GLOBAL_FEATURES
    ckpt = tmp_path / "legacy_gf.pt"
    blob = _policy_config_blob(legacy)
    assert "global_features" not in blob["policy_config"]
    torch.save(blob, ckpt)
    loaded = _build_real_policy_fn(ckpt).policy
    assert loaded.global_features == GLOBAL_FEATURES
    assert _rebuild_from_checkpoint(ckpt).global_features == GLOBAL_FEATURES
    for graph, state, mask in _walk(env, seed=9):
        l0, v0 = _logits(legacy, graph, state, mask)
        l1, v1 = _logits(loaded, graph, state, mask)
        assert torch.equal(l0, l1) and torch.equal(v0, v1)


def test_num_layers_zero_nomsg_forward_and_train(tmp_path):
    """`policy.num_layers: 0` = no message passing: empty conv stack, heads
    over pooled input projections + globals. Forward, batched forward,
    backward and a training smoke all work; the checkpoint rebuilds."""
    from torch_geometric.data import Batch
    cfg = _fast_cfg()
    cfg["policy"]["num_layers"] = 0
    env = EWSEnv(cfg)
    graph, state, mask = env.reset(seed=0)
    policy = build_actor_critic(graph, env.plan.action_count, num_layers=0,
                                global_features=cfg["policy"]["global_features"])
    assert len(policy.convs) == 0 and policy.num_layers == 0
    assert not [n for n, _ in policy.named_parameters() if n.startswith("convs")]
    dist, value = policy(graph, state, mask)
    assert dist.probs.shape == (env.plan.action_count,) and value.dim() == 0
    assert bool(mask[dist.sample().item()])
    d2, v2 = policy.forward_batch(Batch.from_data_list([graph, graph]), [state, state],
                                  torch.stack([mask, mask]))
    assert d2.probs.shape == (2, env.plan.action_count) and v2.shape == (2,)
    assert torch.allclose(d2.probs[0], dist.probs, atol=1e-5)
    lp, v, ent = policy.evaluate(graph, state, mask, dist.sample())
    (lp + v + ent).backward()
    assert policy.input_proj[policy.node_types[0]].weight.grad is not None
    with pytest.raises(ValueError):
        build_actor_critic(graph, env.plan.action_count, num_layers=-1)

    outcome = _train_quiet(cfg, tmp_path / "nomsg", steps=256)
    assert outcome.n_updates == 2
    blob = torch.load(outcome.checkpoint_path, map_location="cpu", weights_only=False)
    assert blob["policy_config"]["num_layers"] == 0
    assert not [k for k in blob["policy_state_dict"] if k.startswith("convs")]
    rebuilt = _rebuild_from_checkpoint(outcome.checkpoint_path)
    assert len(rebuilt.convs) == 0
    for graph, state, mask in _walk(env, seed=1):
        logits, _ = _logits(rebuilt, graph, state, mask)
        assert bool(mask[logits.argmax()])


def test_seed_everything_seeds_python_numpy_torch():
    def draw():
        return (random.random(), float(np.random.rand()), float(torch.rand(1).item()))
    g1 = seed_everything(5); a = draw(); r1 = g1.permutation(16)
    g2 = seed_everything(5); b = draw(); r2 = g2.permutation(16)
    assert a == b and (r1 == r2).all()
    seed_everything(6)
    assert draw() != a


@pytest.mark.skipif(torch.cuda.is_available(), reason="CUDA scatter kernels are not bitwise deterministic; determinism is asserted on CPU only")
def test_training_is_deterministic_under_seed(tmp_path):
    """Two train() calls with the same config + seed produce identical
    checkpoint state_dicts and identical train_log records (modulo wall
    clock); a different seed does not."""
    cfg = _fast_cfg()
    runs = [_train_quiet(cfg, tmp_path / f"run{i}", seed=3, steps=512, cache_graph=True)
            for i in range(2)]
    assert runs[0].n_updates == runs[1].n_updates == 4
    sds = [torch.load(r.checkpoint_path, map_location="cpu", weights_only=False)["policy_state_dict"]
           for r in runs]
    assert sds[0].keys() == sds[1].keys()
    for k in sds[0]:
        assert torch.equal(sds[0][k], sds[1][k]), k

    def _records(r):
        out = []
        for line in Path(r.train_log_path).read_text().splitlines():
            rec = json.loads(line); rec.pop("wall_s"); out.append(rec)
        return out
    assert _records(runs[0]) == _records(runs[1])
    assert runs[0].n_episodes == runs[1].n_episodes
    assert runs[0].mean_episodic_return == runs[1].mean_episodic_return

    other = _train_quiet(cfg, tmp_path / "other", seed=4, steps=512, cache_graph=True)
    sd_other = torch.load(other.checkpoint_path, map_location="cpu", weights_only=False)["policy_state_dict"]
    assert any(not torch.equal(sds[0][k], sd_other[k]) for k in sds[0])


def test_train_log_jsonl_written_with_expected_keys(tmp_path):
    """One JSON line per PPO update, always written (quiet only silences
    stdout), with the §8 diagnostics; metrics.json carries the last record."""
    cfg = _fast_cfg()
    out = tmp_path / "log"
    outcome = _train_quiet(cfg, out, steps=512)
    assert outcome.n_updates == 4
    log_path = out / "train_log.jsonl"
    assert outcome.train_log_path == log_path and log_path.exists()
    records = [json.loads(l) for l in log_path.read_text().splitlines()]
    assert len(records) == 4
    action_count = EWSEnv(cfg).plan.action_count
    for i, rec in enumerate(records, start=1):
        assert set(_LOG_KEYS) <= set(rec), sorted(set(_LOG_KEYS) - set(rec))
        assert rec["update"] == i
        assert rec["env_step"] == 32 * i and rec["total_steps"] == 128 * i
        assert rec["entropy"] >= 0.0
        assert rec["approx_kl"] is not None and rec["value_loss"] >= 0.0
        assert rec["clip_frac"] is not None and 0.0 <= rec["clip_frac"] <= 1.0
        assert rec["explained_variance"] is None or rec["explained_variance"] <= 1.0
        freq = rec["action_freq"]
        assert sorted(int(k) for k in freq) == list(range(action_count))
        assert sum(freq.values()) == pytest.approx(1.0)
        assert all(0.0 <= v <= 1.0 for v in freq.values())
    assert outcome.last_diagnostics == records[-1]
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["final_diagnostics"] == records[-1]
    assert metrics["n_updates"] == 4
    assert len(metrics["action_names"]) == action_count
    assert metrics["global_features"] == list(DEFAULT_GLOBAL_FEATURES)
    assert metrics["gamma"] == cfg["training"]["gamma"]
