"""Phase 1.5 smoke tests for the autoresearch loop's frozen scaffold.

Covers the four pieces built in Phase 1:
  1.1 build_holdout_set.py + lido_holdout.csv      — bin balance, exclusion, byte-identity
  1.2 plan_compliance.py                           — on-time / late / vacuous mandates
  1.3 hazards/real.py holdout_exclusions filter    — uniform skips holdout, named_event bypasses
  1.4 eval/run_eval.py                             — schema, NaN-free, range-valid

Acceptance per notes/AUTORESEARCH.md §Phase 1.5: existing 3 baseline tests
still pass, ~10 new ones land, total runtime under 60 s.

Wave 2 (REWARD_V2_DESIGN.md §8) adds, at the bottom of this file:
  - run_eval's default window set is data/eval/test.csv (legacy
    lido_holdout.csv stays on disk and is passed explicitly here)
  - strict checkpoint loading (CheckpointLoadError, never a silent random policy)
  - forecast_tide recorded per trajectory entry
  - absolute person-hour metrics = normalised × P; mandates_auto reader
  - scripts/sweep_v2.py dotted overrides (ints) + summary rendering
  - scripts/eval_baselines_v2.py --policies filter + (τ, q, h) naming
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from gnn_drl_ews.config import load_config
from gnn_drl_ews.eval.plan_compliance import (
    COMPLIANCE_K,
    MANDATE_ACTIONS,
    compliance,
)
from gnn_drl_ews.eval.run_eval import (
    ABSOLUTE_METRICS,
    DEFAULT_HOLDOUT_CSV,
    LEGACY_HOLDOUT_CSV,
    CheckpointLoadError,
    run_eval,
)
from gnn_drl_ews.hazards.real import generate_real_hazard
from gnn_drl_ews.plan import load_plan


HOLDOUT_CSV = REPO_ROOT / "data" / "eval" / "lido_holdout.csv"   # legacy 20-window set (explicit)
HOLDOUT_META = REPO_ROOT / "data" / "eval" / "metadata.json"
TEST_CSV = REPO_ROOT / "data" / "eval" / "test.csv"
TUNE_CSV = REPO_ROOT / "data" / "eval" / "tune.csv"
LIDO_PLAN = REPO_ROOT / "plans" / "lido.yaml"
SCRIPTS = REPO_ROOT / "scripts"


# ---------------------------------------------------------------------------
# 1.1 — Holdout set
# ---------------------------------------------------------------------------

def test_holdout_csv_exists_and_loads():
    assert HOLDOUT_CSV.exists(), f"missing {HOLDOUT_CSV}; run scripts/build_holdout_set.py"
    df = pd.read_csv(HOLDOUT_CSV)
    assert list(df.columns) == ["start_iso", "peak_cm", "bin"]
    assert len(df) == 20


def test_holdout_bin_balance():
    df = pd.read_csv(HOLDOUT_CSV)
    counts = df["bin"].value_counts().to_dict()
    assert counts == {"low": 5, "medium": 5, "high": 5, "severe": 5}


def test_holdout_excludes_22nov2022_named_event():
    """The 22 Nov 2022 surge is reserved for the §6 paper figure and must
    not appear in the per-iteration holdout. Buffer is +/- 48 h."""
    df = pd.read_csv(HOLDOUT_CSV)
    starts = pd.to_datetime(df["start_iso"])
    event = pd.Timestamp("2022-11-22 00:00")
    for s in starts:
        delta = abs((s - event).total_seconds()) / 3600.0
        assert delta > 48, f"window {s} is {delta:.1f} h from named event (must be > 48)"


def test_holdout_byte_identical_on_rerun(tmp_path):
    """Two consecutive runs of build_holdout_set.py with --refresh produce
    byte-identical CSV. This is what makes the eval harness comparable
    across loop iterations."""
    out_dir = tmp_path / "eval"
    out_dir.mkdir()
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "build_holdout_set.py"),
        "--out", str(out_dir),
        "--refresh",
    ]
    r1 = subprocess.run(cmd, capture_output=True, text=True)
    assert r1.returncode == 0, f"first run failed: {r1.stderr}"
    bytes1 = (out_dir / "lido_holdout.csv").read_bytes()
    r2 = subprocess.run(cmd, capture_output=True, text=True)
    assert r2.returncode == 0, f"second run failed: {r2.stderr}"
    bytes2 = (out_dir / "lido_holdout.csv").read_bytes()
    assert bytes1 == bytes2, "build_holdout_set.py is not byte-deterministic"


def test_holdout_metadata_strict_json():
    """metadata.json must parse with strict JSON (no Infinity / NaN literals)
    so it round-trips cleanly through any standards-compliant parser."""
    raw = HOLDOUT_META.read_text(encoding="utf-8")
    # Strict mode rejects Infinity / NaN.
    parsed = json.loads(raw)
    assert parsed["seed"] == 42
    assert parsed["n_per_bin"] == 5
    assert parsed["window_hours"] == 24
    # Bin-edges with open ends use null, not Infinity.
    assert parsed["bin_edges_cm"]["low"][0] is None
    assert parsed["bin_edges_cm"]["severe"][1] is None


# ---------------------------------------------------------------------------
# 1.2 — Plan-compliance metric
# ---------------------------------------------------------------------------

def _plan():
    return load_plan(LIDO_PLAN)


def _mask_with(plan, legal_action_ids: set[str]) -> list[bool]:
    """Build a length-action_count mask where the named ids are True."""
    return [aid in legal_action_ids for aid in plan.action_ids]


def test_compliance_no_mandates_returns_one():
    """Low-severity windows where forecast_tide never crosses alert/full_evac:
    no mandate is ever triggered, so compliance is vacuously 1.0."""
    plan = _plan()
    # Mandates (issue_alert, full_evacuation) NEVER legal in the trajectory.
    legal_no_mandates = {"monitor", "deploy_sandbags"}
    trajectory = [
        {"mask": _mask_with(plan, legal_no_mandates), "action_id": "monitor"}
        for _ in range(10)
    ]
    assert compliance(trajectory, plan) == 1.0


def test_compliance_all_satisfied_returns_one():
    """Mandate triggered at step 3 (mask flips false→true), fired at step 3.
    Within window. Should be 1.0."""
    plan = _plan()
    base_legal = {"monitor"}
    trig_legal = {"monitor", "issue_alert"}
    trajectory = [
        {"mask": _mask_with(plan, base_legal), "action_id": "monitor"},
        {"mask": _mask_with(plan, base_legal), "action_id": "monitor"},
        {"mask": _mask_with(plan, base_legal), "action_id": "monitor"},
        {"mask": _mask_with(plan, trig_legal), "action_id": "issue_alert"},
        {"mask": _mask_with(plan, trig_legal), "action_id": "monitor"},
    ]
    assert compliance(trajectory, plan) == 1.0


def test_compliance_one_late_returns_zero_for_single_trigger():
    """Mandate triggered at step 3, fired at step 7 (well outside K=2 window
    even with latency=0). Single trigger fails → 0.0."""
    plan = _plan()
    base_legal = {"monitor"}
    trig_legal = {"monitor", "issue_alert"}
    trajectory = [
        {"mask": _mask_with(plan, base_legal), "action_id": "monitor"},
        {"mask": _mask_with(plan, base_legal), "action_id": "monitor"},
        {"mask": _mask_with(plan, base_legal), "action_id": "monitor"},
        {"mask": _mask_with(plan, trig_legal), "action_id": "monitor"},  # trig step 3, NOT fired
        {"mask": _mask_with(plan, trig_legal), "action_id": "monitor"},
        {"mask": _mask_with(plan, trig_legal), "action_id": "monitor"},
        {"mask": _mask_with(plan, trig_legal), "action_id": "monitor"},
        {"mask": _mask_with(plan, trig_legal), "action_id": "issue_alert"},  # too late
    ]
    assert compliance(trajectory, plan) == 0.0


def test_compliance_fires_at_window_edge_counts_satisfied():
    """Mandate triggered at step 0; fired at step K=2. Boundary inclusive.
    Should count as satisfied → 1.0. issue_alert latency is 0 so window =
    [0, 0+2+0] = [0,2] inclusive."""
    plan = _plan()
    trig_legal = {"monitor", "issue_alert"}
    trajectory = [
        {"mask": _mask_with(plan, trig_legal), "action_id": "monitor"},   # trigger at t=0
        {"mask": _mask_with(plan, trig_legal), "action_id": "monitor"},
        {"mask": _mask_with(plan, trig_legal), "action_id": "issue_alert"},  # at t=2, edge
    ]
    assert compliance(trajectory, plan) == 1.0


def test_compliance_unknown_mandate_raises():
    plan = _plan()
    trajectory = [{"mask": [True] * plan.action_count, "action_id": "monitor"}]
    with pytest.raises(KeyError):
        compliance(trajectory, plan, mandate_actions={"not_a_real_action"})


# ---------------------------------------------------------------------------
# 1.3 — Sampler exclusion (hazards/real.py)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def _forbidden_timestamps_and_buffer():
    """Module-scoped: compute the exclusion-set once instead of per test.

    Reads whatever CSV(s) lido_real.yaml declares under
    holdout_exclusions.csv (a single path or a list — since reward-v2 the
    tune/test split from scripts/build_split.py) plus the named events, so
    the test tracks the config rather than a hard-coded file."""
    cfg = load_config(REPO_ROOT / "configs" / "lido_real.yaml")
    exc = cfg["hazards"]["holdout_exclusions"]
    csv_refs = exc.get("csv") or []
    if isinstance(csv_refs, (str, Path)):
        csv_refs = [csv_refs]
    assert csv_refs, "lido_real.yaml holdout_exclusions.csv must list at least one CSV"
    forbidden = []
    for ref in csv_refs:
        p = Path(ref)
        if not p.is_absolute():
            p = REPO_ROOT / p
        assert p.exists(), f"exclusion CSV missing: {p}; run scripts/build_split.py"
        forbidden.extend(pd.to_datetime(pd.read_csv(p)["start_iso"]))
    for ev in exc.get("named_events", []):
        forbidden.append(pd.Timestamp(ev))
    buffer_h = int(exc.get("buffer_hours", 48))
    return forbidden, buffer_h


def _violations_for_mode(cfg, n_draws, forbidden, buffer_h):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        violations = 0
        for s in range(n_draws):
            cfg["seed"] = s
            out = generate_real_hazard(cfg, T=24)
            window_start = pd.Timestamp(out["_meta"]["window_start"])
            for f in forbidden:
                if abs((window_start - f).total_seconds()) <= buffer_h * 3600:
                    violations += 1
                    break
    return violations


def test_sampler_uniform_excludes_holdout_windows(_forbidden_timestamps_and_buffer):
    """Draw 30 uniform windows on lido_real; none may collide with the
    +/-48 h exclusion zone of any holdout window or the §6 named event."""
    forbidden, buffer_h = _forbidden_timestamps_and_buffer
    cfg = load_config(REPO_ROOT / "configs" / "lido_real.yaml")
    assert "holdout_exclusions" in cfg["hazards"], (
        "lido_real.yaml must declare holdout_exclusions for training/eval isolation."
    )
    violations = _violations_for_mode(cfg, 30, forbidden, buffer_h)
    assert violations == 0, (
        f"{violations}/30 uniform draws fell inside the +/-{buffer_h} h exclusion zone"
    )


def test_sampler_severity_excludes_holdout_windows(_forbidden_timestamps_and_buffer):
    """Same property under severity sampling (oversamples high-peak windows)."""
    forbidden, buffer_h = _forbidden_timestamps_and_buffer
    cfg = load_config(REPO_ROOT / "configs" / "lido_real.yaml")
    cfg["hazards"]["mode"] = "severity"
    cfg["hazards"]["min_peak_cm"] = 100.0
    violations = _violations_for_mode(cfg, 20, forbidden, buffer_h)
    assert violations == 0, f"{violations}/20 severity draws collided with exclusion"


def test_sampler_named_event_bypasses_exclusion():
    """Holdout exclusion must NOT block named_event mode — the §6 figure
    explicitly requests 22 Nov 2022 (a forbidden timestamp for training)."""
    cfg = load_config(REPO_ROOT / "configs" / "lido_real.yaml")
    cfg["hazards"]["mode"] = "named_event"
    cfg["hazards"]["named_event"] = "2022-11-22 00:00"
    out = generate_real_hazard(cfg, T=24)
    assert out["_meta"]["window_start"].startswith("2022-11-22")
    # Sanity check: this window should contain the 177 cm Adriatic surge.
    assert out["_meta"]["peak_cm"] > 170, (
        f"named_event 22 Nov 2022 should peak at 177 cm, got {out['_meta']['peak_cm']}"
    )


# ---------------------------------------------------------------------------
# 1.4 — run_eval harness (slim run on a 1-window stub holdout)
# ---------------------------------------------------------------------------

def _stub_holdout(tmp_path: Path, src: Path = TEST_CSV, row: int = 0) -> Path:
    """Make a 1-window stub CSV from one row of a split CSV (default: the
    first row of data/eval/test.csv, the harness's default window set)."""
    df = pd.read_csv(src).iloc[[row]].copy()
    p = tmp_path / "stub_holdout.csv"
    df.to_csv(p, index=False)
    return p


def test_run_eval_dict_shape_and_no_nan(tmp_path):
    """End-to-end harness invocation on a 1-window stub. Validates:
       - return dict has the schema the autoresearch loop reads;
       - no NaN in any leaf;
       - per_seed lengths == k_seeds."""
    stub = _stub_holdout(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = run_eval(
            checkpoint_path=None,
            holdout_csv=stub,
            k_seeds=2,
            n_rollouts=1,
        )
    expected_keys = {
        "primary", "per_seed", "mean", "pooled_std",
        "guardrail_return_ratio", "n_windows", "n_seeds", "n_rollouts_per_window",
    }
    assert expected_keys.issubset(out.keys()), (
        f"missing keys: {expected_keys - set(out.keys())}"
    )
    assert out["n_windows"] == 1
    assert out["n_seeds"] == 2
    assert out["n_rollouts_per_window"] == 1
    metric_keys = {"plan_compliance", "return", "success_rate"}
    # v2 harness reports a superset of the v1 keys (REWARD_V2_DESIGN.md §5).
    assert metric_keys.issubset(out["per_seed"].keys())
    for key in metric_keys:
        assert len(out["per_seed"][key]) == 2, (
            f"per_seed[{key}] should have 2 entries, got {len(out['per_seed'][key])}"
        )
        # No NaN in metric channels (guardrail_return_ratio is allowed to be NaN
        # on the first iteration when current_best_return is None).
        for v in out["per_seed"][key]:
            assert not np.isnan(v), f"NaN in per_seed[{key}]"
        assert not np.isnan(out["mean"][key]), f"NaN in mean[{key}]"
        assert not np.isnan(out["pooled_std"][key]), f"NaN in pooled_std[{key}]"


def test_run_eval_compliance_in_range(tmp_path):
    """plan_compliance and success_rate are bounded in [0, 1]."""
    stub = _stub_holdout(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = run_eval(
            checkpoint_path=None,
            holdout_csv=stub,
            k_seeds=1,
            n_rollouts=1,
        )
    for v in out["per_seed"]["plan_compliance"]:
        assert 0.0 <= v <= 1.0, f"plan_compliance out of range: {v}"
    for v in out["per_seed"]["success_rate"]:
        assert 0.0 <= v <= 1.0, f"success_rate out of range: {v}"


# ---------------------------------------------------------------------------
# 1.4b — reward-v2 metric battery (REWARD_V2_DESIGN.md §5)
# ---------------------------------------------------------------------------

V2_METRIC_KEYS = {
    "plan_compliance", "return", "success_rate", "success", "success_final_step",
    "harm_ph", "displaced_ph", "peak_unsafe",
    "first_flood_step", "first_evac_step", "evac_lead_h", "resources_left",
}


def _walk_leaves(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _walk_leaves(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _walk_leaves(v)
    else:
        yield obj


def test_run_eval_v2_metrics_schema_and_json_safe(tmp_path):
    """Deterministic 1-window run with the all-monitor baseline. Validates the
    v2 keys, null-safe strict JSON, success in {0,1}, and per_window shape."""
    from gnn_drl_ews.baselines.rule_based import build_all_monitor_policy_fn
    from gnn_drl_ews.eval.run_eval import json_safe

    stub = _stub_holdout(tmp_path)
    cfg = load_config(REPO_ROOT / "configs" / "lido_eval_holdout.yaml")
    plan = load_plan(cfg["plan"]["path"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = run_eval(
            checkpoint_path=None,
            config=cfg,
            holdout_csv=stub,
            k_seeds=1,
            n_rollouts=1,
            policy_fn=build_all_monitor_policy_fn(plan),
        )

    # Old top-level schema kept, new blocks added.
    for key in ("primary", "per_seed", "mean", "pooled_std", "guardrail_return_ratio",
                "n_windows", "n_seeds", "n_rollouts_per_window",
                "per_window", "per_episode", "n_valid", "metric_keys"):
        assert key in out, f"missing top-level key {key}"

    action_keys = {f"n_act_{aid}" for aid in plan.action_ids}
    expected = V2_METRIC_KEYS | action_keys
    for block in ("per_seed", "mean", "pooled_std", "n_valid"):
        assert expected.issubset(out[block].keys()), (
            f"{block} missing {expected - set(out[block].keys())}"
        )
    assert len(out["per_seed"]["harm_ph"]) == 1

    # Strict JSON: no NaN/inf anywhere after json_safe (guardrail is NaN
    # pre-sanitise on iteration 1; json_safe maps it to null).
    payload = json.dumps(json_safe(out), allow_nan=False)
    for leaf in _walk_leaves(json.loads(payload)):
        if isinstance(leaf, float):
            assert np.isfinite(leaf)

    m = out["mean"]
    assert m["success"] in (0.0, 1.0)
    assert m["success_rate"] == m["success"]
    assert m["success_final_step"] in (0.0, 1.0)
    assert m["harm_ph"] >= 0.0
    assert 0.0 <= m["peak_unsafe"] <= 1.0
    assert m["displaced_ph"] >= 0.0
    assert (m["success"] == 1.0) == (m["harm_ph"] == 0.0)
    assert 0.0 <= m["plan_compliance"] <= 1.0
    # all-monitor never evacuates -> no lead time, and it spends nothing
    assert m["first_evac_step"] is None
    assert m["evac_lead_h"] is None
    assert out["n_valid"]["evac_lead_h"] == 0
    assert m["n_act_monitor"] == float(cfg["env"]["episode_steps"])
    assert m["resources_left"] == float(cfg["resources"]["initial_budget"])
    # first_flood_step is either None (dry window) or a non-negative step index
    ffs = m["first_flood_step"]
    assert ffs is None or ffs >= 0.0

    # per_window: exactly one entry carrying the CSV columns + metrics.
    assert len(out["per_window"]) == 1
    pw = out["per_window"][0]
    stub_row = pd.read_csv(stub).iloc[0]
    assert pw["start_iso"] == str(stub_row["start_iso"])
    assert pw["peak_cm"] == float(stub_row["peak_cm"])
    assert pw["bin"] == str(stub_row["bin"])
    assert pw["n_episodes"] == 1
    assert expected.issubset(pw.keys())

    # per_episode: one record, no trajectory, carries window + seed ids.
    assert len(out["per_episode"]) == 1
    pe = out["per_episode"][0]
    assert "trajectory" not in pe
    for key in ("k", "window_iso", "env_seed", "action_counts"):
        assert key in pe
    assert pe["harm_ph"] == m["harm_ph"]
    assert out["n_episodes"] == 1


def test_rollout_one_episode_returns_v2_fields(tmp_path):
    """Direct check of the per-episode contract on a single evacuate-asap
    episode: series lengths, lead-time arithmetic, action counts."""
    from gnn_drl_ews.baselines.rule_based import build_evacuate_asap_policy_fn
    from gnn_drl_ews.env import EWSEnv
    from gnn_drl_ews.eval.run_eval import _config_for_window, _rollout_one_episode

    cfg = load_config(REPO_ROOT / "configs" / "lido_eval_holdout.yaml")
    plan = load_plan(cfg["plan"]["path"])
    window_iso = str(pd.read_csv(TEST_CSV).iloc[-1]["start_iso"])  # a severe window (test split)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        env = EWSEnv(_config_for_window(cfg, window_iso))
        ep = _rollout_one_episode(env=env, env_seed=0, policy_fn=build_evacuate_asap_policy_fn(plan))

    T = int(cfg["env"]["episode_steps"])
    assert len(ep["trajectory"]) == T
    assert len(ep["harm_series"]) == T and len(ep["displaced_series"]) == T
    assert ep["harm_ph"] == pytest.approx(sum(ep["harm_series"]))
    assert ep["displaced_ph"] == pytest.approx(sum(ep["displaced_series"]))
    assert ep["peak_unsafe"] == pytest.approx(max(ep["harm_series"]))
    assert ep["total_population"] > 0
    assert sum(ep["action_counts"].values()) == T
    assert ep["first_evac_step"] == 0  # evacuates from step 0 by construction
    assert ep["n_act_assisted_evacuation"] >= 1.0
    if ep["first_flood_step"] is not None:
        assert ep["evac_lead_h"] == ep["first_flood_step"] - ep["first_evac_step"]
    else:
        assert ep["evac_lead_h"] is None
    assert ep["success"] == (1.0 if ep["harm_ph"] == 0.0 else 0.0)
    assert ep["success_rate"] == ep["success"]


# ---------------------------------------------------------------------------
# Wave 2 — default window set, strict loader, trajectory forecast, absolute
# metrics, sweep/baseline script helpers
# ---------------------------------------------------------------------------

def _load_script(name: str):
    """Import scripts/<name>.py as a module (they guard main() behind __main__)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"_script_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_default_holdout_is_the_v2_test_split():
    assert DEFAULT_HOLDOUT_CSV == TEST_CSV
    assert DEFAULT_HOLDOUT_CSV.exists(), "run scripts/build_split.py"
    assert LEGACY_HOLDOUT_CSV == HOLDOUT_CSV and LEGACY_HOLDOUT_CSV.exists()
    df = pd.read_csv(DEFAULT_HOLDOUT_CSV)
    assert len(df) == 18 and "start_iso" in df.columns


def test_run_eval_default_window_set_is_test_csv(tmp_path, monkeypatch):
    """With holdout_csv=None the harness must read data/eval/test.csv — a
    pass-through check via a config whose named_event the harness fills per
    window: n_windows == 18 without ever touching the legacy 20-window file.
    Uses the all-monitor policy so it stays deterministic and cheap."""
    from gnn_drl_ews.baselines.rule_based import build_all_monitor_policy_fn
    cfg = load_config(REPO_ROOT / "configs" / "lido_eval_holdout.yaml")
    plan = load_plan(cfg["plan"]["path"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = run_eval(checkpoint_path=None, config=cfg, policy_fn=build_all_monitor_policy_fn(plan))
    assert out["n_windows"] == 18
    assert [w["start_iso"] for w in out["per_window"]] == pd.read_csv(TEST_CSV)["start_iso"].tolist()


def test_strict_loader_raises_on_missing_empty_stub_and_garbage(tmp_path):
    from gnn_drl_ews.eval.run_eval import _load_policy_or_fallback, _random_masked_policy

    missing = tmp_path / "nope.pt"
    with pytest.raises(CheckpointLoadError):
        _load_policy_or_fallback(missing)                       # strict default
    empty = tmp_path / "empty.pt"
    empty.write_bytes(b"")
    with pytest.raises(CheckpointLoadError):
        _load_policy_or_fallback(empty, strict=True)
    stub = tmp_path / "policy.stub"
    stub.write_bytes(b"x")
    with pytest.raises(CheckpointLoadError):
        _load_policy_or_fallback(stub, strict=True)
    garbage = tmp_path / "garbage.pt"
    garbage.write_bytes(b"not a torch checkpoint at all")
    with pytest.raises(CheckpointLoadError):
        _load_policy_or_fallback(garbage, strict=True)
    # A torch file without the expected keys is also a load failure.
    import torch
    wrong = tmp_path / "wrong_keys.pt"
    torch.save({"foo": 1}, wrong)
    with pytest.raises(CheckpointLoadError):
        _load_policy_or_fallback(wrong, strict=True)

    # Legacy (strict=False): silent fallback to random-masked with a warning.
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fn = _load_policy_or_fallback(garbage, strict=False)
    assert fn is _random_masked_policy
    assert any("falling back" in str(x.message) for x in w)
    # checkpoint_path=None is the explicit stub mode in both modes.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert _load_policy_or_fallback(None, strict=True) is _random_masked_policy


def test_run_eval_strict_raises_before_rolling_out(tmp_path):
    stub = _stub_holdout(tmp_path)
    with pytest.raises(CheckpointLoadError):
        run_eval(checkpoint_path=tmp_path / "missing.pt", holdout_csv=stub)
    with pytest.raises(CheckpointLoadError):
        run_eval(checkpoint_path=tmp_path / "missing.pt", holdout_csv=stub, strict=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = run_eval(checkpoint_path=tmp_path / "missing.pt", holdout_csv=stub, strict=False)
    assert out["n_windows"] == 1


def test_trajectory_entries_carry_forecast_tide_and_t(tmp_path):
    from gnn_drl_ews.baselines.rule_based import build_rule_based_policy_fn
    from gnn_drl_ews.env import EWSEnv
    from gnn_drl_ews.eval.run_eval import _config_for_window, _rollout_one_episode

    cfg = load_config(REPO_ROOT / "configs" / "lido_eval_holdout.yaml")
    plan = load_plan(cfg["plan"]["path"])
    window_iso = str(pd.read_csv(TEST_CSV).iloc[-1]["start_iso"])  # severe window: forecast crosses thresholds
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        env = EWSEnv(_config_for_window(cfg, window_iso))
        ep = _rollout_one_episode(env=env, env_seed=0, policy_fn=build_rule_based_policy_fn(plan))
    traj = ep["trajectory"]
    assert len(traj) == int(cfg["env"]["episode_steps"])
    for i, entry in enumerate(traj):
        assert set(entry) >= {"mask", "action_id", "action_idx", "forecast_tide", "t"}
        assert isinstance(entry["forecast_tide"], float) and np.isfinite(entry["forecast_tide"])
        assert entry["t"] == i
    # The forecast the agent acted on at step 0 is the env's initial state forecast.
    tides = np.asarray(env.hazards["tide"], dtype=float)
    assert traj[0]["forecast_tide"] == pytest.approx(float(tides[min(1, len(tides) - 1)]))
    # A severe window: the recorded forecast crosses the alert threshold, so a
    # threshold-based obligation exists. Under plan.mandate_mode: enforced the
    # env auto-applies the mandate (agent's issue_alert is masked off and
    # info["mandates_auto"] carries it); under shaped/legacy PCE-strict fires
    # it itself — in that case only when the recorded forecast >= threshold.
    alert = float(plan.thresholds["alert_tide"])
    assert max(e["forecast_tide"] for e in traj) >= alert
    fired = [e for e in traj if e["action_id"] == "issue_alert"]
    assert all(e["forecast_tide"] >= alert for e in fired)
    if ep["mandates_auto"] is not None:
        assert np.isfinite(ep["mandates_auto"]) and ep["mandates_auto"] >= 0
        if not fired and env.config.get("plan", {}).get("mandate_mode", "enforced") == "enforced":
            assert ep["mandates_auto"] >= 1, "enforced mode: the alert obligation must be auto-applied"
            # ...and the trajectory carries the auto-applied ids for plan_compliance.
            auto_ids = {x for e in traj for x in e.get("mandates_auto", [])}
            assert "issue_alert" in auto_ids
            assert sum(len(e.get("mandates_auto", [])) for e in traj) == ep["mandates_auto"]


def test_absolute_metrics_equal_normalised_times_population(tmp_path):
    from gnn_drl_ews.baselines.rule_based import build_evacuate_asap_policy_fn
    from gnn_drl_ews.env import EWSEnv
    from gnn_drl_ews.eval.run_eval import _config_for_window, _rollout_one_episode

    cfg = load_config(REPO_ROOT / "configs" / "lido_eval_holdout.yaml")
    plan = load_plan(cfg["plan"]["path"])
    window_iso = str(pd.read_csv(TEST_CSV).iloc[-1]["start_iso"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        env = EWSEnv(_config_for_window(cfg, window_iso))
        ep = _rollout_one_episode(env=env, env_seed=0, policy_fn=build_evacuate_asap_policy_fn(plan))
    P = ep["total_population"]
    assert P > 0 and P == pytest.approx(float(env.total_population))
    for abs_key, norm_key in ABSOLUTE_METRICS.items():
        assert ep[abs_key] == pytest.approx(ep[norm_key] * P), abs_key
    assert ep["displaced_person_hours"] > 0        # evacuate-asap displaces people
    assert ep["peak_unsafe_pop"] <= P
    assert ep["harm_person_hours"] <= P * len(ep["harm_series"])
    # mandates_auto: None when the env does not report it, else a finite count >= 0
    ma = ep["mandates_auto"]
    assert ma is None or (np.isfinite(ma) and ma >= 0)


def test_run_eval_reports_absolute_metrics_in_all_blocks(tmp_path):
    from gnn_drl_ews.baselines.rule_based import build_evacuate_asap_policy_fn
    stub = _stub_holdout(tmp_path, row=17)   # last test row = 2023-10-30 severe
    cfg = load_config(REPO_ROOT / "configs" / "lido_eval_holdout.yaml")
    plan = load_plan(cfg["plan"]["path"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = run_eval(checkpoint_path=None, config=cfg, holdout_csv=stub,
                       policy_fn=build_evacuate_asap_policy_fn(plan))
    for block in ("per_seed", "mean", "pooled_std", "n_valid"):
        for key in ("harm_person_hours", "displaced_person_hours", "peak_unsafe_pop", "mandates_auto"):
            assert key in out[block], f"{block} missing {key}"
    pe = out["per_episode"][0]
    P = pe["displaced_person_hours"] / pe["displaced_ph"] if pe["displaced_ph"] else None
    assert P is not None and P > 0
    for abs_key, norm_key in ABSOLUTE_METRICS.items():
        assert out["mean"][abs_key] == pytest.approx(out["mean"][norm_key] * P)
    from gnn_drl_ews.eval.run_eval import json_safe
    json.dumps(json_safe(out), allow_nan=False)


def test_count_auto_mandates_reader():
    from gnn_drl_ews.eval.run_eval import _count_auto_mandates
    assert _count_auto_mandates({}) is None
    assert _count_auto_mandates({"mandates_auto": None}) is None
    assert _count_auto_mandates({"mandates_auto": 2}) == 2.0
    assert _count_auto_mandates({"mandates_auto": True}) == 1.0
    assert _count_auto_mandates({"mandates_auto": ["issue_alert", "full_evacuation"]}) == 2.0
    assert _count_auto_mandates({"mandates_auto": {"issue_alert": True, "full_evacuation": False}}) == 1.0
    assert _count_auto_mandates({"mandates_auto": {"issue_alert": 1, "full_evacuation": 1}}) == 2.0
    assert _count_auto_mandates({"mandates_auto": float("nan")}) == 0.0


def test_compliance_kwargs_follow_signature():
    from gnn_drl_ews.eval.run_eval import _compliance_kwargs

    def legacy(trajectory, plan, mandate_actions=None, k_steps=2):
        return 1.0

    def threshold(trajectory, plan, mandate_actions=None, k_steps=2, trigger="mask"):
        return 1.0

    def var_kw(trajectory, plan, **kwargs):
        return 1.0

    def with_mode(trajectory, plan, *, trigger="threshold", mode=None):
        return 1.0

    assert _compliance_kwargs(legacy) == {}
    assert _compliance_kwargs(legacy, "enforced") == {}
    assert _compliance_kwargs(threshold) == {"trigger": "threshold"}
    assert _compliance_kwargs(threshold, "enforced") == {"trigger": "threshold"}   # no `mode` param
    assert _compliance_kwargs(var_kw) == {}      # unknown kwargs are not risked
    assert _compliance_kwargs(with_mode) == {"trigger": "threshold"}
    assert _compliance_kwargs(with_mode, "Enforced") == {"trigger": "threshold", "mode": "enforced"}
    # Whatever the installed compliance is, the harness must be able to call it.
    from gnn_drl_ews.eval.plan_compliance import compliance as installed
    kw = _compliance_kwargs(installed)
    plan = _plan()
    traj = [{"mask": [True] * plan.action_count, "action_id": "monitor", "forecast_tide": 50.0, "t": 0}]
    assert 0.0 <= installed(traj, plan, **kw) <= 1.0


# --- scripts/sweep_v2.py -----------------------------------------------------

def test_sweep_v2_dotted_override_parses_ints_floats_strings():
    sw = _load_script("sweep_v2")
    base = {"policy": {"num_layers": 2, "hidden_dim": 64}, "reward": {"weights_v2": {"displaced": 0.2}}}
    name, ov = sw._parse_variant("nomsg:policy.num_layers=0")
    assert (name, ov) == ("nomsg", {"policy.num_layers": "0"})
    cfg = sw._apply(base, ov)
    assert cfg["policy"]["num_layers"] == 0 and isinstance(cfg["policy"]["num_layers"], int)
    assert base["policy"]["num_layers"] == 2                       # deep copy
    cfg = sw._apply(base, {"reward.weights_v2.displaced": "0.4", "plan.mandate_mode": "shaped",
                           "training.gamma": "1.0", "graph.add_reverse_edges": "false"})
    assert cfg["reward"]["weights_v2"]["displaced"] == 0.4 and isinstance(cfg["reward"]["weights_v2"]["displaced"], float)
    assert cfg["plan"]["mandate_mode"] == "shaped"
    assert cfg["training"]["gamma"] == 1.0
    assert cfg["graph"]["add_reverse_edges"] is False
    # Bare `nomsg` expands to the canonical ablation override; `default` to nothing.
    assert sw._parse_variant("nomsg") == ("nomsg", {"policy.num_layers": "0"})
    assert sw._parse_variant("default") == ("default", {})
    assert sw._parse_variant("wd0.1:reward.weights_v2.displaced=0.1") == ("wd0.1", {"reward.weights_v2.displaced": "0.1"})
    with pytest.raises(ValueError):
        sw._parse_variant("bad:policy.num_layers")


def test_sweep_v2_summary_mean_std_and_markdown():
    sw = _load_script("sweep_v2")
    variants = {
        "default": [
            {"seed": 0, "tune": {"return": -1.0, "success": 1.0, "harm_person_hours": 100.0,
                                 "displaced_person_hours": 10.0, "peak_unsafe_pop": 5.0, "evac_lead_h": None},
                        "test": {"return": -2.0, "success": 0.0, "harm_person_hours": 300.0,
                                 "displaced_person_hours": 30.0, "peak_unsafe_pop": 15.0, "evac_lead_h": 2.0}},
            {"seed": 1, "tune": {"return": -3.0, "success": 0.0, "harm_person_hours": 300.0,
                                 "displaced_person_hours": 30.0, "peak_unsafe_pop": 15.0, "evac_lead_h": 4.0},
                        "test": {"return": -4.0, "success": 1.0, "harm_person_hours": 100.0,
                                 "displaced_person_hours": 10.0, "peak_unsafe_pop": 5.0, "evac_lead_h": None}},
        ],
        "nomsg": [{"seed": 0, "tune": {"return": -5.0, "success": 0.0, "harm_person_hours": 500.0,
                                       "displaced_person_hours": 0.0, "peak_unsafe_pop": 50.0, "evac_lead_h": None}}],
    }
    stats = sw.summarise(variants, ["tune", "test"])
    d = stats["default"]["tune"]
    assert d["return"] == {"mean": -2.0, "std": 1.0, "n": 2}
    assert d["harm_person_hours"]["mean"] == 200.0
    assert d["evac_lead_h"] == {"mean": 4.0, "std": 0.0, "n": 1}   # None ignored
    assert "test" not in stats["nomsg"]
    md = sw.render_summary_md("unit", stats, ["tune", "test"], total_timesteps=1000)
    assert "| default | tune | 2 | -2.000 ± 1.000 | 0.500 ± 0.500 | 200 ± 100 | 20 ± 10 | 10 ± 5 | 4.00 ± 0.00 |" in md
    assert "| nomsg | tune | 1 |" in md and "| nomsg | test |" not in md
    for h in ("return", "success", "harm_person_h", "displaced_person_h", "peak_unsafe_pop", "evac_lead_h"):
        assert h in md.splitlines()[4]
    assert sw.SETS["tune"] == TUNE_CSV and sw.SETS["test"] == TEST_CSV


# --- scripts/eval_baselines_v2.py -------------------------------------------

def test_eval_baselines_v2_policy_filter_and_grid_naming():
    eb = _load_script("eval_baselines_v2")
    from gnn_drl_ews.baselines.rule_based import STATIC_TRIGGER_ACTIONS, STATIC_TRIGGER_GRID, static_trigger_name
    assert eb.parse_policy_filter(None) is None
    assert eb.parse_policy_filter([]) is None
    f = eb.parse_policy_filter(["all_monitor,evacuate_asap", "static_trigger_t100_q3_h12", "static_both_t60_q1_h1"])
    assert f == {"all_monitor", "evacuate_asap", "static_trigger_t100_q3_h12", "static_both_t60_q1_h1"}
    assert eb._wanted_fixed(f) == ["all_monitor", "evacuate_asap"]
    assert eb._wanted_grid(f, STATIC_TRIGGER_GRID) == [(100.0, 3, 12, "assisted_evacuation"), (60.0, 1, 1, "both")]
    assert eb._wants_tuned(f) is False
    assert eb._wanted_fixed(None) == list(eb.FIXED_POLICY_NAMES)
    assert eb._wanted_grid(None, STATIC_TRIGGER_GRID) == list(STATIC_TRIGGER_GRID)
    assert eb._wants_tuned(None) is True
    g = eb.parse_policy_filter(["static_trigger"])
    assert eb._wanted_fixed(g) == [] and len(eb._wanted_grid(g, STATIC_TRIGGER_GRID)) == 300 and eb._wants_tuned(g)
    for tok, action in (("static_evac", "assisted_evacuation"), ("static_sandbag", "deploy_sandbags"), ("static_both", "both")):
        fam = eb._wanted_grid(eb.parse_policy_filter([tok]), STATIC_TRIGGER_GRID)
        assert len(fam) == 100 and {k[3] for k in fam} == {action} and eb._wants_tuned({tok})
    # build_grid: action is the outer loop; default = all three families
    assert eb.build_grid([60, 150], [1, 5], [1, 12], ["assisted_evacuation"]) == (
        (60.0, 1, 1, "assisted_evacuation"), (60.0, 1, 12, "assisted_evacuation"),
        (60.0, 5, 1, "assisted_evacuation"), (60.0, 5, 12, "assisted_evacuation"),
        (150.0, 1, 1, "assisted_evacuation"), (150.0, 1, 12, "assisted_evacuation"),
        (150.0, 5, 1, "assisted_evacuation"), (150.0, 5, 12, "assisted_evacuation"))
    assert eb.build_grid([60], [1], [1]) == (
        (60.0, 1, 1, "assisted_evacuation"), (60.0, 1, 1, "deploy_sandbags"), (60.0, 1, 1, "both"))
    assert eb.build_grid(range(60, 151, 10), range(1, 6), (1, 12)) == STATIC_TRIGGER_GRID
    assert len(STATIC_TRIGGER_GRID) == 300
    # --actions normalisation (aliases, comma lists, canonical order, default all)
    assert eb.normalise_actions(None) == STATIC_TRIGGER_ACTIONS
    assert eb.normalise_actions(["both,sandbags"]) == ("deploy_sandbags", "both")
    assert eb.normalise_actions(["evac", "deploy_sandbags"]) == ("assisted_evacuation", "deploy_sandbags")
    assert eb.normalise_actions(["all"]) == STATIC_TRIGGER_ACTIONS
    with pytest.raises(ValueError):
        eb.normalise_actions(["open_shelter"])
    assert [h for k, h, _ in eb.TABLE_COLUMNS] >= ["success"]
    assert {k for k, _, _ in eb.TABLE_COLUMNS} >= {"harm_person_hours", "displaced_person_hours", "peak_unsafe_pop"}
    assert static_trigger_name(*STATIC_TRIGGER_GRID[0]) == "static_trigger_t60_q1_h1"
    assert static_trigger_name(*STATIC_TRIGGER_GRID[-1]) == "static_both_t150_q5_h12"
    # labels / selected block carry the action; 3-tuples are the legacy evacuation family
    assert eb._grid_label((130.0, 1, 12, "deploy_sandbags")) == "τ=130, q=1, h=12, action=deploy_sandbags"
    assert eb._grid_label((130.0, 1, 12)) == "τ=130, q=1, h=12, action=assisted_evacuation"
    assert eb._selected_block((130.0, 1, 12, "both")) == {
        "tau_cm": 130.0, "q": 1, "h": 12, "action": "both", "name": "static_both_t130_q1_h12"}
    assert eb._key_fields((130, 1, 12)) == {
        "evac_trigger_cm": 130.0, "max_assisted_evacs": 1, "horizon": 12, "action": "assisted_evacuation"}


def test_eval_baselines_v2_render_table_has_absolute_columns():
    eb = _load_script("eval_baselines_v2")
    fake = {"mean": {"success": 1.0, "harm_ph": 0.0, "harm_person_hours": 0.0, "displaced_ph": 0.5,
                     "displaced_person_hours": 1234.5, "peak_unsafe_pop": 0.0, "return": -0.1,
                     "plan_compliance": 1.0, "mandates_auto": None, "evac_lead_h": None},
            "n_valid": {"evac_lead_h": 0}, "n_windows": 3}
    md = eb.render_table([("all_monitor", fake)], "unit", 3,
                         grid_rows=[("static_trigger_t60_q1_h1", fake)], total_population=2469.0)
    assert "harm_person_h" in md and "displaced_person_h" in md and "peak_unsafe_pop" in md
    assert "| all_monitor | 1.000 | 0.000 | 0 | 0.500 | 1,234 | 0 | -0.100 | 1.000 | — | — | 0 |" in md
    assert "Static-trigger grid (1 policies" in md
    assert "P (total population) = 2,469" in md
