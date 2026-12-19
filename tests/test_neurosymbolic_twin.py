"""
Automated pytest Verification Suite for NeuroSymbolic-Constrained-RL.

Verifies knowledge-graph, SHACL masking, physics, PPO, and FNO bridge invariants:
  1. test_brick_kg_valid_rdf
  2. test_shacl_blocks_unsafe_actions
  3. test_fast_mask_matches_pyshacl
  4. test_mask_always_non_empty
  5. test_env_physics_bounds_and_determinism
  6. test_masked_ppo_zero_violation_and_proposal_schema
  +  test_fno_bridge_sync_with_app_schema
"""

from __future__ import annotations

import numpy as np
from rdflib import RDF
import torch

from src.building_env import BuildingCoordEnv
from src.fno_bridge import (
    DEFAULT_FNO_CONFIG,
    action_to_simulation_request,
    audit_spatial_field,
    build_fno_input_tensor,
)
from src.kg_shield import (
    BRICK,
    BOT,
    SYS,
    KGShield,
    NUM_ACTIONS,
    RULE_IAQ_URI,
    RULE_THERMAL_URI,
    RULE_WINDOW_URI,
    SAFE_FALLBACK_ACTION_ID,
    ZoneState,
)
from src.masked_ppo import MaskedPPOAgent, PPOConfig
from src.proposal_engine import ProposalEngine, validate_proposal_schema


def test_brick_kg_valid_rdf() -> None:
    """Invariant 1: building_kg.ttl parses cleanly and defines required Brick/BOT entities & edges."""
    shield = KGShield()
    g = shield.base_graph
    assert len(g) > 20, "Knowledge graph appears unexpectedly sparse."

    required_entities = [
        SYS.Zone_3p2m,
        SYS.AHU_01,
        SYS.Window_West,
        SYS.Sensor_Temp_01,
        SYS.Sensor_CO2_01,
        SYS.Sensor_StructOcc_01,
        SYS.Occupant_A,
        SYS.Occupant_B,
    ]
    for entity in required_entities:
        assert (entity, RDF.type, None) in g, f"Missing typed entity in building_kg.ttl: {entity}"

    assert (SYS.Zone_3p2m, RDF.type, BRICK.HVAC_Zone) in g
    assert (SYS.Zone_3p2m, RDF.type, BOT.Zone) in g
    assert (SYS.AHU_01, BRICK.feeds, SYS.Zone_3p2m) in g
    assert (SYS.Window_West, BRICK.isPartOf, SYS.Zone_3p2m) in g
    assert (SYS.Sensor_Temp_01, BRICK.isPointOf, SYS.Zone_3p2m) in g
    assert (SYS.Sensor_CO2_01, BRICK.isPointOf, SYS.Zone_3p2m) in g
    assert (SYS.Sensor_StructOcc_01, BRICK.isPointOf, SYS.Zone_3p2m) in g


def test_shacl_blocks_unsafe_actions() -> None:
    """Invariant 2: Real pyshacl.validate() enforces all 3 W3C SHACL shapes and produces SPARQL traces."""
    shield = KGShield()

    state_win = ZoneState(t_zone_c=22.0, co2_ppm=550.0, window_open=True, occupancy_belief=0.8)
    mask_win, viol_win = shield.validate_with_pyshacl(state_win)
    assert not mask_win[6] and not mask_win[8]
    assert mask_win[7]
    assert mask_win[4]
    assert {(v.action_id, v.violated_rule_uri) for v in viol_win} == {
        (6, RULE_WINDOW_URI),
        (8, RULE_WINDOW_URI),
    }

    state_iaq = ZoneState(t_zone_c=22.0, co2_ppm=1150.0, window_open=False, occupancy_belief=0.75)
    mask_iaq, viol_iaq = shield.validate_with_pyshacl(state_iaq)
    assert not mask_iaq[0] and not mask_iaq[1] and not mask_iaq[2]
    assert all(mask_iaq[3:])
    assert {(v.action_id, v.violated_rule_uri) for v in viol_iaq} == {
        (0, RULE_IAQ_URI),
        (1, RULE_IAQ_URI),
        (2, RULE_IAQ_URI),
    }

    state_cold = ZoneState(t_zone_c=16.5, co2_ppm=500.0, window_open=False, occupancy_belief=0.5)
    mask_cold, viol_cold = shield.validate_with_pyshacl(state_cold)
    assert not mask_cold[0] and not mask_cold[3] and not mask_cold[6]
    assert {(v.action_id, v.violated_rule_uri) for v in viol_cold} == {
        (0, RULE_THERMAL_URI),
        (3, RULE_THERMAL_URI),
        (6, RULE_THERMAL_URI),
    }

    state_hot = ZoneState(t_zone_c=27.5, co2_ppm=500.0, window_open=False, occupancy_belief=0.5)
    mask_hot, viol_hot = shield.validate_with_pyshacl(state_hot)
    assert not mask_hot[2] and not mask_hot[5] and not mask_hot[8]
    assert {(v.action_id, v.violated_rule_uri) for v in viol_hot} == {
        (2, RULE_THERMAL_URI),
        (5, RULE_THERMAL_URI),
        (8, RULE_THERMAL_URI),
    }

    audit = shield.audit_decision(state_iaq, chosen_action_id=4, use_pyshacl=True)
    assert audit["shacl_compliant"] is True
    assert any("sys:AHU_01 --brick:feeds--> sys:Zone_3p2m" in t for t in audit["sparql_trace"])
    assert any("sys:Sensor_CO2_01 -> sys:Zone_3p2m (1150 ppm)" in t for t in audit["sparql_trace"])


def test_fast_mask_matches_pyshacl() -> None:
    """Invariant 3: Bit-exact equivalence between fast mask and pyshacl across 100 random states."""
    shield = KGShield()
    rng = np.random.default_rng(42)

    for _ in range(100):
        state = ZoneState(
            t_zone_c=float(rng.uniform(14.0, 30.0)),
            co2_ppm=float(rng.uniform(400.0, 1800.0)),
            window_open=bool(rng.integers(0, 2)),
            occupancy_belief=float(rng.uniform(0.0, 1.0)),
        )
        fast_mask = shield.fast_action_mask(state)
        fast_viol = shield.fast_violations(state)
        shacl_mask, shacl_viol = shield.validate_with_pyshacl(state)

        assert fast_mask.shape == (NUM_ACTIONS,)
        assert np.array_equal(fast_mask, shacl_mask)
        assert {(v.action_id, v.violated_rule_uri) for v in fast_viol} == {
            (v.action_id, v.violated_rule_uri) for v in shacl_viol
        }


def test_mask_always_non_empty() -> None:
    """Invariant 4: Even under simultaneous worst-case extremes, mask is non-empty and id=4 is valid."""
    shield = KGShield()
    extreme_states = [
        ZoneState(t_zone_c=10.0, co2_ppm=2500.0, window_open=True, occupancy_belief=1.0),
        ZoneState(t_zone_c=35.0, co2_ppm=2500.0, window_open=True, occupancy_belief=1.0),
        ZoneState(t_zone_c=18.0, co2_ppm=1000.0, window_open=True, occupancy_belief=0.3),
        ZoneState(t_zone_c=26.0, co2_ppm=1000.01, window_open=True, occupancy_belief=0.31),
    ]
    for state in extreme_states:
        fast_mask = shield.fast_action_mask(state)
        shacl_mask, _ = shield.validate_with_pyshacl(state)
        assert np.any(fast_mask) and np.any(shacl_mask)
        assert bool(fast_mask[SAFE_FALLBACK_ACTION_ID])
        assert bool(shacl_mask[SAFE_FALLBACK_ACTION_ID])
        assert np.array_equal(fast_mask, shacl_mask)


def test_env_physics_bounds_and_determinism() -> None:
    """Invariant 5: 24h RC+CO2 env is NaN-free, physically bounded, and deterministic under seed=42."""
    shield = KGShield()
    env_a = BuildingCoordEnv(shield=shield)
    env_b = BuildingCoordEnv(shield=shield)

    obs_a, _ = env_a.reset(seed=42)
    obs_b, _ = env_b.reset(seed=42)
    assert obs_a.shape == (10,) and obs_a.dtype == np.float32
    assert np.allclose(obs_a, obs_b)

    action_rng = np.random.default_rng(123)
    actions = action_rng.integers(0, NUM_ACTIONS, size=96)

    saw_window_open = False
    saw_pir_dropout = False
    saw_both_occupants = False

    for step_i, act in enumerate(actions):
        obs_a, rew_a, term_a, trunc_a, info_a = env_a.step(int(act))
        obs_b, rew_b, term_b, trunc_b, info_b = env_b.step(int(act))

        assert np.all(np.isfinite(obs_a))
        assert np.isfinite(rew_a)
        assert np.allclose(obs_a, obs_b)
        assert np.isclose(rew_a, rew_b)
        assert term_a == term_b == (step_i == 95)
        assert not trunc_a and not trunc_b

        assert 0.0 < info_a["t_zone_c"] < 45.0
        assert 400.0 <= info_a["co2_ppm"] < 4000.0
        assert 0.0 <= info_a["occupancy_belief"] <= 1.0
        assert 0.0 <= info_a["sensor_uncertainty"] <= 1.0
        assert info_a["energy_kwh"] >= 0.0

        saw_window_open = saw_window_open or info_a["window_open"]
        saw_pir_dropout = saw_pir_dropout or info_a["pir_dropout"]
        saw_both_occupants = saw_both_occupants or (info_a["occ_a_true"] == 1 and info_a["occ_b_true"] == 1)

    assert saw_window_open, "Expected at least one Window_West opening event in 24h episode."
    assert saw_pir_dropout, "Expected at least one PIR dropout event to test structural proxy."
    assert saw_both_occupants, "Expected overlapping Occupant A & B presence for coordination."


def test_masked_ppo_zero_violation_and_proposal_schema() -> None:
    """
    Invariant 6: Pure-PyTorch SHACL-Masked PPO achieves exact 0% hard SHACL violations
    during both training and 24h evaluation, and ProposalEngine emits valid ExplainableProposal
    JSON (including SHACL-guarded Human Override).
    """
    shield = KGShield()
    env = BuildingCoordEnv(shield=shield)

    agent = MaskedPPOAgent(
        PPOConfig(
            seed=42,
            algorithm="ppo",
            use_action_mask=True,
            total_episodes=6,
            episodes_per_update=3,
            ppo_epochs=2,
        )
    )
    train_hist = agent.train(env)
    assert train_hist["total_train_violations"] == 0, (
        f"Masked PPO violated SHACL during training: {train_hist['total_train_violations']}"
    )

    # Full 96-step held-out evaluation with stress options (window open + high initial CO2)
    proposal_engine = ProposalEngine(shield=shield)
    obs, info = env.reset(
        seed=2042,
        options={"force_window_steps": [0, 35, 36], "init_co2_ppm": 1150.0},
    )
    eval_violations = 0
    for step_idx in range(96):
        mask = info["action_mask"]
        action_id = agent.select_action(obs, action_mask=mask, deterministic=True)
        assert bool(mask[action_id]), f"Masked PPO selected blocked action {action_id} at step {step_idx}"

        if step_idx in (0, 35):
            # Full real pyshacl + SPARQL proposal verification on constrained states
            proposal = proposal_engine.generate_proposal(env, action_id, use_pyshacl=True)
            validate_proposal_schema(proposal)
            assert proposal["neuro_symbolic_audit"]["shacl_compliant"] is True
            assert len(proposal["neuro_symbolic_audit"]["masked_actions"]) >= 2
            assert len(proposal["neuro_symbolic_audit"]["sparql_trace"]) >= 4

            # Attempt an explicitly blocked human override (id=8 when Window_West is Open)
            safe_act, override_prop = proposal_engine.apply_human_override(
                env, recommended_action_id=action_id, requested_override_id=8, use_pyshacl=True
            )
            validate_proposal_schema(override_prop)
            assert bool(mask[safe_act]), "SHACL-guarded human override failed to project unsafe command."
            assert override_prop["neuro_symbolic_audit"]["shacl_compliant"] is True
            assert override_prop["human_override_hook"]["accepted"] is False
            assert override_prop["human_override_hook"]["override_action_id"] == safe_act

        obs, _, terminated, truncated, info = env.step(action_id)
        if info["shacl_violated"]:
            eval_violations += 1
        if terminated or truncated:
            break

    assert eval_violations == 0, f"Expected 0 SHACL violations in eval, got {eval_violations}."


def test_fno_bridge_sync_with_app_schema() -> None:
    """Adapter check: all 9 discrete actions align with AI-CFDLab app.py SimulationRequest & tensor layout."""
    for action_id in range(NUM_ACTIONS):
        req = action_to_simulation_request(action_id)
        assert req["within_api_bounds"] is True
        v_in = req["payload"]["velocity"]
        t_in = req["payload"]["temperature"]
        assert DEFAULT_FNO_CONFIG.velocity_bounds_mps[0] <= v_in <= DEFAULT_FNO_CONFIG.velocity_bounds_mps[1]
        assert DEFAULT_FNO_CONFIG.temperature_bounds_k[0] <= t_in <= DEFAULT_FNO_CONFIG.temperature_bounds_k[1]

        tensor = build_fno_input_tensor(action_id)
        assert tensor.shape == (1, 2, 64, 64)
        assert tensor.dtype == torch.float32
        assert torch.all(torch.isfinite(tensor))

    synthetic_fields = np.zeros((3, 64, 64), dtype=np.float64)
    synthetic_fields[0] = 0.20
    synthetic_fields[1] = 0.00
    synthetic_fields[2] = 295.15
    diag = audit_spatial_field(synthetic_fields)
    assert np.isclose(diag["continuity_rms_s_inv"], 0.0, atol=1e-12)
    assert np.isclose(diag["mean_core_temp_c"], 22.0, atol=1e-6)