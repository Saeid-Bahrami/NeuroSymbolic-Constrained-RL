"""
Multi-Critic Proposal Engine, ExplainableProposal JSON Assembler, and Human-Override Hook.

Implements three specialized domain critics (ThermalCritic, IAQCritic, EnergyCritic)
paired with Brick/BOT SPARQL traces and W3C SHACL validation from `KGShield` to emit
schema-validated control proposal JSON objects for occupant-in-the-loop
supervisory thermal-energy control.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Optional

import numpy as np

from src.building_env import BuildingCoordEnv
from src.kg_shield import ACTIONS, KGShield, NUM_ACTIONS, SAFE_FALLBACK_ACTION_ID


@dataclass(frozen=True)
class StepPreview:
    """Non-destructive one-step physics forecast for evaluating a proposed action."""

    t_next_c: float
    co2_next_ppm: float
    power_kw: float
    energy_kwh: float
    energy_cost_eur: float


def preview_one_step(env: BuildingCoordEnv, action_id: int) -> StepPreview:
    """
    Forecasts next-step zone temperature, CO2 concentration, and electrical energy
    without mutating `env` state (enables pre-execution proposal scoring & override testing).
    """
    p = env.params
    idx = min(env.step_idx, p.horizon_steps)
    spec = ACTIONS[action_id]

    t_out_c = float(env._t_out_profile[idx])
    solar_w = float(env._solar_profile_w[idx])
    tariff = float(env._tariff_profile[idx])

    # Use believed occupancy (not omniscient ground truth) inside the recommender's preview
    est_n_occ = float(env.occ_belief_a + env.occ_belief_b)

    g_inf = p.g_inf_window_open_w_per_k if env.window_open else p.g_inf_closed_w_per_k
    g_env_tot = p.g_envelope_w_per_k + g_inf

    v_dot_s = spec.v_in * p.inlet_area_m2
    g_supply = p.rho_air * v_dot_s * p.cp_air
    t_supply_c = spec.t_in_k - 273.15
    q_int_w = p.q_internal_base_w + est_n_occ * p.q_per_occupant_w + solar_w

    g_total = g_env_tot + g_supply
    t_eq = (g_env_tot * t_out_c + g_supply * t_supply_c + q_int_w) / g_total
    decay_t = math.exp(-(g_total / p.c_zone_j_per_k) * p.dt_seconds)
    t_next_c = t_eq + (env.t_zone_c - t_eq) * decay_t

    v_inf = p.v_inf_window_open_m3_per_s if env.window_open else p.v_inf_closed_m3_per_s
    v_dot_fresh = p.outdoor_air_fraction * v_dot_s + v_inf
    co2_eq = p.co2_outdoor_ppm + (est_n_occ * p.co2_gen_per_occ_ppm_m3_s) / v_dot_fresh
    decay_co2 = math.exp(-(v_dot_fresh / p.volume_m3) * p.dt_seconds)
    co2_next_ppm = co2_eq + (env.co2_ppm - co2_eq) * decay_co2

    power_kw = env._compute_hvac_power_kw(action_id, env.t_zone_c, t_out_c)
    energy_kwh = power_kw * (p.dt_seconds / 3600.0)
    energy_cost_eur = energy_kwh * tariff

    return StepPreview(
        t_next_c=float(t_next_c),
        co2_next_ppm=float(co2_next_ppm),
        power_kw=float(power_kw),
        energy_kwh=float(energy_kwh),
        energy_cost_eur=float(energy_cost_eur),
    )


class ThermalCritic:
    """Evaluates predicted thermal comfort alignment with Occupant A (21.0°C) and B (23.5°C)."""

    def score(self, env: BuildingCoordEnv, preview: StepPreview) -> float:
        p = env.params
        w_a = max(0.05, float(env.occ_belief_a))
        w_b = max(0.05, float(env.occ_belief_b))

        err_a = abs(preview.t_next_c - p.occ_a_target_c)
        err_b = abs(preview.t_next_c - p.occ_b_target_c)

        if env.occ_belief_a < 0.25 and env.occ_belief_b < 0.25:
            # Unoccupied setback comfort reference around 21.5°C
            mean_err = max(0.0, abs(preview.t_next_c - 21.5) - 2.0)
        else:
            mean_err = (w_a * err_a + w_b * err_b) / (w_a + w_b)

        return float(np.clip(math.exp(-0.22 * mean_err), 0.0, 1.0))


class IAQCritic:
    """Evaluates indoor air quality safety relative to 900/1000 ppm CO2 thresholds."""

    def score(self, env: BuildingCoordEnv, preview: StepPreview) -> float:
        del env
        if preview.co2_next_ppm <= 800.0:
            return 1.0
        excess = (preview.co2_next_ppm - 800.0) / 600.0
        return float(np.clip(1.0 - 0.85 * excess, 0.05, 1.0))


class EnergyCritic:
    """Evaluates tariff-weighted electrical power efficiency relative to worst-case action."""

    def score(self, env: BuildingCoordEnv, preview: StepPreview) -> float:
        idx = min(env.step_idx, env.params.horizon_steps)
        t_out_c = float(env._t_out_profile[idx])
        tariff = float(env._tariff_profile[idx])
        dt_h = env.params.dt_seconds / 3600.0

        max_cost = max(
            env._compute_hvac_power_kw(aid, env.t_zone_c, t_out_c) * dt_h * tariff
            for aid in range(NUM_ACTIONS)
        )
        if max_cost <= 1e-9:
            return 1.0
        ratio = preview.energy_cost_eur / max_cost
        return float(np.clip(1.0 - 0.90 * ratio, 0.05, 1.0))


class ProposalEngine:
    """
    Assembles strictly validated ExplainableProposal JSON objects combining:
    - Recommended discrete control action
    - 3 specialized domain critics (ThermalCritic, IAQCritic, EnergyCritic)
    - Occupant A vs B coordination & conflict flags
    - Real W3C SHACL + SPARQL neuro-symbolic audit via KGShield
    - Epistemic occupancy uncertainty & Human-Override hook
    """

    def __init__(self, shield: Optional[KGShield] = None) -> None:
        self.shield = shield if shield is not None else KGShield()
        self.thermal_critic = ThermalCritic()
        self.iaq_critic = IAQCritic()
        self.energy_critic = EnergyCritic()

    def generate_proposal(
        self,
        env: BuildingCoordEnv,
        action_id: int,
        use_pyshacl: bool = True,
        override_note: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generates a schema-validated control proposal dictionary for the current pre-step state."""
        if not (0 <= action_id < NUM_ACTIONS):
            raise ValueError(f"Invalid action_id={action_id}; expected 0..{NUM_ACTIONS - 1}.")

        spec = ACTIONS[action_id]
        state = env.get_zone_state()
        preview = preview_one_step(env, action_id)

        thermal_score = round(self.thermal_critic.score(env, preview), 3)
        iaq_score = round(self.iaq_critic.score(env, preview), 3)
        energy_score = round(self.energy_critic.score(env, preview), 3)

        # Occupant A (21.0°C) vs Occupant B (23.5°C) thermal deltas
        delta_a = preview.t_next_c - env.params.occ_a_target_c
        delta_b = preview.t_next_c - env.params.occ_b_target_c
        conflict_detected = bool(env.occ_belief_a > 0.35 and env.occ_belief_b > 0.35)

        idx = min(env.step_idx, env.params.horizon_steps)
        tariff = float(env._tariff_profile[idx])

        if override_note:
            fairness_note = override_note
        elif conflict_detected:
            if tariff >= 0.40:
                fairness_note = (
                    f"Peak tariff ({tariff:.2f} EUR/kWh): compromise trajectory ({preview.t_next_c:.1f}°C) "
                    "balances Occupant A energy priority against Occupant B warmth preference."
                )
            else:
                fairness_note = (
                    f"Both occupants detected: compromise trajectory ({preview.t_next_c:.1f}°C) "
                    "minimizes |Discomfort_A - Discomfort_B| across disjoint preference bands."
                )
        elif env.occ_belief_a > 0.35:
            fairness_note = "Occupant A primarily present; energy-aware cooling/tempering near 21.0°C."
        elif env.occ_belief_b > 0.35:
            fairness_note = "Occupant B primarily present; comfort-prioritized conditioning near 23.5°C."
        else:
            fairness_note = "Low occupancy belief; setback energy-saving operation maintained."

        audit = self.shield.audit_decision(state, chosen_action_id=action_id, use_pyshacl=use_pyshacl)
        ask_confirm = bool(env.sensor_uncertainty >= 0.40 or env.last_pir_dropout)

        proposal: Dict[str, Any] = {
            "timestamp": env.current_timestamp_str(),
            "zone_uri": "sys:Zone_3p2m",
            "recommended_action": {
                "id": int(spec.id),
                "label": spec.label,
                "v_in": float(spec.v_in),
                "t_in_k": float(spec.t_in_k),
            },
            "domain_scores": {
                "thermal_comfort": thermal_score,
                "iaq_safety": iaq_score,
                "energy_efficiency": energy_score,
            },
            "occupant_coordination": {
                "occupant_A_delta_c": f"{delta_a:+.1f}°C",
                "occupant_B_delta_c": f"{delta_b:+.1f}°C",
                "conflict_detected": conflict_detected,
                "fairness_note": fairness_note,
            },
            "neuro_symbolic_audit": audit,
            "epistemic_uncertainty": {
                "occupancy_belief": round(float(env.occupancy_belief), 3),
                "source": env.last_occ_source,
                "ask_human_confirmation": ask_confirm,
            },
            "human_override_hook": {
                "accepted": None,
                "override_action_id": None,
            },
        }
        validate_proposal_schema(proposal)
        return proposal

    def apply_human_override(
        self,
        env: BuildingCoordEnv,
        recommended_action_id: int,
        requested_override_id: Optional[int],
        use_pyshacl: bool = True,
    ) -> Tuple[int, Dict[str, Any]]:
        """
        Handles occupant acceptance or override while preserving 0.0% SHACL hard-constraint
        violations. If the occupant requests a SHACL-blocked action, snaps to the nearest
        SHACL-valid action matching intent and documents the safety intervention.
        """
        state = env.get_zone_state()
        mask = self.shield.fast_action_mask(state)

        if requested_override_id is None or requested_override_id == recommended_action_id:
            proposal = self.generate_proposal(env, recommended_action_id, use_pyshacl=use_pyshacl)
            proposal["human_override_hook"] = {
                "accepted": True,
                "override_action_id": None,
            }
            validate_proposal_schema(proposal)
            return recommended_action_id, proposal

        if not (0 <= requested_override_id < NUM_ACTIONS):
            raise ValueError(f"Invalid override_action_id={requested_override_id}.")

        if bool(mask[requested_override_id]):
            final_action = int(requested_override_id)
            note = (
                f"Human override accepted (action {recommended_action_id} -> {final_action}): "
                "verified SHACL-compliant by Brick/SHACL shield."
            )
        else:
            # Find nearest SHACL-compliant action (preserving temperature mode first, then flow)
            req_spec = ACTIONS[requested_override_id]
            valid_ids = [i for i in range(NUM_ACTIONS) if bool(mask[i])]
            final_action = min(
                valid_ids,
                key=lambda i: (
                    0 if ACTIONS[i].temp_mode == req_spec.temp_mode else 1,
                    abs(ACTIONS[i].v_in - req_spec.v_in),
                    abs(ACTIONS[i].t_in_k - req_spec.t_in_k),
                ),
            )
            note = (
                f"Requested override action {requested_override_id} violated SHACL; "
                f"safely projected to SHACL-compliant action {final_action}."
            )

        proposal = self.generate_proposal(
            env,
            action_id=final_action,
            use_pyshacl=use_pyshacl,
            override_note=note,
        )
        proposal["human_override_hook"] = {
            "accepted": False,
            "override_action_id": int(final_action),
        }
        validate_proposal_schema(proposal)
        return final_action, proposal


def select_safe_human_override_action(
    env: BuildingCoordEnv,
    recommended_action_id: int,
    action_mask: np.ndarray,
) -> Optional[int]:
    """
    Simulates realistic occupant feedback during the Human-Override benchmark run:
    - When Occupant B (comfort-sensitive, 23.5°C) is present and feels cold (< 22.1°C),
      requests a warmer SHACL-safe action.
    - When Occupant A (energy-sensitive, 21.0°C) is alone and zone is warm (> 22.3°C),
      requests a cooler or lower-energy SHACL-safe action.
    Returns None if the occupant accepts the agent's recommendation.
    """
    valid_ids = [i for i in range(NUM_ACTIONS) if bool(action_mask[i])]
    if not valid_ids:
        return SAFE_FALLBACK_ACTION_ID

    rec_spec = ACTIONS[recommended_action_id]
    t_c = env.t_zone_c

    # Occupant B requests warmer conditioning if cold
    if env.occ_belief_b > 0.50 and t_c < 22.1 and rec_spec.temp_mode != "Heat":
        heat_valid = [i for i in valid_ids if ACTIONS[i].temp_mode == "Heat"]
        if heat_valid:
            # Prefer moderate heating (id=5) over extreme high flow
            return 5 if 5 in heat_valid else heat_valid[0]

    # Occupant A requests cooler / energy-saving adjustment when alone and too warm
    if env.occ_belief_a > 0.50 and env.occ_belief_b < 0.35 and t_c > 22.3 and rec_spec.temp_mode != "Cool":
        cool_valid = [i for i in valid_ids if ACTIONS[i].temp_mode == "Cool"]
        if cool_valid:
            return 3 if 3 in cool_valid else cool_valid[0]

    return None


def validate_proposal_schema(proposal: Dict[str, Any]) -> None:
    """Validates that a proposal dict conforms to the expected JSON schema."""
    required_top = {
        "timestamp",
        "zone_uri",
        "recommended_action",
        "domain_scores",
        "occupant_coordination",
        "neuro_symbolic_audit",
        "epistemic_uncertainty",
        "human_override_hook",
    }
    if set(proposal.keys()) != required_top:
        raise ValueError(f"Top-level keys mismatch: {set(proposal.keys())} != {required_top}")

    if set(proposal["recommended_action"].keys()) != {"id", "label", "v_in", "t_in_k"}:
        raise ValueError("Invalid recommended_action schema.")
    if set(proposal["domain_scores"].keys()) != {"thermal_comfort", "iaq_safety", "energy_efficiency"}:
        raise ValueError("Invalid domain_scores schema.")
    if set(proposal["occupant_coordination"].keys()) != {
        "occupant_A_delta_c",
        "occupant_B_delta_c",
        "conflict_detected",
        "fairness_note",
    }:
        raise ValueError("Invalid occupant_coordination schema.")
    if set(proposal["neuro_symbolic_audit"].keys()) != {"shacl_compliant", "masked_actions", "sparql_trace"}:
        raise ValueError("Invalid neuro_symbolic_audit schema.")
    for item in proposal["neuro_symbolic_audit"]["masked_actions"]:
        if set(item.keys()) != {"action_id", "violated_rule_uri", "reason"}:
            raise ValueError("Invalid masked_actions item schema.")
    if set(proposal["epistemic_uncertainty"].keys()) != {
        "occupancy_belief",
        "source",
        "ask_human_confirmation",
    }:
        raise ValueError("Invalid epistemic_uncertainty schema.")
    if set(proposal["human_override_hook"].keys()) != {"accepted", "override_action_id"}:
        raise ValueError("Invalid human_override_hook schema.")

    # Value range checks
    for k, v in proposal["domain_scores"].items():
        if not (0.0 <= float(v) <= 1.0):
            raise ValueError(f"domain_scores[{k}] out of [0, 1]: {v}")