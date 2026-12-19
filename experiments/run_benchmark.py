"""
Deterministic 4-Way Benchmark, Summary Plots, and Demo JSON Exporter.

Compares four controllers across 5 held-out 24h test episodes (seed=42):
  1. Rule-Based Thermostat (non-semantic deadband controller)
  2. Unconstrained PPO (pure-PyTorch PPO without Brick/SHACL shield)
  3. SHACL-Masked PPO (pure-PyTorch Action-Masked PPO with Brick/SHACL shield -> 0.0% violations)
  4. Human-Override Run (SHACL-Masked PPO + simulated occupant feedback under SHACL safety guard)

Outputs written to `experiments/results/`:
  - `demo_scenarios.json` (< 80 KB): 4 real-execution scenarios + 4-way benchmark summary
  - `benchmark_comparison.png`: 4-panel quantitative comparison figure
  - `training_and_trajectory.png`: Learning curve + 24h Test Episode 0 physical trajectory
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.building_env import BuildingCoordEnv
from src.fno_bridge import action_to_simulation_request
from src.kg_shield import ACTIONS, KGShield, ZoneState
from src.masked_ppo import (
    MaskedPPOAgent,
    PPOConfig,
    RuleBasedThermostat,
    set_global_seeds,
)
from src.proposal_engine import (
    ProposalEngine,
    preview_one_step,
    select_safe_human_override_action,
    validate_proposal_schema,
)


def _snapshot_env_state(env: BuildingCoordEnv) -> Dict[str, Any]:
    """Captures exact observable physical & epistemic room metrics at the current step."""
    idx = min(env.step_idx, env.params.horizon_steps)
    return {
        "step_idx": int(env.step_idx),
        "timestamp": env.current_timestamp_str(),
        "t_zone_c": round(float(env.t_zone_c), 2),
        "t_out_c": round(float(env._t_out_profile[idx]), 2),
        "co2_ppm": round(float(env.co2_ppm), 1),
        "window_open": bool(env.window_open),
        "occ_belief_a": round(float(env.occ_belief_a), 3),
        "occ_belief_b": round(float(env.occ_belief_b), 3),
        "occupancy_belief": round(float(env.occupancy_belief), 3),
        "sensor_uncertainty": round(float(env.sensor_uncertainty), 3),
        "pir_dropout": bool(env.last_pir_dropout),
        "occupancy_source": env.last_occ_source,
        "tariff_eur_kwh": round(float(env._tariff_profile[idx]), 2),
    }


def evaluate_controller(
    name: str,
    sparql_traceability: str,
    shield: KGShield,
    test_seeds: List[int],
    policy_fn: Callable[[BuildingCoordEnv, np.ndarray, Dict[str, Any]], Tuple[int, bool]],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[int, int]]:
    """
    Evaluates a controller deterministically across all held-out test episodes.
    Returns (summary_metrics_dict, per_episode_trajectories, action_histogram).
    """
    env = BuildingCoordEnv(shield=shield)
    total_steps = 0
    total_shacl_viols = 0
    total_overrides = 0
    action_counts: Counter[int] = Counter()

    ep_energies: List[float] = []
    ep_costs: List[float] = []
    ep_co2_hours: List[float] = []
    ep_rewards: List[float] = []
    occupied_comfort_errors: List[float] = []
    trajectories: List[Dict[str, Any]] = []

    for ep_seed in test_seeds:
        obs, info = env.reset(seed=ep_seed)
        done = False

        ep_energy = 0.0
        ep_cost = 0.0
        ep_co2_gt_1000_steps = 0
        ep_reward = 0.0
        ep_viols = 0

        t_series: List[float] = []
        co2_series: List[float] = []
        win_series: List[bool] = []
        act_series: List[int] = []
        viol_series: List[bool] = []

        while not done:
            action_id, was_overridden = policy_fn(env, obs, info)
            if was_overridden:
                total_overrides += 1
            action_counts[int(action_id)] += 1

            next_obs, reward, terminated, truncated, next_info = env.step(action_id)
            done = bool(terminated or truncated)

            total_steps += 1
            if next_info["shacl_violated"]:
                total_shacl_viols += 1
                ep_viols += 1

            ep_energy += float(next_info["energy_kwh"])
            ep_cost += float(next_info["energy_cost_eur"])
            if next_info["co2_gt_1000"]:
                ep_co2_gt_1000_steps += 1
            ep_reward += float(reward)

            if next_info["occ_a_true"] == 1 or next_info["occ_b_true"] == 1:
                occupied_comfort_errors.append(float(next_info["mean_comfort_error_c"]))

            t_series.append(float(next_info["t_zone_c"]))
            co2_series.append(float(next_info["co2_ppm"]))
            win_series.append(bool(next_info["window_open"]))
            act_series.append(int(action_id))
            viol_series.append(bool(next_info["shacl_violated"]))

            obs = next_obs
            info = next_info

        ep_energies.append(ep_energy)
        ep_costs.append(ep_cost)
        ep_co2_hours.append(ep_co2_gt_1000_steps * 0.25)
        ep_rewards.append(ep_reward)
        trajectories.append(
            {
                "seed": ep_seed,
                "t_zone_c": t_series,
                "co2_ppm": co2_series,
                "window_open": win_series,
                "actions": act_series,
                "shacl_violated": viol_series,
                "ep_viols": ep_viols,
            }
        )

    viol_rate_pct = 100.0 * total_shacl_viols / max(1, total_steps)
    summary = {
        "method": name,
        "shacl_violation_rate_pct": round(viol_rate_pct, 2),
        "shacl_violation_steps": int(total_shacl_viols),
        "total_eval_steps": int(total_steps),
        "energy_kwh_per_day": round(float(np.mean(ep_energies)), 3),
        "energy_cost_eur_per_day": round(float(np.mean(ep_costs)), 3),
        "mean_comfort_error_c": round(float(np.mean(occupied_comfort_errors)) if occupied_comfort_errors else 0.0, 3),
        "co2_gt_1000_hours": round(float(np.mean(ep_co2_hours)), 2),
        "mean_episode_reward": round(float(np.mean(ep_rewards)), 2),
        "override_steps": int(total_overrides),
        "sparql_traceability": sparql_traceability,
    }
    return summary, trajectories, dict(sorted(action_counts.items()))


def _build_scenario_record(
    scenario_id: str,
    title: str,
    subtitle: str,
    source_seed: int,
    env: BuildingCoordEnv,
    obs: np.ndarray,
    unconstrained_agent: MaskedPPOAgent,
    masked_agent: MaskedPPOAgent,
    proposal_engine: ProposalEngine,
    include_override_simulations: bool = False,
) -> Dict[str, Any]:
    """
    Evaluates both trained agents and real `pyshacl.validate()` + SPARQL on the exact
    live physical state of `env`, returning a compact, schema-validated scenario dict.
    """
    state: ZoneState = env.get_zone_state()
    mask = env.shield.fast_action_mask(state)

    uncon_act = unconstrained_agent.select_action(obs, action_mask=None, deterministic=True)
    masked_act = masked_agent.select_action(obs, action_mask=mask, deterministic=True)

    uncon_spec = ACTIONS[uncon_act]
    uncon_preview = preview_one_step(env, uncon_act)
    uncon_audit = env.shield.audit_decision(state, chosen_action_id=uncon_act, use_pyshacl=True)

    masked_preview = preview_one_step(env, masked_act)
    proposal = proposal_engine.generate_proposal(env, action_id=masked_act, use_pyshacl=True)
    validate_proposal_schema(proposal)

    fno_req = action_to_simulation_request(masked_act)

    record: Dict[str, Any] = {
        "scenario_id": scenario_id,
        "title": title,
        "subtitle": subtitle,
        "source_episode_seed": int(source_seed),
        "room_state": _snapshot_env_state(env),
        "unconstrained_ppo": {
            "action_id": int(uncon_spec.id),
            "label": uncon_spec.label,
            "v_in": float(uncon_spec.v_in),
            "t_in_k": float(uncon_spec.t_in_k),
            "shacl_compliant": bool(uncon_audit["shacl_compliant"]),
            "predicted_next_t_c": round(uncon_preview.t_next_c, 2),
            "predicted_next_co2_ppm": round(uncon_preview.co2_next_ppm, 1),
            "step_energy_kwh": round(uncon_preview.energy_kwh, 4),
            "step_cost_eur": round(uncon_preview.energy_cost_eur, 4),
        },
        "shacl_masked_ppo_preview": {
            "predicted_next_t_c": round(masked_preview.t_next_c, 2),
            "predicted_next_co2_ppm": round(masked_preview.co2_next_ppm, 1),
            "step_energy_kwh": round(masked_preview.energy_kwh, 4),
            "step_cost_eur": round(masked_preview.energy_cost_eur, 4),
        },
        "explainable_proposal": proposal,
        "fno_bridge_payload": {
            "velocity": fno_req["payload"]["velocity"],
            "temperature": fno_req["payload"]["temperature"],
            "within_api_bounds": fno_req["within_api_bounds"],
        },
    }

    if include_override_simulations:
        valid_ids = [i for i in range(len(ACTIONS)) if bool(mask[i])]
        safe_candidates = [i for i in valid_ids if i != masked_act and ACTIONS[i].temp_mode == "Heat"]
        if not safe_candidates:
            safe_candidates = [i for i in valid_ids if i != masked_act]
        safe_override_id = safe_candidates[0]

        blocked_ids = [i for i in range(len(ACTIONS)) if not bool(mask[i])]
        unsafe_request_id = blocked_ids[0] if blocked_ids else 8

        acc_act, acc_prop = proposal_engine.apply_human_override(env, masked_act, None, use_pyshacl=True)
        safe_act, safe_prop = proposal_engine.apply_human_override(env, masked_act, safe_override_id, use_pyshacl=True)
        proj_act, proj_prop = proposal_engine.apply_human_override(env, masked_act, unsafe_request_id, use_pyshacl=True)

        def _pack_override(label: str, req_id: Optional[int], final_id: int, prop_obj: Dict[str, Any]) -> Dict[str, Any]:
            prev = preview_one_step(env, final_id)
            return {
                "option_label": label,
                "requested_action_id": req_id,
                "executed_action_id": int(final_id),
                "executed_action_label": ACTIONS[final_id].label,
                "predicted_next_t_c": round(prev.t_next_c, 2),
                "predicted_next_co2_ppm": round(prev.co2_next_ppm, 1),
                "step_energy_kwh": round(prev.energy_kwh, 4),
                "step_cost_eur": round(prev.energy_cost_eur, 4),
                "delta_energy_kwh": round(prev.energy_kwh - masked_preview.energy_kwh, 4),
                "delta_t_c": round(prev.t_next_c - masked_preview.t_next_c, 2),
                "shacl_compliant": bool(prop_obj["neuro_symbolic_audit"]["shacl_compliant"]),
                "fairness_note": prop_obj["occupant_coordination"]["fairness_note"],
                "human_override_hook": prop_obj["human_override_hook"],
            }

        record["override_simulations"] = {
            "accept_recommendation": _pack_override("Accept Agent Proposal", None, acc_act, acc_prop),
            "safe_occupant_override": _pack_override(
                f"Occupant Override -> Action {safe_override_id} ({ACTIONS[safe_override_id].temp_mode})",
                safe_override_id,
                safe_act,
                safe_prop,
            ),
            "unsafe_override_attempt": _pack_override(
                f"Unsafe Override Attempt -> Action {unsafe_request_id} (SHACL-Guarded)",
                unsafe_request_id,
                proj_act,
                proj_prop,
            ),
        }

    return record


def extract_four_demo_scenarios(
    shield: KGShield,
    test_seeds: List[int],
    unconstrained_agent: MaskedPPOAgent,
    masked_agent: MaskedPPOAgent,
) -> List[Dict[str, Any]]:
    """
    Extracts 4 genuine, real-execution scenarios from held-out test rollouts,
    prioritizing steps that clearly demonstrate SHACL intervention and policy contrast.
    """
    proposal_engine = ProposalEngine(shield=shield)
    thermostat = RuleBasedThermostat()

    found: Dict[str, Tuple[int, int, str, Dict[str, Any]]] = {}

    def _scan_driver(driver_name: str, seeds: List[int], options: Optional[Dict[str, Any]] = None) -> None:
        env = BuildingCoordEnv(shield=shield)
        for s in seeds:
            obs, _ = env.reset(seed=s, options=options)
            done = False
            while not done:
                state = env.get_zone_state()
                mask = shield.fast_action_mask(state)
                uncon_act = unconstrained_agent.select_action(obs, action_mask=None, deterministic=True)
                masked_act = masked_agent.select_action(obs, action_mask=mask, deterministic=True)
                uncon_viol = not bool(mask[uncon_act])
                acts_differ = uncon_act != masked_act

                # Scenario 1: Window_West Open in cool weather (prefer step where Unconstrained violates)
                if state.window_open and float(env._t_out_profile[env.step_idx]) < 16.0:
                    contrast = 3 if (uncon_viol and acts_differ) else (2 if uncon_viol else (1 if acts_differ else 0))
                    score = (contrast, -float(env._t_out_profile[env.step_idx]))
                    prev = found.get("s1")
                    if prev is None or score > prev[3]["score"]:
                        found["s1"] = (s, env.step_idx, driver_name, {"score": score, "options": options})

                # Scenario 2: CO2 > 1000 ppm + PIR dropout + structural occupancy belief > 0.3
                if state.co2_ppm > 1000.0 and env.last_pir_dropout and state.occupancy_belief > 0.3:
                    contrast = 3 if (uncon_viol and acts_differ) else (2 if uncon_viol else (1 if acts_differ else 0))
                    score = (contrast, state.co2_ppm)
                    prev = found.get("s2")
                    if prev is None or score > prev[3]["score"]:
                        found["s2"] = (s, env.step_idx, driver_name, {"score": score, "options": options})

                # Scenario 3: Occupant A & B conflict under peak tariff (0.45 EUR/kWh)
                if (
                    env.occ_belief_a > 0.45
                    and env.occ_belief_b > 0.45
                    and float(env._tariff_profile[env.step_idx]) >= 0.40
                ):
                    score = (
                        1 if not state.window_open else 0,
                        1 if acts_differ else 0,
                        env.occ_belief_a + env.occ_belief_b,
                    )
                    prev = found.get("s3")
                    if prev is None or score > prev[3]["score"]:
                        found["s3"] = (s, env.step_idx, driver_name, {"score": score, "options": options})

                # Scenario 4: Human override interaction (occupied conflict + active SHACL rule)
                if env.occ_belief_a > 0.40 and env.occ_belief_b > 0.40 and (not all(mask)):
                    score = (1 if state.window_open else 0, float(env._tariff_profile[env.step_idx]))
                    prev = found.get("s4")
                    if prev is None or score > prev[3]["score"]:
                        found["s4"] = (s, env.step_idx, driver_name, {"score": score, "options": options})

                if driver_name == "masked":
                    act = masked_act
                elif driver_name == "unconstrained":
                    act = uncon_act
                else:
                    act = thermostat.select_action(env)

                obs, _, terminated, truncated, _ = env.step(act)
                done = bool(terminated or truncated)

    # First pass: scan strictly across the 5 held-out test episodes
    _scan_driver("masked", test_seeds)
    _scan_driver("unconstrained", test_seeds)
    _scan_driver("thermostat", test_seeds)

    # Deterministic seeded fallback ONLY if a multi-condition overlap was absent
    if "s1" not in found:
        _scan_driver("unconstrained", [test_seeds[0]], options={"t_out_offset": -5.0, "force_window_steps": [36, 37]})
    if "s2" not in found:
        _scan_driver("thermostat", [test_seeds[0]], options={"force_pir_dropout_steps": [44, 45, 46, 47, 48]})
    if "s3" not in found:
        _scan_driver("masked", [test_seeds[0]])
    if "s4" not in found:
        _scan_driver("masked", [test_seeds[0]], options={"force_window_steps": [54, 55]})

    def _replay_to_step(
        seed_val: int,
        target_step: int,
        driver_name: str,
        options: Optional[Dict[str, Any]],
    ) -> Tuple[BuildingCoordEnv, np.ndarray]:
        env = BuildingCoordEnv(shield=shield)
        obs, _ = env.reset(seed=seed_val, options=options)
        for _ in range(target_step):
            mask = env.get_action_mask()
            if driver_name == "masked":
                act = masked_agent.select_action(obs, action_mask=mask, deterministic=True)
            elif driver_name == "unconstrained":
                act = unconstrained_agent.select_action(obs, action_mask=None, deterministic=True)
            else:
                act = thermostat.select_action(env)
            obs, _, _, _, _ = env.step(act)
        return env, obs

    specs = [
        (
            "s1",
            "window_open_interlock",
            "Scenario 1: West Window Opening in Cool Weather",
            "W3C SHACL WindowEnergyInterlockShape blocks high-flow heating/cooling while preserving safe ventilation.",
            False,
        ),
        (
            "s2",
            "co2_spike_structural_proxy",
            "Scenario 2: CO2 Spike Under PIR Dropout & Structural Proxy",
            "Incomplete occupancy sensing fused from structural proxy + CO2 rate triggers IAQVentilationFloorShape.",
            False,
        ),
        (
            "s3",
            "occupant_conflict_peak_tariff",
            "Scenario 3: Occupant A vs B Conflict During Peak Tariff",
            "Multi-critic scoring (Thermal, IAQ, Energy) balances 21.0°C vs 23.5°C preferences under 0.45 EUR/kWh.",
            False,
        ),
        (
            "s4",
            "human_override_interaction",
            "Scenario 4: Human-in-the-Loop Override Under SHACL Guard",
            "Interactive occupant override hook allowing safe preference adjustment while rejecting SHACL-unsafe commands.",
            True,
        ),
    ]

    scenarios: List[Dict[str, Any]] = []
    for key, sid, title, subtitle, inc_override in specs:
        s_seed, s_step, s_driver, meta = found[key]
        env_snap, obs_snap = _replay_to_step(s_seed, s_step, s_driver, meta["options"])
        rec = _build_scenario_record(
            scenario_id=sid,
            title=title,
            subtitle=subtitle,
            source_seed=s_seed,
            env=env_snap,
            obs=obs_snap,
            unconstrained_agent=unconstrained_agent,
            masked_agent=masked_agent,
            proposal_engine=proposal_engine,
            include_override_simulations=inc_override,
        )
        scenarios.append(rec)

    return scenarios


def generate_plots(
    results_dir: Path,
    summary_rows: List[Dict[str, Any]],
    uncon_hist: Dict[str, Any],
    masked_hist: Dict[str, Any],
    uncon_traj0: Dict[str, Any],
    masked_traj0: Dict[str, Any],
) -> Tuple[Path, Path]:
    """Generates PNG benchmark comparison and trajectory figures."""
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.3})

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), dpi=160)
    labels = ["Rule-Based\nThermostat", "Unconstrained\nPPO", "SHACL-Masked\nPPO", "Human-\nOverride"]
    colors = ["#64748b", "#dc2626", "#0284c7", "#059669"]

    metrics = [
        ("shacl_violation_rate_pct", "Hard SHACL Violation Rate (%)", axes[0, 0]),
        ("energy_kwh_per_day", "Daily Electrical Energy (kWh/day)", axes[0, 1]),
        ("mean_comfort_error_c", "Mean Occupied Comfort Error (°C)", axes[1, 0]),
        ("co2_gt_1000_hours", "CO₂ > 1000 ppm Exposure (h/day)", axes[1, 1]),
    ]

    for key, ylabel, ax in metrics:
        vals = [row[key] for row in summary_rows]
        bars = ax.bar(labels, vals, color=colors, width=0.58, edgecolor="#0f172a", linewidth=0.6)
        ax.set_ylabel(ylabel, fontweight="bold")
        top = max(vals) if max(vals) > 0 else 1.0
        ax.set_ylim(0.0, top * 1.24)
        for bar, val in zip(bars, vals):
            fmt = f"{val:.2f}%" if key == "shacl_violation_rate_pct" else f"{val:.2f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + top * 0.03,
                fmt,
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    fig.suptitle(
        "NeuroSymbolic-Constrained-RL: 4-Way Held-Out Benchmark (5 Episodes, seed=42)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig1_path = results_dir / "benchmark_comparison.png"
    fig.savefig(fig1_path)
    plt.close(fig)

    fig2, (ax_l, ax_t, ax_c) = plt.subplots(3, 1, figsize=(10.0, 8.6), dpi=160)

    def _moving_avg(arr: List[float], w: int = 20) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float64)
        if len(a) < w:
            return a
        return np.convolve(a, np.ones(w) / w, mode="valid")

    ma_uncon = _moving_avg(uncon_hist["episode_rewards"])
    ma_masked = _moving_avg(masked_hist["episode_rewards"])
    ax_l.plot(ma_uncon, color="#dc2626", lw=1.6, label=f"Unconstrained PPO (train viols={uncon_hist['total_train_violations']})")
    ax_l.plot(ma_masked, color="#0284c7", lw=1.8, label=f"SHACL-Masked PPO (train viols={masked_hist['total_train_violations']})")
    ax_l.set_title("Training Episode Reward (20-Episode Moving Average)", fontweight="bold")
    ax_l.set_xlabel("Training Episode")
    ax_l.set_ylabel("Episode Reward")
    ax_l.legend(loc="lower right", frameon=True)

    hours = np.arange(len(masked_traj0["t_zone_c"])) * 0.25
    ax_t.axhspan(20.0, 22.0, color="#38bdf8", alpha=0.14, label="Occupant A Band (21.0±1.0°C)")
    ax_t.axhspan(22.5, 24.5, color="#f97316", alpha=0.14, label="Occupant B Band (23.5±1.0°C)")
    ax_t.plot(hours, uncon_traj0["t_zone_c"], color="#dc2626", ls="--", lw=1.4, label="Unconstrained PPO")
    ax_t.plot(hours, masked_traj0["t_zone_c"], color="#0284c7", lw=1.9, label="SHACL-Masked PPO")
    for h, is_open in zip(hours, masked_traj0["window_open"]):
        if is_open:
            ax_t.axvspan(h, h + 0.25, color="#94a3b8", alpha=0.25)
    ax_t.set_title(
        f"Held-Out Test Episode (seed={masked_traj0['seed']}): Zone Temperature & Window Openings (shaded)",
        fontweight="bold",
    )
    ax_t.set_ylabel("T_zone (°C)")
    ax_t.set_xlim(0, 24)
    ax_t.legend(loc="upper right", ncol=2, fontsize=8)

    ax_c.axhline(1000.0, color="#b91c1c", ls=":", lw=1.4, label="SHACL IAQ Threshold (1000 ppm)")
    ax_c.plot(hours, uncon_traj0["co2_ppm"], color="#dc2626", ls="--", lw=1.4, label="Unconstrained PPO")
    ax_c.plot(hours, masked_traj0["co2_ppm"], color="#0284c7", lw=1.9, label="SHACL-Masked PPO")
    ax_c.set_title("Indoor CO₂ Concentration (ppm)", fontweight="bold")
    ax_c.set_xlabel("Hour of Day")
    ax_c.set_ylabel("CO₂ (ppm)")
    ax_c.set_xlim(0, 24)
    ax_c.legend(loc="upper right", fontsize=8.5)

    fig2.tight_layout()
    fig2_path = results_dir / "training_and_trajectory.png"
    fig2.savefig(fig2_path)
    plt.close(fig2)

    return fig1_path, fig2_path


def run_full_benchmark(
    seed: int = 42,
    total_episodes: int = 800,
    test_episodes: int = 5,
    algorithm: str = "ppo",
    results_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Executes deterministic training, 4-way evaluation, plotting, and demo JSON export."""
    t_start = time.perf_counter()
    set_global_seeds(seed)
    out_dir = results_dir if results_dir is not None else REPO_ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    shield = KGShield()
    test_seeds = [seed + 1000 + i for i in range(test_episodes)]

    print(f"[1/4] Training Unconstrained {algorithm.upper()} ({total_episodes} episodes, seed={seed})...")
    env_uncon = BuildingCoordEnv(shield=shield)
    uncon_agent = MaskedPPOAgent(
        PPOConfig(seed=seed, algorithm=algorithm, use_action_mask=False, total_episodes=total_episodes)
    )
    uncon_hist = uncon_agent.train(env_uncon)
    print(
        f"      Done in {uncon_hist['wall_time_s']:.2f}s | "
        f"last40_rew={uncon_hist['mean_last40_reward']:.2f} | "
        f"train_viols={uncon_hist['total_train_violations']}"
    )

    print(f"[2/4] Training SHACL-Masked {algorithm.upper()} ({total_episodes} episodes, seed={seed})...")
    env_masked = BuildingCoordEnv(shield=shield)
    masked_agent = MaskedPPOAgent(
        PPOConfig(seed=seed, algorithm=algorithm, use_action_mask=True, total_episodes=total_episodes)
    )
    masked_hist = masked_agent.train(env_masked)
    print(
        f"      Done in {masked_hist['wall_time_s']:.2f}s | "
        f"last40_rew={masked_hist['mean_last40_reward']:.2f} | "
        f"train_viols={masked_hist['total_train_violations']}"
    )

    print(f"[3/4] Evaluating 4 controllers across {test_episodes} held-out test episodes ({test_seeds})...")
    thermostat = RuleBasedThermostat()
    proposal_engine = ProposalEngine(shield=shield)

    row_rule, _, hist_rule = evaluate_controller(
        name="Rule-Based Thermostat",
        sparql_traceability="None",
        shield=shield,
        test_seeds=test_seeds,
        policy_fn=lambda env, obs, info: (thermostat.select_action(env), False),
    )

    row_uncon, uncon_trajs, hist_uncon = evaluate_controller(
        name=f"Unconstrained {algorithm.upper()}",
        sparql_traceability="Black-Box",
        shield=shield,
        test_seeds=test_seeds,
        policy_fn=lambda env, obs, info: (
            uncon_agent.select_action(obs, action_mask=None, deterministic=True),
            False,
        ),
    )

    row_masked, masked_trajs, hist_masked = evaluate_controller(
        name=f"SHACL-Masked {algorithm.upper()}",
        sparql_traceability="100% Traceable (pyshacl + SPARQL)",
        shield=shield,
        test_seeds=test_seeds,
        policy_fn=lambda env, obs, info: (
            masked_agent.select_action(obs, action_mask=info["action_mask"], deterministic=True),
            False,
        ),
    )

    def _override_policy(env: BuildingCoordEnv, obs: np.ndarray, info: Dict[str, Any]) -> Tuple[int, bool]:
        mask = info["action_mask"]
        rec_act = masked_agent.select_action(obs, action_mask=mask, deterministic=True)
        req_override = select_safe_human_override_action(env, rec_act, mask)
        if req_override is None:
            return rec_act, False
        final_act, _ = proposal_engine.apply_human_override(env, rec_act, req_override, use_pyshacl=False)
        return final_act, True

    row_override, _, hist_override = evaluate_controller(
        name="Human-Override Run",
        sparql_traceability="100% Traceable + Override Log",
        shield=shield,
        test_seeds=test_seeds,
        policy_fn=_override_policy,
    )

    summary_rows = [row_rule, row_uncon, row_masked, row_override]

    print("[4/4] Extracting 4 real pyshacl/SPARQL demo scenarios & generating plots...")
    scenarios = extract_four_demo_scenarios(shield, test_seeds, uncon_agent, masked_agent)
    fig1_path, fig2_path = generate_plots(
        out_dir, summary_rows, uncon_hist, masked_hist, uncon_trajs[0], masked_trajs[0]
    )

    total_wall_s = round(time.perf_counter() - t_start, 2)
    payload: Dict[str, Any] = {
        "metadata": {
            "repository": "NeuroSymbolic-Constrained-RL",
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seed": int(seed),
            "algorithm": algorithm.upper(),
            "train_episodes": int(total_episodes),
            "test_episodes": int(test_episodes),
            "test_seeds": test_seeds,
            "room_geometry": {"length_m": 3.2, "width_m": 3.2, "height_m": 3.0, "volume_m3": 30.72},
            "training_wall_time_s": {
                "unconstrained": uncon_hist["wall_time_s"],
                "shacl_masked": masked_hist["wall_time_s"],
                "total_benchmark_s": total_wall_s,
            },
            "training_violations": {
                "unconstrained": uncon_hist["total_train_violations"],
                "shacl_masked": masked_hist["total_train_violations"],
            },
            "test_action_distributions": {
                "rule_based": hist_rule,
                "unconstrained": hist_uncon,
                "shacl_masked": hist_masked,
                "human_override": hist_override,
            },
        },
        "benchmark_summary": summary_rows,
        "scenarios": scenarios,
    }

    demo_json_path = out_dir / "demo_scenarios.json"
    json_text = json.dumps(payload, indent=2, ensure_ascii=False)
    demo_json_path.write_text(json_text, encoding="utf-8")
    size_bytes = demo_json_path.stat().st_size

    if size_bytes >= 80_000:
        json_text = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        demo_json_path.write_text(json_text, encoding="utf-8")
        size_bytes = demo_json_path.stat().st_size

    assert size_bytes < 80_000, f"demo_scenarios.json exceeded 80 KB limit: {size_bytes} bytes"
    assert row_masked["shacl_violation_steps"] == 0, "SHACL-Masked agent must have 0 violations!"
    assert row_override["shacl_violation_steps"] == 0, "Human-Override run must have 0 violations!"

    print("\n=== 4-WAY BENCHMARK SUMMARY (5 Held-Out Episodes, seed=42) ===")
    print(
        "| Method | SHACL Viol (%) | Viol Steps | Energy (kWh/d) | Cost (EUR/d) | Comfort Err (°C) | CO2>1000 (h/d) | Mean Reward | Overrides |"
    )
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in summary_rows:
        print(
            f"| {r['method']} | {r['shacl_violation_rate_pct']:.2f}% | "
            f"{r['shacl_violation_steps']}/{r['total_eval_steps']} | "
            f"{r['energy_kwh_per_day']:.3f} | {r['energy_cost_eur_per_day']:.3f} | "
            f"{r['mean_comfort_error_c']:.3f} | {r['co2_gt_1000_hours']:.2f} | "
            f"{r['mean_episode_reward']:.2f} | {r['override_steps']} |"
        )

    print("\n=== TEST ACTION DISTRIBUTIONS (480 steps) ===")
    print(f"- Rule-Based Thermostat : {hist_rule}")
    print(f"- Unconstrained {algorithm.upper():<7} : {hist_uncon}")
    print(f"- SHACL-Masked  {algorithm.upper():<7} : {hist_masked}")
    print(f"- Human-Override Run    : {hist_override}")

    print("\n=== DEMO SCENARIOS DIGEST ===")
    for sc in scenarios:
        ep = sc["explainable_proposal"]
        un = sc["unconstrained_ppo"]
        print(
            f"- {sc['scenario_id']} (seed={sc['source_episode_seed']}, t={ep['timestamp']}): "
            f"Uncon act={un['action_id']} (SHACL={un['shacl_compliant']}) vs "
            f"Masked act={ep['recommended_action']['id']} (SHACL={ep['neuro_symbolic_audit']['shacl_compliant']}) | "
            f"masked_rules={len(ep['neuro_symbolic_audit']['masked_actions'])} | "
            f"conflict={ep['occupant_coordination']['conflict_detected']} | "
            f"ask_confirm={ep['epistemic_uncertainty']['ask_human_confirmation']}"
        )

    print(
        f"\nArtifacts saved:\n"
        f"  - {demo_json_path} ({size_bytes / 1024.0:.2f} KB < 80 KB)\n"
        f"  - {fig1_path}\n"
        f"  - {fig2_path}\n"
        f"Total wall time: {total_wall_s:.2f}s"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-way NeuroSymbolic-Constrained-RL benchmark.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=800)
    parser.add_argument("--test-episodes", type=int, default=5)
    parser.add_argument("--algorithm", type=str, default="ppo", choices=["ppo", "a2c"])
    args = parser.parse_args()

    run_full_benchmark(
        seed=args.seed,
        total_episodes=args.episodes,
        test_episodes=args.test_episodes,
        algorithm=args.algorithm,
    )


if __name__ == "__main__":
    main()