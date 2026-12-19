"""
Offline Schema & Tensor Adapter between NeuroSymbolic-Constrained-RL and AI-CFDLab (FNO-2D).

Strictly synchronized with `app.py` (HVAC_Surrogate_Project) FNOConfig and
SimulationRequest constants so every discrete RL action maps cleanly onto the
3.2m x 3.2m 64x64 Fourier Neural Operator surrogate without requiring live
network calls to Render during RL training, evaluation, or CI verification.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
import torch

from src.kg_shield import ACTIONS, NUM_ACTIONS


@dataclass(frozen=True)
class FNOBridgeConfig:
    """Immutable constants mirrored verbatim from AI-CFDLab app.py (FNOConfig)."""

    # Spatial domain (3.2m x 3.2m room discretized on 64x64 uniform grid)
    room_length_m: float = 3.2
    grid_size: int = 64
    dx_m: float = 0.05

    # SimulationRequest Pydantic validation envelope from app.py
    velocity_bounds_mps: Tuple[float, float] = (0.5, 3.0)
    temperature_bounds_k: Tuple[float, float] = (288.15, 303.15)

    # Exact Min-Max scaling constants from trained weights_real_v2.npz (app.py)
    x_min: Tuple[float, float] = (0.5005900859832764, 288.1639404296875)
    x_max: Tuple[float, float] = (2.997745990753174, 303.1484069824219)
    y_min: Tuple[float, float, float] = (
        -0.8491503000259399,
        -3.465104103088379,
        288.1639404296875,
    )
    y_max: Tuple[float, float, float] = (
        3.000093936920166,
        1.088096022605896,
        310.1499938964844,
    )


DEFAULT_FNO_CONFIG = FNOBridgeConfig()


def action_to_simulation_request(
    action_id: int,
    config: FNOBridgeConfig = DEFAULT_FNO_CONFIG,
) -> Dict[str, Any]:
    """
    Maps a discrete control action_id (0..8) into an AI-CFDLab `POST /predict` payload
    matching `SimulationRequest(velocity, temperature)` plus transparent LHS-hull diagnostics.
    """
    if not (0 <= action_id < NUM_ACTIONS):
        raise ValueError(f"Invalid action_id={action_id}; expected 0..{NUM_ACTIONS - 1}.")

    spec = ACTIONS[action_id]
    v_lo, v_hi = config.velocity_bounds_mps
    t_lo, t_hi = config.temperature_bounds_k

    within_api_bounds = (v_lo <= spec.v_in <= v_hi) and (t_lo <= spec.t_in_k <= t_hi)
    within_lhs_hull = (
        (config.x_min[0] <= spec.v_in <= config.x_max[0])
        and (config.x_min[1] <= spec.t_in_k <= config.x_max[1])
    )

    margin_note = (
        "Strictly inside trained 500-case LHS sample hull."
        if within_lhs_hull
        else (
            "Valid within SimulationRequest API bounds [0.5, 3.0] m/s; "
            f"velocity {spec.v_in:.2f} m/s is {config.x_min[0] - spec.v_in:.6f} m/s "
            "below empirical LHS minimum X_MIN[0]."
        )
    )

    return {
        "action_id": spec.id,
        "label": spec.label,
        "payload": {
            "velocity": float(spec.v_in),
            "temperature": float(spec.t_in_k),
        },
        "within_api_bounds": bool(within_api_bounds),
        "within_lhs_training_hull": bool(within_lhs_hull),
        "lhs_margin_note": margin_note,
    }


def build_fno_input_tensor(
    action_id: int,
    config: FNOBridgeConfig = DEFAULT_FNO_CONFIG,
    device: str = "cpu",
) -> torch.Tensor:
    """
    Constructs the exact normalized (1, 2, 64, 64) broadcast boundary tensor
    matching `prepare_input_tensor()` in AI-CFDLab `app.py`.
    """
    req = action_to_simulation_request(action_id, config=config)
    if not req["within_api_bounds"]:
        raise ValueError(f"Action {action_id} falls outside AI-CFDLab SimulationRequest bounds.")

    v_in = req["payload"]["velocity"]
    t_in = req["payload"]["temperature"]

    vel_scaled = (v_in - config.x_min[0]) / (config.x_max[0] - config.x_min[0])
    temp_scaled = (t_in - config.x_min[1]) / (config.x_max[1] - config.x_min[1])

    tensor = torch.empty((1, 2, config.grid_size, config.grid_size), dtype=torch.float32, device=device)
    tensor[0, 0].fill_(vel_scaled)
    tensor[0, 1].fill_(temp_scaled)
    return tensor


def audit_spatial_field(
    fields: np.ndarray,
    config: FNOBridgeConfig = DEFAULT_FNO_CONFIG,
) -> Dict[str, float]:
    """
    Computes spatial comfort, draft-risk, and 2nd-order central-difference continuity
    residual diagnostics for any physical (3, 64, 64) [Vx, Vy, T_K] field returned by
    offline or remote AI-CFDLab FNO-2D inference.
    """
    arr = np.asarray(fields, dtype=np.float64)
    if arr.shape != (3, config.grid_size, config.grid_size):
        raise ValueError(
            f"Expected fields shape (3, {config.grid_size}, {config.grid_size}), got {arr.shape}."
        )

    vx, vy, temp_k = arr[0], arr[1], arr[2]
    speed = np.hypot(vx, vy)

    # Interior 2nd-order central-difference divergence residual (excluding outer walls)
    dvx_dx = (vx[1:-1, 2:] - vx[1:-1, :-2]) / (2.0 * config.dx_m)
    dvy_dy = (vy[2:, 1:-1] - vy[:-2, 1:-1]) / (2.0 * config.dx_m)
    div = dvx_dx + dvy_dy
    continuity_rms = float(np.sqrt(np.mean(div ** 2)))

    # Occupied interior core (excluding 6-cell boundary buffer ~ 0.30 m from walls)
    core_temp_c = temp_k[6:-6, 6:-6] - 273.15
    core_speed = speed[6:-6, 6:-6]

    return {
        "mean_core_temp_c": float(np.mean(core_temp_c)),
        "core_temp_std_c": float(np.std(core_temp_c)),
        "core_temp_spread_c": float(np.max(core_temp_c) - np.min(core_temp_c)),
        "draft_risk_fraction": float(np.mean(core_speed > 0.25)),
        "continuity_rms_s_inv": continuity_rms,
    }