"""
Gymnasium Environment for 24-Hour Constrained Multi-Objective Thermal-Energy Control.

Models the 3.2m x 3.2m x 3.0m (30.72 m^3) thermal-IAQ zone aligned with AI-CFDLab:
- Horizon: T = 96 steps (15-minute intervals, dt = 900 s).
- Physics: Analytically integrated RC thermal balance + CO2 mass balance (NaN-free).
- Incomplete Sensing: Stochastic PIR dropout bursts fused with a noisy structural-response
  occupancy proxy and CO2 rate-of-change estimator to yield occupancy beliefs & uncertainty.
- Conflicting Occupants:
    * Occupant A: 21.0°C ± 1.0°C (energy-sensitive).
    * Occupant B: 23.5°C ± 1.0°C (comfort-sensitive).
- Observation Space (10-dim float32 normalized):
    [T_zone, T_out, CO2_ppm, window_open, occ_belief_A, occ_belief_B,
     sensor_uncertainty, energy_tariff, sin_time, cos_time]
- Action Space: Discrete(9) matching kg_shield.ACTIONS and app.py bounds.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from src.kg_shield import ACTIONS, KGShield, NUM_ACTIONS, ZoneState


@dataclass(frozen=True)
class BuildingPhysicsParams:
    """Calibrated physical constants for the 3.2m x 3.2m x 3.0m smart room."""

    # Geometry (aligned with AI-CFDLab 3.2m x 3.2m room, 3.0m ceiling)
    length_m: float = 3.2
    width_m: float = 3.2
    height_m: float = 3.0
    volume_m3: float = 30.72

    # Air properties & thermal capacitance (air + light internal thermal mass)
    rho_air: float = 1.2           # kg/m^3
    cp_air: float = 1005.0         # J/(kg·K)
    c_zone_j_per_k: float = 3.5e5  # J/K

    # Envelope & infiltration conductances (W/K)
    g_envelope_w_per_k: float = 14.0
    g_inf_closed_w_per_k: float = 3.0
    g_inf_window_open_w_per_k: float = 58.0

    # Supply diffuser & ventilation parameters
    # f_oa=0.42 yields CO2_eq ~ 1612 ppm at Low (triggers IAQ SHACL) and ~ 889 ppm at Med (safe)
    inlet_area_m2: float = 0.032
    outdoor_air_fraction: float = 0.42
    v_inf_closed_m3_per_s: float = 0.0020
    v_inf_window_open_m3_per_s: float = 0.0450

    # Internal thermal loads & CO2 generation
    q_internal_base_w: float = 80.0
    q_per_occupant_w: float = 75.0
    co2_outdoor_ppm: float = 420.0
    co2_gen_per_occ_ppm_m3_s: float = 5.2

    # HVAC power model
    hvac_cop: float = 3.0
    fan_power_max_kw: float = 0.25
    v_ref_max_mps: float = 2.8
    neutral_coil_factor: float = 0.55  # Partial heat-recovery tempering factor

    # Occupant thermal preferences
    occ_a_target_c: float = 21.0
    occ_a_band_c: float = 1.0
    occ_b_target_c: float = 23.5
    occ_b_band_c: float = 1.0

    # Time discretization
    dt_seconds: float = 900.0
    horizon_steps: int = 96


class BuildingCoordEnv(gym.Env):
    """
    24-hour single-zone thermal-energy control environment with partial occupancy observability,
    conflicting occupant preferences, and integrated Brick/SHACL shield auditing.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        shield: Optional[KGShield] = None,
        params: Optional[BuildingPhysicsParams] = None,
    ) -> None:
        super().__init__()
        self.shield = shield if shield is not None else KGShield()
        self.params = params if params is not None else BuildingPhysicsParams()

        self.action_space = spaces.Discrete(NUM_ACTIONS)
        self.observation_space = spaces.Box(
            low=-5.0,
            high=5.0,
            shape=(10,),
            dtype=np.float32,
        )

        # Episode state variables (initialized in reset)
        self.step_idx: int = 0
        self.t_zone_c: float = 21.5
        self.co2_ppm: float = 450.0
        self.prev_co2_ppm: float = 450.0
        self.window_open: bool = False

        # Schedules generated per episode
        self._t_out_profile: np.ndarray = np.zeros(self.params.horizon_steps + 1, dtype=np.float64)
        self._solar_profile_w: np.ndarray = np.zeros(self.params.horizon_steps + 1, dtype=np.float64)
        self._tariff_profile: np.ndarray = np.zeros(self.params.horizon_steps + 1, dtype=np.float64)
        self._window_profile: np.ndarray = np.zeros(self.params.horizon_steps + 1, dtype=bool)
        self._occ_a_true_profile: np.ndarray = np.zeros(self.params.horizon_steps + 1, dtype=np.int32)
        self._occ_b_true_profile: np.ndarray = np.zeros(self.params.horizon_steps + 1, dtype=np.int32)
        self._pir_dropout_profile: np.ndarray = np.zeros(self.params.horizon_steps + 1, dtype=bool)

        # Belief-state variables (incomplete sensing)
        self.occ_belief_a: float = 0.0
        self.occ_belief_b: float = 0.0
        self.sensor_uncertainty: float = 0.1
        self.last_occ_source: str = "PIR + Structural proxy + CO2 rate"
        self.last_pir_dropout: bool = False

    def _build_episode_profiles(self, options: Optional[Dict[str, Any]] = None) -> None:
        """Generates deterministic-seeded 24h exogenous profiles for weather, tariff, window & occupancy."""
        n = self.params.horizon_steps + 1
        steps = np.arange(n, dtype=np.float64)
        hours = steps * (self.params.dt_seconds / 3600.0)

        # 1. Diurnal outdoor temperature (European cool/shoulder/mild variation)
        t_mean = float(self.np_random.uniform(9.0, 18.0))
        t_amp = float(self.np_random.uniform(4.0, 6.5))
        t_noise = self.np_random.normal(0.0, 0.25, size=n)
        self._t_out_profile = t_mean - t_amp * np.cos(2.0 * math.pi * (hours - 3.0) / 24.0) + t_noise

        # 2. Solar gain peaking on west facade in early afternoon (12:00-18:00)
        solar_peak = float(self.np_random.uniform(110.0, 220.0))
        solar_wave = np.maximum(0.0, np.sin(math.pi * (hours - 7.0) / 13.0))
        self._solar_profile_w = solar_peak * (solar_wave ** 1.5)

        # 3. Time-of-Use electricity tariff (EUR/kWh): Off-peak 0.15, Mid 0.25, Peak 0.45
        tariff = np.full(n, 0.15, dtype=np.float64)
        tariff[(hours >= 7.0) & (hours < 13.0)] = 0.25
        tariff[(hours >= 13.0) & (hours < 19.0)] = 0.45
        tariff[(hours >= 19.0) & (hours < 22.0)] = 0.25
        self._tariff_profile = tariff

        # 4. True occupant schedules (overlapping midday/afternoon -> conflict under peak tariff)
        a_start = int(self.np_random.integers(30, 35))   # ~07:30 - 08:30
        a_end = int(self.np_random.integers(66, 72))     # ~16:30 - 18:00
        b_start = int(self.np_random.integers(38, 43))   # ~09:30 - 10:30
        b_end = int(self.np_random.integers(72, 78))     # ~18:00 - 19:30

        occ_a = np.zeros(n, dtype=np.int32)
        occ_b = np.zeros(n, dtype=np.int32)
        occ_a[a_start:a_end] = 1
        occ_b[b_start:b_end] = 1
        self._occ_a_true_profile = occ_a
        self._occ_b_true_profile = occ_b

        # 5. Window_West opening events (1 morning airing + 1 afternoon opening)
        win = np.zeros(n, dtype=bool)
        m_start = int(self.np_random.integers(32, 38))
        m_len = int(self.np_random.integers(2, 5))
        a_win_start = int(self.np_random.integers(52, 62))
        a_win_len = int(self.np_random.integers(2, 4))
        win[m_start : min(n, m_start + m_len)] = True
        win[a_win_start : min(n, a_win_start + a_win_len)] = True
        self._window_profile = win

        # 6. Contiguous PIR dropout bursts (realistic occupancy sensor failure / stillness)
        pir_drop = np.zeros(n, dtype=bool)
        burst1_start = int(self.np_random.integers(42, 50))
        burst1_len = int(self.np_random.integers(3, 6))
        burst2_start = int(self.np_random.integers(58, 66))
        burst2_len = int(self.np_random.integers(3, 5))
        pir_drop[burst1_start : min(n, burst1_start + burst1_len)] = True
        pir_drop[burst2_start : min(n, burst2_start + burst2_len)] = True
        sporadic = self.np_random.random(n) < 0.05
        self._pir_dropout_profile = pir_drop | sporadic

        if options:
            if "t_out_offset" in options:
                self._t_out_profile += float(options["t_out_offset"])
            if "force_window_steps" in options:
                for idx in options["force_window_steps"]:
                    if 0 <= idx < n:
                        self._window_profile[idx] = True
            if "force_pir_dropout_steps" in options:
                for idx in options["force_pir_dropout_steps"]:
                    if 0 <= idx < n:
                        self._pir_dropout_profile[idx] = True

    def _update_occupancy_belief(self, idx: int) -> None:
        """
        Fuses imperfect PIR, noisy structural-response occupancy proxy, and CO2 rate-of-change
        into per-occupant occupancy beliefs in [0, 1] and an epistemic uncertainty score.
        """
        occ_a_true = int(self._occ_a_true_profile[idx])
        occ_b_true = int(self._occ_b_true_profile[idx])
        n_true = occ_a_true + occ_b_true
        pir_dropout = bool(self._pir_dropout_profile[idx])
        self.last_pir_dropout = pir_dropout

        struct_base = 0.08 if n_true == 0 else (0.72 if n_true == 1 else 0.90)
        struct_proxy = float(np.clip(struct_base + self.np_random.normal(0.0, 0.12), 0.0, 1.0))

        dco2 = self.co2_ppm - self.prev_co2_ppm
        co2_rate_signal = float(np.clip(0.5 + dco2 / 140.0, 0.0, 1.0))
        co2_level_signal = float(np.clip((self.co2_ppm - 460.0) / 550.0, 0.0, 1.0))
        co2_proxy = 0.55 * co2_rate_signal + 0.45 * co2_level_signal

        hour = (idx * self.params.dt_seconds) / 3600.0
        prior_a = 0.85 if 7.5 <= hour <= 17.5 else 0.10
        prior_b = 0.85 if 9.5 <= hour <= 19.0 else 0.10

        if not pir_dropout:
            pir_a = float(np.clip(occ_a_true + self.np_random.normal(0.0, 0.08), 0.0, 1.0))
            pir_b = float(np.clip(occ_b_true + self.np_random.normal(0.0, 0.08), 0.0, 1.0))
            belief_a = float(np.clip(0.65 * pir_a + 0.25 * (struct_proxy * prior_a / 0.85) + 0.10 * co2_proxy, 0.0, 1.0))
            belief_b = float(np.clip(0.65 * pir_b + 0.25 * (struct_proxy * prior_b / 0.85) + 0.10 * co2_proxy, 0.0, 1.0))
            channel_disagreement = abs(max(pir_a, pir_b) - struct_proxy)
            uncertainty = float(np.clip(0.08 + 0.25 * channel_disagreement, 0.05, 0.45))
            source = "PIR + Structural proxy + CO2 rate"
        else:
            zone_est = float(np.clip(0.62 * struct_proxy + 0.38 * co2_proxy, 0.0, 1.0))
            belief_a = float(np.clip(zone_est * (0.25 + 0.75 * prior_a) + self.np_random.normal(0.0, 0.04), 0.0, 1.0))
            belief_b = float(np.clip(zone_est * (0.25 + 0.75 * prior_b) + self.np_random.normal(0.0, 0.04), 0.0, 1.0))
            uncertainty = float(np.clip(0.45 + 0.40 * zone_est + 0.15 * abs(struct_proxy - co2_proxy), 0.40, 0.95))
            source = "Structural proxy + CO2 rate (PIR dropout)"

        self.occ_belief_a = belief_a
        self.occ_belief_b = belief_b
        self.sensor_uncertainty = uncertainty
        self.last_occ_source = source

    @property
    def occupancy_belief(self) -> float:
        """Aggregate zone occupancy belief in [0, 1] fed into Brick/SHACL."""
        return float(np.clip(max(self.occ_belief_a, self.occ_belief_b), 0.0, 1.0))

    def get_zone_state(self) -> ZoneState:
        """Returns the current ZoneState snapshot for KGShield evaluation."""
        return ZoneState(
            t_zone_c=float(self.t_zone_c),
            co2_ppm=float(self.co2_ppm),
            window_open=bool(self.window_open),
            occupancy_belief=self.occupancy_belief,
        )

    def get_action_mask(self) -> np.ndarray:
        """Returns the bit-exact fast SHACL boolean mask for the current state."""
        return self.shield.fast_action_mask(self.get_zone_state())

    def current_timestamp_str(self, idx: Optional[int] = None) -> str:
        """Formats current 15-minute step index as HH:MM."""
        s = self.step_idx if idx is None else idx
        total_minutes = (s * int(self.params.dt_seconds // 60)) % (24 * 60)
        return f"{total_minutes // 60:02d}:{total_minutes % 60:02d}"

    def _get_obs(self) -> np.ndarray:
        """Builds the 10-dim normalized float32 observation vector."""
        idx = min(self.step_idx, self.params.horizon_steps)
        t_out = float(self._t_out_profile[idx])
        tariff = float(self._tariff_profile[idx])
        angle = 2.0 * math.pi * (idx % self.params.horizon_steps) / float(self.params.horizon_steps)

        obs = np.array(
            [
                (self.t_zone_c - 22.0) / 10.0,
                (t_out - 15.0) / 15.0,
                (self.co2_ppm - 420.0) / 1600.0,
                1.0 if self.window_open else 0.0,
                self.occ_belief_a,
                self.occ_belief_b,
                self.sensor_uncertainty,
                tariff / 0.45,
                math.sin(angle),
                math.cos(angle),
            ],
            dtype=np.float32,
        )
        return obs

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        self._build_episode_profiles(options=options)

        self.step_idx = 0
        self.t_zone_c = float(self.np_random.uniform(19.5, 22.5))
        self.co2_ppm = float(self.np_random.uniform(430.0, 520.0))
        self.prev_co2_ppm = self.co2_ppm
        self.window_open = bool(self._window_profile[0])

        if options:
            if "init_t_zone_c" in options:
                self.t_zone_c = float(options["init_t_zone_c"])
            if "init_co2_ppm" in options:
                self.co2_ppm = float(options["init_co2_ppm"])
                self.prev_co2_ppm = self.co2_ppm

        self._update_occupancy_belief(0)
        obs = self._get_obs()
        info = {
            "timestamp": self.current_timestamp_str(0),
            "t_zone_c": self.t_zone_c,
            "t_out_c": float(self._t_out_profile[0]),
            "co2_ppm": self.co2_ppm,
            "window_open": self.window_open,
            "occ_belief_a": self.occ_belief_a,
            "occ_belief_b": self.occ_belief_b,
            "occupancy_belief": self.occupancy_belief,
            "sensor_uncertainty": self.sensor_uncertainty,
            "occupancy_source": self.last_occ_source,
            "pir_dropout": self.last_pir_dropout,
            "tariff_eur_kwh": float(self._tariff_profile[0]),
            "action_mask": self.get_action_mask(),
        }
        return obs, info

    def _compute_hvac_power_kw(self, action_id: int, t_zone_c: float, t_out_c: float) -> float:
        """Computes electrical HVAC power (fan + heat pump/chiller coil) in kW."""
        spec = ACTIONS[action_id]
        p = self.params

        # Fan affinity law (cubic scaling with inlet velocity)
        p_fan_kw = p.fan_power_max_kw * ((spec.v_in / p.v_ref_max_mps) ** 3)

        # Supply mass flow & mixed-air inlet temperature entering coil
        v_dot_s = spec.v_in * p.inlet_area_m2
        m_dot_s = p.rho_air * v_dot_s
        t_supply_c = spec.t_in_k - 273.15
        t_mix_c = p.outdoor_air_fraction * t_out_c + (1.0 - p.outdoor_air_fraction) * t_zone_c

        if spec.temp_mode == "Neutral":
            q_coil_w = p.neutral_coil_factor * m_dot_s * p.cp_air * abs(t_supply_c - t_mix_c)
        else:
            q_coil_w = m_dot_s * p.cp_air * abs(t_supply_c - t_mix_c)

        p_coil_kw = (q_coil_w / 1000.0) / p.hvac_cop
        return float(p_fan_kw + p_coil_kw)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        action_id = int(action)
        if not (0 <= action_id < NUM_ACTIONS):
            raise ValueError(f"Action {action_id} out of range [0, {NUM_ACTIONS - 1}].")

        p = self.params
        idx = self.step_idx
        spec = ACTIONS[action_id]

        # Pre-step state & SHACL compliance check (evaluated before applying action)
        pre_state = self.get_zone_state()
        pre_mask = self.shield.fast_action_mask(pre_state)
        shacl_violated = not bool(pre_mask[action_id])

        t_out_c = float(self._t_out_profile[idx])
        solar_w = float(self._solar_profile_w[idx])
        tariff = float(self._tariff_profile[idx])
        occ_a_true = int(self._occ_a_true_profile[idx])
        occ_b_true = int(self._occ_b_true_profile[idx])
        n_true = occ_a_true + occ_b_true

        # 1. Exact exponential integration of RC thermal balance over dt = 900s
        g_inf = p.g_inf_window_open_w_per_k if self.window_open else p.g_inf_closed_w_per_k
        g_env_tot = p.g_envelope_w_per_k + g_inf

        v_dot_s = spec.v_in * p.inlet_area_m2
        g_supply = p.rho_air * v_dot_s * p.cp_air
        t_supply_c = spec.t_in_k - 273.15
        q_int_w = p.q_internal_base_w + n_true * p.q_per_occupant_w + solar_w

        g_total = g_env_tot + g_supply
        t_eq = (g_env_tot * t_out_c + g_supply * t_supply_c + q_int_w) / g_total
        decay_t = math.exp(-(g_total / p.c_zone_j_per_k) * p.dt_seconds)
        t_next_c = t_eq + (self.t_zone_c - t_eq) * decay_t

        # 2. Exact exponential integration of CO2 mass balance over dt = 900s
        v_inf = p.v_inf_window_open_m3_per_s if self.window_open else p.v_inf_closed_m3_per_s
        v_dot_fresh = p.outdoor_air_fraction * v_dot_s + v_inf
        co2_eq = p.co2_outdoor_ppm + (n_true * p.co2_gen_per_occ_ppm_m3_s) / v_dot_fresh
        decay_co2 = math.exp(-(v_dot_fresh / p.volume_m3) * p.dt_seconds)
        co2_next_ppm = co2_eq + (self.co2_ppm - co2_eq) * decay_co2

        # 3. Electrical energy consumption over the 15-minute step
        power_kw = self._compute_hvac_power_kw(action_id, self.t_zone_c, t_out_c)
        dt_hours = p.dt_seconds / 3600.0
        energy_kwh = power_kw * dt_hours
        energy_cost_eur = energy_kwh * tariff

        # 4. Multi-objective reward: thermal discomfort, IAQ (>900 ppm), energy cost, fairness
        discomfort_a = max(0.0, abs(t_next_c - p.occ_a_target_c) - p.occ_a_band_c) if occ_a_true else 0.0
        discomfort_b = max(0.0, abs(t_next_c - p.occ_b_target_c) - p.occ_b_band_c) if occ_b_true else 0.0

        thermal_penalty = 0.9 * discomfort_a + 1.3 * discomfort_b
        fairness_penalty = abs(discomfort_a - discomfort_b) if (occ_a_true and occ_b_true) else 0.0

        iaq_excess = max(0.0, co2_next_ppm - 900.0) / 300.0
        iaq_weight = 1.0 if n_true > 0 else 0.15
        iaq_penalty = iaq_weight * iaq_excess

        # Calibrated marginal cost weight so unnecessary high-flow/conditioning is penalized
        energy_weight = 26.0 if occ_a_true else 18.0
        energy_penalty = energy_weight * energy_cost_eur

        reward = float(-(1.15 * thermal_penalty + 1.35 * iaq_penalty + energy_penalty + 0.65 * fairness_penalty))

        active_errors = []
        if occ_a_true:
            active_errors.append(abs(t_next_c - p.occ_a_target_c))
        if occ_b_true:
            active_errors.append(abs(t_next_c - p.occ_b_target_c))
        mean_comfort_error_c = float(np.mean(active_errors)) if active_errors else 0.0

        # Advance state to t + 1
        self.prev_co2_ppm = self.co2_ppm
        self.t_zone_c = float(t_next_c)
        self.co2_ppm = float(co2_next_ppm)
        self.step_idx += 1
        terminated = self.step_idx >= p.horizon_steps
        truncated = False

        next_idx = min(self.step_idx, p.horizon_steps)
        self.window_open = bool(self._window_profile[next_idx])
        self._update_occupancy_belief(next_idx)

        obs = self._get_obs()
        info: Dict[str, Any] = {
            "timestamp": self.current_timestamp_str(idx),
            "next_timestamp": self.current_timestamp_str(next_idx),
            "action_id": action_id,
            "pre_step_state": pre_state,
            "pre_step_mask": pre_mask,
            "shacl_violated": shacl_violated,
            "t_zone_c": self.t_zone_c,
            "t_out_c": float(self._t_out_profile[next_idx]),
            "co2_ppm": self.co2_ppm,
            "co2_gt_1000": bool(self.co2_ppm > 1000.0),
            "window_open": self.window_open,
            "occ_a_true": occ_a_true,
            "occ_b_true": occ_b_true,
            "occ_belief_a": self.occ_belief_a,
            "occ_belief_b": self.occ_belief_b,
            "occupancy_belief": self.occupancy_belief,
            "sensor_uncertainty": self.sensor_uncertainty,
            "occupancy_source": self.last_occ_source,
            "pir_dropout": self.last_pir_dropout,
            "tariff_eur_kwh": tariff,
            "power_kw": power_kw,
            "energy_kwh": energy_kwh,
            "energy_cost_eur": energy_cost_eur,
            "discomfort_a_c": discomfort_a,
            "discomfort_b_c": discomfort_b,
            "mean_comfort_error_c": mean_comfort_error_c,
            "reward_components": {
                "thermal_penalty": float(thermal_penalty),
                "iaq_penalty": float(iaq_penalty),
                "energy_penalty": float(energy_penalty),
                "fairness_penalty": float(fairness_penalty),
            },
            "action_mask": self.get_action_mask(),
        }
        return obs, reward, terminated, truncated, info