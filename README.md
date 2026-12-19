<div align="center">

# NeuroSymbolic-Constrained-RL

### Pure-PyTorch Action-Masked PPO with Semantic Knowledge Graphs and W3C SHACL for Safe, Sustainable Energy-System Control

[![Linked FNO-2D Lab](https://img.shields.io/badge/Linked_Surrogate-AI--CFDLab-0055ff?style=for-the-badge&logo=googlechrome&logoColor=white)](https://saeidbahrami.com/AI-CFDLab)
[![SciML Core Repo](https://img.shields.io/badge/Companion_Repo-SciML--Thermo--Fluid-1f2937?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Saeid-Bahrami/SciML-Thermo-Fluid)
[![FastAPI FNO API](https://img.shields.io/badge/FNO--2D_API-HVAC__Surrogate__Project-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://github.com/Saeid-Bahrami/HVAC_Surrogate_Project)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)

[![Neuro-Symbolic Verification CI](https://github.com/Saeid-Bahrami/NeuroSymbolic-Constrained-RL/actions/workflows/verify.yml/badge.svg)](https://github.com/Saeid-Bahrami/NeuroSymbolic-Constrained-RL/actions/workflows/verify.yml)

*Developed by: <br /> **Saeid Bahrami Eynolghasi** , Scientific Machine Learning, Computational Physics & AI for Sustainable Energy Systems*

</div>

---

## Overview

Safe online exploration under partial observability remains a central bottleneck when applying reinforcement learning (RL) to physical energy systems. Standard unconstrained agents violate operational and safety rules thousands of times during training, and their black-box policies offer no formal audit trail.

This repository implements a reproducible neuro-symbolic constrained RL testbed in pure PyTorch (Action-Masked PPO) paired with a Brick v1.3 / BOT RDF knowledge graph (rdflib) and W3C SHACL action-masking rules (pyshacl). As a benchmark problem for sustainable energy management and the green transition, the controller optimizes electrical energy use, thermal comfort, and indoor air quality (CO₂) under imperfect occupancy sensing and competing occupant preferences.

The simulated 3.2 m × 3.2 m × 3.0 m (30.72 m³) thermal enclosure matches the geometry and inlet operating envelope (0.5–3.0 m/s, 288.15–303.15 K) of the 2D Fourier Neural Operator surrogate in [AI-CFDLab](https://saeidbahrami.com/AI-CFDLab) and [HVAC_Surrogate_Project](https://github.com/Saeid-Bahrami/HVAC_Surrogate_Project). An offline adapter (`src/fno_bridge.py`) maps each discrete control command to the normalized `(1, 2, 64, 64)` input tensor used by that FNO-2D model.

              
              +-----------------------------------+      +----------------------------------------+
              |  24h RC + CO2 Env (Gymnasium)     | ---> |  Brick/BOT Graph + W3C SHACL Shield    |
              |  (Thermal, IAQ, Partial Sensing)  |      |  (rdflib / pyshacl / SPARQL Trace)     |
              +-----------------------------------+      +----------------------------------------+
                  ^                                            |
                  | Applied Control Action                     | Binary Action Mask
                  |                                            v
              +-----------------------------------+      +----------------------------------------+
              |  Domain Critics & Proposal JSON   | <--- |  Pure-PyTorch Action-Masked PPO        |
              |  (Thermal/IAQ/Energy + Override)  |      |  (Invalid Logits Masked with -1e8)     |
              +-----------------------------------+      +----------------------------------------+


---

## 1. Thermal-Energy Dynamics and Partial Observability

Each episode covers a 24-hour horizon ($T = 96$ steps, $\Delta t = 900\thinspace\text{s}$) for zone `sys:Zone_3p2m` coupled with an air handling unit (`sys:AHU_01`) and an operable west window (`sys:Window_West`).

### Governing Equations

Both first-order balance ODEs are integrated analytically over each 15-minute interval (exact exponential Euler) so state updates remain unconditionally stable and free of `NaN` values across window-opening and high-flow transitions:

$$C_z \frac{dT_z}{dt} = G_{\text{env}}(w_t)\bigl(T_{\text{out}}(t) - T_z\bigr) + \dot{m}_s(a_t) c_p \bigl(T_s(a_t) - T_z\bigr) + \dot{Q}_{\text{int}}(n_t, t)$$

$$V_z \frac{dC_{\text{CO}_2}}{dt} = \dot{V}_{\text{fresh}}(a_t, w_t)\bigl(C_{\text{out}} - C_{\text{CO}_2}\bigr) + n_t \, G_{\text{CO}_2}$$

* **Partial Observability and Indirect Sensing:** True occupancy $n_t \in \{0, 1, 2\}$ is hidden from the policy. The primary PIR sensor experiences contiguous dropout bursts and measurement noise. During dropouts, belief estimation fuses a noisy indirect structural-response proxy (`sys:Sensor_StructOcc_01`) with indoor CO₂ dynamics to estimate per-occupant beliefs (`occ_belief_A`, `occ_belief_B` $\in [0, 1]$) and scalar `sensor_uncertainty`.
* **Competing Objectives and Fairness:** Occupant A (`sys:Occupant_A`, energy-sensitive) prefers 21.0°C ± 1.0°C, while Occupant B (`sys:Occupant_B`, comfort-sensitive) prefers 23.5°C ± 1.0°C. Because the two bands are disjoint, overlapping occupancy creates a multi-objective trade-off penalized explicitly through an inequity term $\vert{}D_A - D_B\vert{}$:

$$r_t = -\Bigl(1.15\,\mathcal{D}_{\text{th}}(T_{z,t+1}) + 1.35\,\mathcal{P}_{\text{IAQ}}(C_{\text{CO}_2,t+1}) + w_{\text{en}}\,E_t\,\tau_t + 0.65\,\bigl\vert{}D_A - D_B\bigr\vert{}\Bigr)$$

* **Discrete Action Space (`Discrete(9)`):** Cartesian product of three supply velocities $\{0.5, 1.5, 2.8\}\thinspace\text{m/s}$ and three supply temperatures $\{290.15, 294.65, 301.15\}\thinspace\text{K}$. All nine commands lie inside the `SimulationRequest` bounds of `HVAC_Surrogate_Project/app.py`.

---

## 2. Semantic Knowledge Graph and W3C SHACL Action Shield

`ontology/building_kg.ttl` encodes zone topology, equipment, sensors, and occupant profiles using Brick v1.3 (`brick:`), BOT (`bot:`), and a local namespace (`sys:`). `ontology/safety_constraints.ttl` defines three formal W3C SHACL-SPARQL shapes evaluated against live sensor triples:

| SHACL Shape URI | Domain Condition | Blocked Action IDs |
| :--- | :--- | :--- |
| `sys:WindowEnergyInterlockShape` | Window_West is open | High + Cool (6), High + Heat (8) |
| `sys:IAQVentilationFloorShape` | CO₂ > 1000 ppm and occupancy belief > 0.3 | Low flow, 0.5 m/s (0, 1, 2) |
| `sys:ThermalSafetyEnvelopeShape` | T_zone < 18.0°C (Cool) or > 26.0°C (Heat) | Cool (0, 3, 6) or Heat (2, 5, 8) |

Even under simultaneous worst-case extremes across all three shapes, medium neutral ventilation (`id=4: 1.5 m/s, 294.65 K`) and high neutral ventilation (`id=7: 2.8 m/s, 294.65 K`) remain valid, preventing empty action masks.

To preserve fast CPU training without sacrificing formal validation, `KGShield` supports two equivalent execution paths:

1. **Fast mask (`fast_action_mask`):** Evaluates the exact same rule thresholds in Python inside RL rollouts.
2. **Full RDF/SHACL audit (`validate_with_pyshacl` and `query_sparql_trace`):** Syncs live sensor states into an in-memory `rdflib.Graph`, checks all nine candidate actions in a single `pyshacl.validate()` call, and returns live SPARQL sensor-to-equipment traces. Bit-exact equivalence between both paths is tested over 100 random states in CI.

---

## 3. Pure-PyTorch Masked PPO and Proposal Engine

* **Action-Masked PPO:** Implemented in pure PyTorch (no Stable-Baselines3) with decoupled two-layer 64-unit `Tanh` actor and critic MLPs, GAE ($\gamma = 0.99$, $\lambda = 0.95$), and linear learning-rate annealing ($5 \times 10^{-4} \to 5 \times 10^{-5}$). An `--algorithm a2c` option provides a single-pass fallback. Logits of SHACL-blocked actions are overwritten with `-1e8` before constructing `torch.distributions.Categorical`, keeping invalid action probabilities at zero throughout exploration and greedy evaluation.
* **Domain Critics and Override Projection:** `ProposalEngine` pairs three domain scorers (`ThermalCritic`, `IAQCritic`, `EnergyCritic`) with the `pyshacl` audit and SPARQL trace to output a validated JSON record (`timestamp`, `zone_uri`, `recommended_action`, `domain_scores`, `occupant_coordination`, `neuro_symbolic_audit`, `epistemic_uncertainty`, `human_override_hook`). If a user requests a SHACL-blocked action, `apply_human_override()` projects it onto the nearest valid action and logs the substitution.

---

## 4. Benchmark Results

All metrics below were measured via `python experiments/run_benchmark.py --seed 42 --episodes 800 --test-episodes 5` on Windows 10 (Python 3.13.4, PyTorch 2.16.0+cpu, NumPy 2.5.5, gymnasium 1.4.0, rdflib 7.6.0, pyshacl 0.40.2) across five held-out test episodes (seeds 1042–1046, 480 steps total). End-to-end runtime was 153.98 s (69.33 s for Unconstrained PPO training and 70.34 s for SHACL-Masked PPO training).

| Method | Online Train SHACL Viols (`76,800` steps) | Test SHACL Viol (%) | Test Viol Steps | Energy (kWh/d) | Cost (EUR/d) | Mean Occupied Comfort Err (°C) | $\text{CO}_2 > 1000\thinspace\text{ppm}$ (h/d) | Mean Episode Reward | Overrides | Traceability |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Rule-Based Thermostat | N/A | 4.58% | 22/480 | 2.349 | 0.534 | 1.118 | 3.15 | -77.79 | 0 | None |
| Unconstrained PPO | 1,264 (1.65%) | 0.00% | 0/480 | 2.707 | 0.649 | 1.161 | 0.00 | -67.19 | 0 | None |
| SHACL-Masked PPO | 0 (0.00%) | 0.00% | 0/480 | 3.259 | 0.721 | 1.052 | 0.00 | -51.20 | 0 | `pyshacl` + `SPARQL` |
| Human-Override Run | N/A | 0.00% | 0/480 | 3.396 | 0.767 | 1.059 | 0.00 | -53.73 | 16 | `pyshacl` + `SPARQL` + Log |

**Held-Out Action Counts (480 steps):**
* `Rule-Based Thermostat`: `{1: 274, 3: 91, 5: 112, 8: 3}`
* `Unconstrained PPO`: `{2: 50, 3: 139, 4: 230, 5: 61}`
* `SHACL-Masked PPO`: `{2: 24, 3: 90, 4: 229, 5: 137}`
* `Human-Override Run`: `{2: 24, 3: 100, 4: 203, 5: 153}`

**Main Findings:**
* **Symbolic Action Pruning Improves Safety and Sample Efficiency:** Pruning infeasible actions with W3C SHACL eliminated all `1,264` online exploration violations (`0/76,800` vs. `1.65%` in Unconstrained PPO) and concentrated policy updates on the feasible manifold, yielding higher held-out episode reward (`-51.20` vs. `-67.19`) and lower occupied comfort error (`1.052°C` vs. `1.161°C`) under identical training budgets.
* **Energy vs. Indoor Air Quality Trade-Off:** The deadband thermostat consumed less electricity (`2.349 kWh/d`) mainly by defaulting to low-flow standby (`id=1`) on `274/480` steps, resulting in `3.15 h/day` above `1000 ppm` CO₂ and `4.58%` hard SHACL violations.
* **Override Safety:** Applying `16` occupant override requests kept hard SHACL violations at `0.00%` and CO₂ exceedance at `0.00 h/day`, with a `0.137 kWh/day` electrical energy increase over autonomous SHACL-Masked PPO.
* **Exported Demo Data:** `experiments/results/demo_scenarios.json` (`18.55 KB`) stores the summary table and four held-out snapshots (window-opening interlock, CO₂ spike during PIR dropout, peak-tariff occupant conflict, and interactive override projection).

<p align="center">
  <img src="experiments/results/benchmark_comparison.png" alt="4-Way Held-Out Benchmark Comparison" width="88%">
</p>
<p align="center">
  <img src="experiments/results/training_and_trajectory.png" alt="Learning Curves and 24h Test Episode Trajectory" width="88%">
</p>

---

## 5. Automated Verification

`.github/workflows/verify.yml` runs on `ubuntu-latest` with CPU-only PyTorch and executes seven tests plus a schema and size check (`< 80 KB`) on `experiments/results/demo_scenarios.json`:

1. `test_brick_kg_valid_rdf`: Parses `building_kg.ttl` and checks required Brick v1.3 / BOT entities and topology edges.
2. `test_shacl_blocks_unsafe_actions`: Verifies real `pyshacl.validate()` enforcement across all three SHACL shapes and live SPARQL trace output.
3. `test_fast_mask_matches_pyshacl`: Checks bit-exact equality of boolean masks and violated rule URIs between `fast_action_mask` and `pyshacl.validate()` over 100 random states.
4. `test_mask_always_non_empty`: Confirms action `id=4` remains valid under simultaneous extreme states.
5. `test_env_physics_bounds_and_determinism`: Checks finiteness, physical bounds, and `seed=42` reproducibility across 96 steps.
6. `test_masked_ppo_zero_violation_and_proposal_schema`: Runs short Masked PPO training and 96-step evaluation asserting zero SHACL violations, valid proposal JSON, and safe projection of blocked human overrides.
7. `test_fno_bridge_sync_with_app_schema`: Checks parameter bounds, `(1, 2, 64, 64)` tensor scaling, and divergence diagnostics against `HVAC_Surrogate_Project/app.py`.

---

## 6. Limitations

* **Lumped Single-Zone Model:** The RL loop uses a well-mixed RC thermal and CO₂ model for fast CPU training. Spatial draft and stratification effects are only connected offline through `src/fno_bridge.py`, not via online CFD or FNO-in-the-loop rollouts.
* **Synthetic Sensing and Occupants:** PIR dropouts, structural occupancy proxy readings, and the two occupant schedules are simulated rather than drawn from physical sensor streams.
* **Centralized Control Policy:** Multi-objective trade-offs are handled by a single masked PPO policy with post-hoc domain critics and a deterministic override hook, rather than decentralized multi-agent negotiation across multiple zones.
* **Discrete Actions and Static Rules:** Control is restricted to nine discrete operating points and three hand-authored SHACL shapes for a single zone.

---

## 7. Quickstart

```bash
# 1. Create virtual environment and install CPU-only PyTorch + dependencies
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate
pip install "torch>=2.6.0,<3.0.0" --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
pip install -r requirements.txt

# 2. Run the verification suite
pytest -v tests/test_neurosymbolic_twin.py

# 3. Reproduce the 4-way benchmark, plots, and demo_scenarios.json
python experiments/run_benchmark.py --seed 42 --episodes 800 --test-episodes 5
```

---

## 8. Repository Layout

```text
NeuroSymbolic-Constrained-RL/
├── .github/
│   └── workflows/
│       └── verify.yml                     # GitHub Actions CI (pytest + JSON audit)
├── ontology/
│   ├── building_kg.ttl                    # Brick v1.3 + BOT topology (3.2m x 3.2m x 3.0m zone)
│   └── safety_constraints.ttl             # 3 W3C SHACL-SPARQL constraints
├── src/
│   ├── __init__.py
│   ├── building_env.py                    # 24h (96x15min) RC + CO₂ Gymnasium env
│   ├── kg_shield.py                       # rdflib + pyshacl + SPARQL trace + fast mask
│   ├── masked_ppo.py                      # Pure-PyTorch Action-Masked PPO, Unconstrained PPO & A2C
│   ├── proposal_engine.py                 # Domain critics, JSON assembler & override projection
│   └── fno_bridge.py                      # Offline schema/tensor bridge for AI-CFDLab app.py
├── experiments/
│   ├── run_benchmark.py                   # Deterministic seed=42 4-way benchmark & plot generator
│   └── results/
│       ├── demo_scenarios.json            # 4 held-out snapshots + benchmark summary (18.55 KB)
│       ├── benchmark_comparison.png       # 4-panel quantitative comparison figure
│       └── training_and_trajectory.png    # Learning curves & 24h test episode trajectory
├── tests/
│   └── test_neurosymbolic_twin.py         # 7 pytest invariants
├── .gitignore
├── requirements.txt
└── README.md
```
