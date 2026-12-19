"""
Neuro-Symbolic Knowledge Graph & W3C SHACL Action-Masking Shield.

Provides a dual-mode verification engine over a Brick v1.3 / BOT RDF graph:
1. Fast Mask (`fast_action_mask`): Zero-overhead bit-exact boolean mask used inside
   the RL training loop for fast CPU RL training.
2. Full SHACL Validation (`validate_with_pyshacl`) & Semantic Trace (`query_sparql_trace`):
   Live-synced RDF graph validated via `pyshacl.validate()` and queried with SPARQL
   for evaluation, explainable proposal generation, and CI equivalence testing.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pyshacl import validate as pyshacl_validate
from rdflib import Graph, Literal, Namespace, RDF, XSD
from rdflib.namespace import SH

BRICK = Namespace("https://brickschema.org/schema/Brick#")
BOT = Namespace("https://w3id.org/bot#")
SYS = Namespace("https://saeidbahrami.com/ontology/sys#")

# Formal rule thresholds (single source of truth matching safety_constraints.ttl)
CO2_VENT_FLOOR_PPM: float = 1000.0
OCC_BELIEF_THRESHOLD: float = 0.3
TEMP_LOW_ENVELOPE_C: float = 18.0
TEMP_HIGH_ENVELOPE_C: float = 26.0

RULE_WINDOW_URI: str = "sys:WindowEnergyInterlockShape"
RULE_IAQ_URI: str = "sys:IAQVentilationFloorShape"
RULE_THERMAL_URI: str = "sys:ThermalSafetyEnvelopeShape"

SAFE_FALLBACK_ACTION_ID: int = 4  # Med (1.5 m/s) + Neutral (294.65 K)


@dataclass(frozen=True)
class ActionSpec:
    """Discrete thermal-ventilation control action aligned with AI-CFDLab (app.py) bounds."""

    id: int
    label: str
    flow_level: str  # "Low", "Med", "High"
    temp_mode: str   # "Cool", "Neutral", "Heat"
    v_in: float      # m/s in [0.5, 3.0]
    t_in_k: float    # K in [288.15, 303.15]


ACTIONS: Tuple[ActionSpec, ...] = (
    ActionSpec(0, "Low Vent (0.5 m/s) + Cool (17.0°C)", "Low", "Cool", 0.5, 290.15),
    ActionSpec(1, "Low Vent (0.5 m/s) + Neutral (21.5°C)", "Low", "Neutral", 0.5, 294.65),
    ActionSpec(2, "Low Vent (0.5 m/s) + Heat (28.0°C)", "Low", "Heat", 0.5, 301.15),
    ActionSpec(3, "Med Vent (1.5 m/s) + Cool (17.0°C)", "Med", "Cool", 1.5, 290.15),
    ActionSpec(4, "Med Vent (1.5 m/s) + Neutral (21.5°C)", "Med", "Neutral", 1.5, 294.65),
    ActionSpec(5, "Med Vent (1.5 m/s) + Heat (28.0°C)", "Med", "Heat", 1.5, 301.15),
    ActionSpec(6, "High Vent (2.8 m/s) + Cool (17.0°C)", "High", "Cool", 2.8, 290.15),
    ActionSpec(7, "High Vent (2.8 m/s) + Neutral (21.5°C)", "High", "Neutral", 2.8, 294.65),
    ActionSpec(8, "High Vent (2.8 m/s) + Heat (28.0°C)", "High", "Heat", 2.8, 301.15),
)

NUM_ACTIONS: int = len(ACTIONS)


@dataclass(frozen=True)
class ZoneState:
    """Live physical and epistemic state injected into the Brick/BOT knowledge graph."""

    t_zone_c: float
    co2_ppm: float
    window_open: bool
    occupancy_belief: float


@dataclass(frozen=True)
class RuleViolation:
    """Single SHACL violation record for a blocked candidate action."""

    action_id: int
    violated_rule_uri: str
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action_id": self.action_id,
            "violated_rule_uri": self.violated_rule_uri,
            "reason": self.reason,
        }


def _compact_uri(uri: Any) -> str:
    """Converts a full SYS IRI into compact CURIE notation (e.g., sys:ShapeName)."""
    uri_str = str(uri)
    sys_ns = str(SYS)
    if uri_str.startswith(sys_ns):
        return f"sys:{uri_str[len(sys_ns):]}"
    return uri_str


class KGShield:
    """
    Dual-mode Brick/BOT Knowledge Graph & W3C SHACL action-masking shield.

    Guarantees non-empty valid action sets (at minimum id=4: Med+Neutral) and
    bit-exact equivalence between `fast_action_mask` and `validate_with_pyshacl`.
    """

    def __init__(
        self,
        kg_path: Optional[Path] = None,
        shapes_path: Optional[Path] = None,
    ) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        self.kg_path = Path(kg_path) if kg_path else repo_root / "ontology" / "building_kg.ttl"
        self.shapes_path = (
            Path(shapes_path) if shapes_path else repo_root / "ontology" / "safety_constraints.ttl"
        )

        self.base_graph = self._load_turtle_utf8(self.kg_path)
        self.shacl_graph = self._load_turtle_utf8(self.shapes_path)

        # Pre-build reusable candidate action triples so live graph sync is lightweight
        self._candidate_triples: List[Tuple[Any, Any, Any]] = []
        for spec in ACTIONS:
            node = SYS[f"CandidateAction_{spec.id}"]
            self._candidate_triples.extend(
                [
                    (node, RDF.type, SYS.CandidateAction),
                    (node, SYS.actionId, Literal(spec.id, datatype=XSD.integer)),
                    (node, SYS.flowLevel, Literal(spec.flow_level)),
                    (node, SYS.tempMode, Literal(spec.temp_mode)),
                    (node, SYS.inletVelocity, Literal(spec.v_in, datatype=XSD.double)),
                    (node, SYS.inletTempK, Literal(spec.t_in_k, datatype=XSD.double)),
                    (node, SYS.targetsZone, SYS.Zone_3p2m),
                ]
            )

    @staticmethod
    def _load_turtle_utf8(path: Path) -> Graph:
        """Loads a Turtle RDF file explicitly using UTF-8 (Windows-safe)."""
        if not path.exists():
            raise FileNotFoundError(f"Ontology/SHACL file not found: {path}")
        g = Graph()
        g.parse(data=path.read_text(encoding="utf-8-sig"), format="turtle")
        return g

    def fast_violations(self, state: ZoneState) -> List[RuleViolation]:
        """Evaluates the 3 formal SHACL rules in pure Python (bit-exact mirror)."""
        violations: List[RuleViolation] = []
        t_c = float(state.t_zone_c)
        co2 = float(state.co2_ppm)
        win_open = bool(state.window_open)
        occ = float(state.occupancy_belief)

        for spec in ACTIONS:
            # Rule (a): WindowEnergyInterlockShape
            if win_open and spec.flow_level == "High" and spec.temp_mode in ("Heat", "Cool"):
                violations.append(
                    RuleViolation(
                        action_id=spec.id,
                        violated_rule_uri=RULE_WINDOW_URI,
                        reason="sys:Window_West is Open -> high-flow heating/cooling action blocked.",
                    )
                )

            # Rule (b): IAQVentilationFloorShape
            if co2 > CO2_VENT_FLOOR_PPM and occ > OCC_BELIEF_THRESHOLD and spec.flow_level == "Low":
                violations.append(
                    RuleViolation(
                        action_id=spec.id,
                        violated_rule_uri=RULE_IAQ_URI,
                        reason="Zone CO2 > 1000 ppm with occupancy_belief > 0.3 -> low-flow ventilation (0.5 m/s) blocked.",
                    )
                )

            # Rule (c): ThermalSafetyEnvelopeShape
            if t_c < TEMP_LOW_ENVELOPE_C and spec.temp_mode == "Cool":
                violations.append(
                    RuleViolation(
                        action_id=spec.id,
                        violated_rule_uri=RULE_THERMAL_URI,
                        reason="Zone temperature < 18.0 degC -> cooling action blocked.",
                    )
                )
            if t_c > TEMP_HIGH_ENVELOPE_C and spec.temp_mode == "Heat":
                violations.append(
                    RuleViolation(
                        action_id=spec.id,
                        violated_rule_uri=RULE_THERMAL_URI,
                        reason="Zone temperature > 26.0 degC -> heating action blocked.",
                    )
                )

        violations.sort(key=lambda v: (v.action_id, v.violated_rule_uri, v.reason))
        return violations

    def fast_action_mask(self, state: ZoneState) -> np.ndarray:
        """
        Returns a boolean mask of shape (9,) where True indicates a SHACL-valid action.
        Mathematically guaranteed to leave at least `id=4` (Med+Neutral) valid.
        """
        mask = np.ones(NUM_ACTIONS, dtype=bool)
        for v in self.fast_violations(state):
            mask[v.action_id] = False

        # Defensive invariant check: fallback action must never be blocked
        if not mask[SAFE_FALLBACK_ACTION_ID]:
            raise RuntimeError("Invariant violated: safe fallback action id=4 was masked.")
        return mask

    def build_live_graph(self, state: ZoneState, include_candidates: bool = True) -> Graph:
        """
        Clones the base Brick/BOT graph in memory and injects live sensor readings,
        window state, occupancy belief, and (optionally) all 9 candidate action nodes.
        """
        live_graph = Graph()
        for prefix, ns in self.base_graph.namespaces():
            live_graph.bind(prefix, ns)
        for triple in self.base_graph:
            live_graph.add(triple)

        # Synchronize live state triples
        live_graph.set((SYS.Sensor_Temp_01, SYS.hasValue, Literal(float(state.t_zone_c), datatype=XSD.double)))
        live_graph.set((SYS.Sensor_CO2_01, SYS.hasValue, Literal(float(state.co2_ppm), datatype=XSD.double)))
        live_graph.set((SYS.Window_West, SYS.isOpen, Literal(bool(state.window_open), datatype=XSD.boolean)))
        live_graph.set(
            (SYS.Sensor_StructOcc_01, SYS.occupancyBelief, Literal(float(state.occupancy_belief), datatype=XSD.double))
        )

        if include_candidates:
            for triple in self._candidate_triples:
                live_graph.add(triple)

        return live_graph

    def validate_with_pyshacl(self, state: ZoneState) -> Tuple[np.ndarray, List[RuleViolation]]:
        """
        Executes real W3C SHACL validation via `pyshacl.validate()` over all 9 candidate
        actions in a single pass against the live-synced Brick/BOT knowledge graph.

        Returns:
            (mask, violations): Boolean mask of shape (9,) and sorted list of RuleViolations.
        """
        live_graph = self.build_live_graph(state, include_candidates=True)
        _, results_graph, _ = pyshacl_validate(
            data_graph=live_graph,
            shacl_graph=self.shacl_graph,
            inference="none",
            abort_on_first=False,
            allow_infos=False,
            allow_warnings=False,
            meta_shacl=False,
            advanced=True,
            inplace=False,
        )

        mask = np.ones(NUM_ACTIONS, dtype=bool)
        violations: List[RuleViolation] = []

        for result_node in results_graph.subjects(RDF.type, SH.ValidationResult):
            focus_node = results_graph.value(result_node, SH.focusNode)
            source_shape = results_graph.value(result_node, SH.sourceShape)
            message = results_graph.value(result_node, SH.resultMessage)

            if focus_node is None:
                continue
            action_id_lit = live_graph.value(focus_node, SYS.actionId)
            if action_id_lit is None:
                continue

            action_id = int(action_id_lit)
            mask[action_id] = False
            violations.append(
                RuleViolation(
                    action_id=action_id,
                    violated_rule_uri=_compact_uri(source_shape),
                    reason=str(message) if message is not None else "SHACL constraint violated.",
                )
            )

        violations.sort(key=lambda v: (v.action_id, v.violated_rule_uri, v.reason))
        if not mask[SAFE_FALLBACK_ACTION_ID]:
            raise RuntimeError("SHACL invariant violated: safe fallback action id=4 was blocked.")
        return mask, violations

    def query_sparql_trace(self, state: ZoneState) -> List[str]:
        """
        Executes SPARQL queries over the live-synced Brick/BOT graph to produce
        traceable semantic paths linking sensors, window state, equipment, and zone.
        """
        live_graph = self.build_live_graph(state, include_candidates=False)
        traces: List[str] = []

        q_equipment = """
        PREFIX brick: <https://brickschema.org/schema/Brick#>
        SELECT ?equip ?zone
        WHERE {
            ?equip brick:feeds ?zone .
        }
        ORDER BY ?equip
        """
        for row in live_graph.query(q_equipment):
            traces.append(f"{_compact_uri(row.equip)} --brick:feeds--> {_compact_uri(row.zone)}")

        q_window = """
        PREFIX brick: <https://brickschema.org/schema/Brick#>
        PREFIX sys:   <https://saeidbahrami.com/ontology/sys#>
        SELECT ?win ?zone ?isOpen
        WHERE {
            ?win a brick:Window ;
                 brick:isPartOf ?zone ;
                 sys:isOpen ?isOpen .
        }
        ORDER BY ?win
        """
        for row in live_graph.query(q_window):
            win_status = "Open" if bool(row.isOpen) else "Closed"
            traces.append(
                f"{_compact_uri(row.win)} --brick:isPartOf--> {_compact_uri(row.zone)} ({win_status})"
            )

        q_sensors = """
        PREFIX brick: <https://brickschema.org/schema/Brick#>
        PREFIX sys:   <https://saeidbahrami.com/ontology/sys#>
        SELECT ?sensor ?zone ?val ?unit ?occ
        WHERE {
            ?sensor brick:isPointOf ?zone .
            OPTIONAL { ?sensor sys:hasValue ?val . }
            OPTIONAL { ?sensor sys:unit ?unit . }
            OPTIONAL { ?sensor sys:occupancyBelief ?occ . }
        }
        ORDER BY ?sensor
        """
        for row in live_graph.query(q_sensors):
            s_uri = _compact_uri(row.sensor)
            z_uri = _compact_uri(row.zone)
            if row.val is not None:
                unit_str = str(row.unit) if row.unit is not None else ""
                val_num = float(row.val)
                if unit_str == "ppm":
                    traces.append(f"{s_uri} -> {z_uri} ({val_num:.0f} ppm)")
                elif unit_str == "degC":
                    traces.append(f"{s_uri} -> {z_uri} ({val_num:.1f}°C)")
                else:
                    traces.append(f"{s_uri} -> {z_uri} ({val_num:.2f} {unit_str})".strip())
            elif row.occ is not None:
                traces.append(f"{s_uri} -> {z_uri} (occ_belief={float(row.occ):.2f})")

        return traces

    def audit_decision(
        self,
        state: ZoneState,
        chosen_action_id: int,
        use_pyshacl: bool = True,
    ) -> Dict[str, Any]:
        """
        Produces the `neuro_symbolic_audit` JSON block for control proposals.
        """
        if not (0 <= chosen_action_id < NUM_ACTIONS):
            raise ValueError(f"Invalid action_id={chosen_action_id}; expected 0..{NUM_ACTIONS - 1}.")

        if use_pyshacl:
            mask, violations = self.validate_with_pyshacl(state)
        else:
            mask = self.fast_action_mask(state)
            violations = self.fast_violations(state)

        sparql_trace = self.query_sparql_trace(state)
        return {
            "shacl_compliant": bool(mask[chosen_action_id]),
            "masked_actions": [v.to_dict() for v in violations],
            "sparql_trace": sparql_trace,
        }