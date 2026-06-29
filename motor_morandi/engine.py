from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Iterable

import numpy as np
import pandas as pd
import openseespy.opensees as ops

from .config import EngineConfig, provenance_records
from .results import FullResult, StageResult
from .sections import InputError
from .quality import benchmark_suite, quality_grade, runtime_metadata, topology_qa

ENGINE_VERSION = "6.0.0"


class AnalysisError(RuntimeError):
    """Raised when the structural analysis cannot be completed or validated."""


class MorandiEngine:
    """
    Advanced 2D analysis engine for the balanced system of Pier 9.

    Internal units:
      force = kN, length = m, stress/modulus = kN/m², mass = kN·s²/m.

    The engine is intentionally auditable: geometry, equivalent sections, load stages,
    cable calibration, equilibrium checks and provenance are returned as tables.
    """

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()
        self.config.validate()
        self._solver_log: list[dict[str, Any]] = []
        self._record_solver_log = False
        self._active_case = ""
        self._warnings: list[str] = [
            "El modelo es 2D y agrega los dos planos transversales de tirantes en un elemento por lado longitudinal.",
            "La fuerza objetivo de 19.1 MN procede del informe Wicke sobre un tirante no reforzado, citado por Rymsza; se usa como referencia de calibración para la Pila 9, no como medición directa de esa pila.",
            "Las vigas Gerber se representan mediante reacciones analíticas aplicadas en nodos con liberación rotacional explícita; no se calcula la deformación del vano suspendido de 36 m.",
            "No se modela todavía el pretensado excéntrico del tablero ni sus pérdidas; el motor se concentra en el estado global solicitado: peso propio, carga viva, fuerzas y rigidez de tirantes.",
        ]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def run(self) -> FullResult:
        """Run the calibrated baseline and the optional professional verification suite."""
        self._record_solver_log = False
        sigma0, calibration = self._calibrate_initial_stress()

        # Only the final production analyses are logged; calibration iterations remain
        # visible in their own table and do not pollute the solver audit trail.
        self._solver_log = []
        self._record_solver_log = True
        self._active_case = "BASE"
        state = self._run_model(sigma0, include_live=True, modal=self.config.modal.enabled)

        geometry = self._geometry_table(state["meta"])
        materials = pd.DataFrame(
            [
                self.config.rc_material.to_record(),
                self.config.pc_material.to_record(),
                {
                    "Material": "Tirante compuesto equivalente",
                    "E (MPa)": self.config.cable.equivalent_E / 1000.0,
                    "G (MPa)": np.nan,
                    "ν": np.nan,
                    "γ (kN/m³)": self.config.cable.gamma_composite,
                    "f'c / resistencia (MPa)": np.nan,
                    "fu (MPa)": self.config.cable.steel_fu_mpa,
                    "Fuente": (
                        "Rymsza (2021), Tabla 1: área y EA del tirante; "
                        "E equivalente = EA/A."
                    ),
                },
            ]
        )
        sections = pd.DataFrame(
            [section.to_record() for section in self.config.sections.values()]
            + [
                {
                    "Elemento": "Tirante físico compuesto",
                    "A rigidez (m²)": self.config.cable.composite_area_per_physical_stay,
                    "A peso (m²)": self.config.cable.composite_area_per_physical_stay,
                    "I (m⁴)": np.nan,
                    "Av (m²)": np.nan,
                    "J (m⁴)": np.nan,
                    "Método equivalente": "Rigidez axial compuesta documentada EA/A.",
                    "Fuente": "Rymsza (2021), Tabla 1.",
                    "Sección constante": "Sí",
                }
            ]
        )

        load_cases: dict[str, StageResult] = {
            "G": state["dead"],
            "G+Q": state["service"],
        }
        envelopes = pd.DataFrame()
        comparison = pd.DataFrame()
        benchmarks = pd.DataFrame()

        if self.config.professional.enabled:
            extra_cases = self._professional_load_cases(sigma0)
            load_cases.update(extra_cases)
            envelopes = self._build_envelopes(load_cases)
            if self.config.professional.run_linear_pdelta_comparison:
                comparison = self._linear_pdelta_comparison(sigma0, state["service"])
            if self.config.professional.run_benchmarks:
                benchmarks = benchmark_suite()

        topology = topology_qa(state["meta"], self.config.sections)
        if benchmarks.empty:
            benchmarks = pd.DataFrame(
                [{"Prueba": "No ejecutada", "Magnitud": "-", "Analítico": np.nan, "OpenSees": np.nan, "Unidad": "-", "Error (%)": np.nan, "Estado": "OMITIDA"}]
            )
        quality = quality_grade(
            equilibrium_error=float(state["service"].summary["Error relativo equilibrio"]),
            max_diagram_mismatch=float(state["service"].summary["Incompatibilidad máxima reconstrucción diagramas"]),
            benchmark_df=benchmarks.loc[benchmarks["Estado"] != "OMITIDA"].copy() if "Estado" in benchmarks else benchmarks,
            topology_df=topology,
            equilibrium_tolerance=self.config.professional.equilibrium_tolerance,
            diagram_tolerance=self.config.professional.diagram_closure_tolerance,
        ) if not (benchmarks["Estado"] == "OMITIDA").all() else pd.DataFrame()

        return FullResult(
            engine_version=ENGINE_VERSION,
            calibrated_initial_stress_kpa=sigma0,
            calibration=calibration,
            geometry=geometry,
            materials=materials,
            sections=sections,
            provenance=pd.DataFrame(provenance_records()),
            dead=state["dead"],
            service=state["service"],
            modal=state["modal"],
            modes=state["modes"],
            warnings=list(dict.fromkeys(self._warnings)),
            model_meta=state["meta"],
            load_cases=load_cases,
            envelopes=envelopes,
            solver_log=pd.DataFrame(self._solver_log),
            load_ledger=pd.DataFrame(state["meta"].get("load_ledger", [])),
            topology_qa=topology,
            benchmarks=benchmarks,
            quality=quality,
            linear_pdelta_comparison=comparison,
            runtime_metadata=runtime_metadata(self.config, ENGINE_VERSION),
        )

    def stiffness_study(
        self, factors: Iterable[float] = (0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00)
    ) -> pd.DataFrame:
        rows: list[dict[str, float]] = []
        for factor in factors:
            if factor <= 0:
                raise InputError("Los factores EA deben ser positivos.")
            cable = replace(self.config.cable, ea_factor=float(factor))
            cfg = replace(self.config, cable=cable, modal=replace(self.config.modal, enabled=False))
            engine = MorandiEngine(cfg)
            result = engine.run()
            rows.append(
                {
                    "Factor EA": factor,
                    "EA por tirante físico (MN)": (
                        cfg.cable.composite_EA_per_physical_stay * factor / 1000.0
                    ),
                    "Tensión inicial calibrada (MPa compuesta)": (
                        result.calibrated_initial_stress_kpa / 1000.0
                    ),
                    "Flecha mínima servicio (mm)": 1000.0
                    * float(result.service.summary["Flecha mínima (m)"]),
                    "|M|max tablero (kN·m)": float(
                        result.service.summary["Momento máximo absoluto (kN·m)"]
                    ),
                    "Fuerza máxima por tirante (kN)": float(
                        result.service.summary["Fuerza máxima por tirante físico (kN)"]
                    ),
                    "Incremento tirante Q (kN)": float(
                        result.service.summary["Incremento máximo de tirante por carga viva (kN)"]
                    ),
                    "Error equilibrio relativo": float(
                        result.service.summary["Error relativo equilibrio"]
                    ),
                }
            )
        return pd.DataFrame(rows)

    def mesh_convergence(
        self, mesh_sizes: Iterable[float] = (4.0, 2.0, 1.0, 0.5)
    ) -> pd.DataFrame:
        rows: list[dict[str, float]] = []
        for mesh in mesh_sizes:
            if mesh <= 0:
                raise InputError("El tamaño de malla debe ser positivo.")
            geometry = replace(self.config.geometry, deck_mesh_max=float(mesh))
            cfg = replace(self.config, geometry=geometry, modal=replace(self.config.modal, enabled=False))
            result = MorandiEngine(cfg).run()
            rows.append(
                {
                    "Malla máxima (m)": mesh,
                    "N.º elementos tablero": int(result.model_meta["n_deck_elements"]),
                    "Flecha mínima (mm)": 1000.0
                    * float(result.service.summary["Flecha mínima (m)"]),
                    "|M|max (kN·m)": float(
                        result.service.summary["Momento máximo absoluto (kN·m)"]
                    ),
                    "Fuerza máxima tirante (kN)": float(
                        result.service.summary["Fuerza máxima por tirante físico (kN)"]
                    ),
                }
            )
        df = pd.DataFrame(rows).sort_values("Malla máxima (m)", ascending=False)
        for column in ("Flecha mínima (mm)", "|M|max (kN·m)", "Fuerza máxima tirante (kN)"):
            reference = float(df.iloc[-1][column])
            denom = max(abs(reference), 1.0e-12)
            df[f"Error {column} vs fina (%)"] = 100.0 * (df[column] - reference).abs() / denom
        return df

    # ------------------------------------------------------------------
    # Professional load cases, envelopes and cross-checks
    # ------------------------------------------------------------------
    def _professional_load_cases(self, initial_stress_kpa: float) -> dict[str, StageResult]:
        cases: dict[str, StageResult] = {}
        pc = self.config.professional
        if pc.run_asymmetric_live_cases:
            cases["G+Q_IZQ"] = self._run_combination_model(
                initial_stress_kpa, "G+Q_IZQ", 1.0, 1.0, "left"
            )
            cases["G+Q_DER"] = self._run_combination_model(
                initial_stress_kpa, "G+Q_DER", 1.0, 1.0, "right"
            )
        if pc.run_ultimate_combination:
            name = f"COMB_{pc.dead_factor_uls:.2f}G+{pc.live_factor_uls:.2f}Q"
            cases[name] = self._run_combination_model(
                initial_stress_kpa, name, pc.dead_factor_uls, pc.live_factor_uls, "full"
            )
        return cases

    def _run_combination_model(
        self,
        initial_stress_kpa: float,
        name: str,
        dead_factor: float,
        live_factor: float,
        live_region: str,
    ) -> StageResult:
        self._active_case = name
        model = self._build_model(initial_stress_kpa)
        external_dead = self._apply_dead_loads(model, scale=dead_factor, case_name=name)
        if dead_factor > 0:
            self._solve_unit_stage(f"{name} · G")
        ops.loadConst("-time", 0.0)
        external_live = self._apply_live_loads(
            model, scale=live_factor, region=live_region, case_name=name
        )
        if live_factor > 0:
            self._solve_unit_stage(f"{name} · Q")
        ops.reactions()
        total = self._combine_resultants(external_dead, external_live)
        return self._snapshot(name, model, total, deck_q_live=self.config.loads.live_udl * live_factor)

    @staticmethod
    def _build_envelopes(cases: dict[str, StageResult]) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        for name, case in cases.items():
            df = case.deck_diagrams.copy()
            if df.empty:
                continue
            df["Caso"] = name
            frames.append(df)
        if not frames:
            return pd.DataFrame()
        all_df = pd.concat(frames, ignore_index=True)
        rows: list[dict[str, float | str]] = []
        for x, group in all_df.groupby("X global (m)", sort=True):
            row: dict[str, float | str] = {"X global (m)": float(x)}
            for comp, unit_col in (("N", "N (kN)"), ("V", "V (kN)"), ("M", "M (kN·m)")):
                idx_max = group[unit_col].idxmax()
                idx_min = group[unit_col].idxmin()
                row[f"{comp} máximo"] = float(all_df.loc[idx_max, unit_col])
                row[f"Caso {comp} máximo"] = str(all_df.loc[idx_max, "Caso"])
                row[f"{comp} mínimo"] = float(all_df.loc[idx_min, unit_col])
                row[f"Caso {comp} mínimo"] = str(all_df.loc[idx_min, "Caso"])
            rows.append(row)
        return pd.DataFrame(rows)

    def _linear_pdelta_comparison(
        self, initial_stress_kpa: float, pdelta_service: StageResult
    ) -> pd.DataFrame:
        linear_solver = replace(self.config.solver, geometry_non_linearity="linear")
        linear_prof = replace(self.config.professional, enabled=False)
        cfg = replace(self.config, solver=linear_solver, professional=linear_prof)
        linear_engine = MorandiEngine(cfg)
        linear_engine._record_solver_log = False
        linear = linear_engine._run_model(initial_stress_kpa, include_live=True, modal=False)["service"]
        metrics = [
            ("Flecha mínima (mm)", 1000.0 * float(linear.summary["Flecha mínima (m)"]), 1000.0 * float(pdelta_service.summary["Flecha mínima (m)"])),
            ("|M|max tablero (kN·m)", float(linear.summary["Momento máximo absoluto (kN·m)"]), float(pdelta_service.summary["Momento máximo absoluto (kN·m)"])),
            ("Tirante máximo (kN)", float(linear.summary["Fuerza máxima por tirante físico (kN)"]), float(pdelta_service.summary["Fuerza máxima por tirante físico (kN)"])),
        ]
        rows = []
        for metric, linear_value, pdelta_value in metrics:
            denom = max(abs(linear_value), 1.0e-12)
            rows.append({
                "Magnitud": metric,
                "Lineal": linear_value,
                "P-Delta": pdelta_value,
                "Diferencia": pdelta_value - linear_value,
                "Diferencia (%)": 100.0 * (pdelta_value - linear_value) / denom,
            })
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Calibration and model execution
    # ------------------------------------------------------------------
    def _calibrate_initial_stress(self) -> tuple[float, pd.DataFrame]:
        cable = self.config.cable
        if not cable.calibrate_prestress:
            sigma = cable.aggregate_target_dead_force / cable.aggregate_area
            return sigma, pd.DataFrame(
                [{"Iteración": 0, "σ0 (kPa)": sigma, "F tirante (kN)": np.nan, "Error (kN)": np.nan}]
            )

        target = cable.aggregate_target_dead_force
        history: list[dict[str, float | int | str]] = []
        cache: dict[float, float] = {}

        def evaluate(sigma: float) -> float:
            key = round(float(sigma), 7)
            if key not in cache:
                run = self._run_model(float(sigma), include_live=False, modal=False)
                force = float(run["dead"].stays["Fuerza agregada 2D (kN)"].mean())
                cache[key] = force
                history.append(
                    {
                        "Iteración": len(history) + 1,
                        "σ0 (kPa)": sigma,
                        "σ0 (MPa)": sigma / 1000.0,
                        "F tirante agregada (kN)": force,
                        "Objetivo agregado (kN)": target,
                        "Error (kN)": force - target,
                    }
                )
            return cache[key]

        # A broad, physically readable bracket on net composite stress.
        trial_sigmas = [-50_000.0, -20_000.0, 0.0, 20_000.0, 50_000.0, 100_000.0]
        values: list[tuple[float, float]] = []
        for sigma in trial_sigmas:
            try:
                values.append((sigma, evaluate(sigma)))
            except AnalysisError:
                continue

        bracket: tuple[float, float] | None = None
        for (s0, f0), (s1, f1) in zip(values[:-1], values[1:]):
            if (f0 - target) == 0:
                return s0, pd.DataFrame(history)
            if (f0 - target) * (f1 - target) <= 0:
                bracket = (s0, s1)
                break

        if bracket is None:
            if not values:
                raise AnalysisError("No fue posible ejecutar ningún caso de calibración.")
            best_sigma, best_force = min(values, key=lambda sf: abs(sf[1] - target))
            self._warnings.append(
                "No se pudo encerrar exactamente la fuerza objetivo de 19.1 MN; "
                "se adoptó la tensión inicial que produjo el valor más próximo."
            )
            return best_sigma, pd.DataFrame(history)

        low, high = bracket
        f_low = evaluate(low) - target
        best_sigma = low
        best_error = abs(f_low)
        for _ in range(cable.calibration_max_iterations):
            mid = 0.5 * (low + high)
            f_mid = evaluate(mid) - target
            if abs(f_mid) < best_error:
                best_sigma, best_error = mid, abs(f_mid)
            if abs(f_mid) <= cable.calibration_tolerance_kn:
                return mid, pd.DataFrame(history)
            if f_low * f_mid <= 0:
                high = mid
            else:
                low = mid
                f_low = f_mid
        self._warnings.append(
            "La calibración alcanzó el máximo de iteraciones; se conservó la mejor aproximación."
        )
        return best_sigma, pd.DataFrame(history)

    def _run_model(self, initial_stress_kpa: float, include_live: bool, modal: bool) -> dict[str, Any]:
        model = self._build_model(initial_stress_kpa)
        external_dead = self._apply_dead_loads(model, scale=1.0, case_name="G")
        self._solve_unit_stage("Carga permanente")
        ops.reactions()
        dead = self._snapshot("G - permanente", model, external_dead, deck_q_live=0.0)

        if include_live:
            ops.loadConst("-time", 0.0)
            external_live = self._apply_live_loads(model, scale=1.0, region="full", case_name="G+Q")
            self._solve_unit_stage("Carga viva")
            ops.reactions()
            total_external = self._combine_resultants(external_dead, external_live)
            service = self._snapshot(
                "SERVICIO - G + Q", model, total_external, deck_q_live=self.config.loads.live_udl
            )
        else:
            service = dead

        modal_df = pd.DataFrame()
        modes_df = pd.DataFrame()
        if modal and include_live:
            modal_df, modes_df = self._modal_analysis(model)

        return {
            "dead": dead,
            "service": service,
            "modal": modal_df,
            "modes": modes_df,
            "meta": model["meta"],
        }

    # ------------------------------------------------------------------
    # Model creation
    # ------------------------------------------------------------------
    def _build_model(self, initial_stress_kpa: float) -> dict[str, Any]:
        cfg = self.config
        g = cfg.geometry
        c = cfg.cable
        s = cfg.sections

        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 3)

        nodes: dict[int, tuple[float, float]] = {}
        node_type: dict[int, str] = {}
        fixed_nodes: list[int] = []
        nodal_masses: dict[int, float] = {}
        elements: dict[int, dict[str, Any]] = {}
        deck_elements: list[int] = []
        beam_elements: list[int] = []
        stay_elements: list[int] = []
        load_local_y_dead: dict[int, float] = {}
        load_local_y_live: dict[int, float] = {}

        def add_node(tag: int, x: float, y: float, kind: str, fixed: bool = False) -> None:
            ops.node(tag, x, y)
            nodes[tag] = (float(x), float(y))
            node_type[tag] = kind
            nodal_masses[tag] = 0.0
            if fixed:
                ops.fix(tag, 1, 1, 1)
                fixed_nodes.append(tag)

        xs = self._deck_abscissae()
        deck_node_by_x: dict[float, int] = {}
        next_node = 1
        for x in xs:
            add_node(next_node, x, g.deck_elevation, "tablero")
            deck_node_by_x[round(x, 9)] = next_node
            next_node += 1

        def deck_node(x: float) -> int:
            try:
                return deck_node_by_x[round(float(x), 9)]
            except KeyError as exc:
                raise AnalysisError(f"No existe nodo de tablero en x={x}.") from exc

        apex = next_node
        add_node(apex, 0.0, g.pylon_height, "coronación antena")
        next_node += 1

        pylon_left = next_node
        add_node(pylon_left, -g.pylon_base_spacing / 2.0, 0.0, "base antena", fixed=True)
        next_node += 1
        pylon_right = next_node
        add_node(pylon_right, g.pylon_base_spacing / 2.0, 0.0, "base antena", fixed=True)
        next_node += 1

        trestle_left = next_node
        add_node(trestle_left, -g.trestle_base_spacing / 2.0, 0.0, "base caballete", fixed=True)
        next_node += 1
        trestle_right = next_node
        add_node(trestle_right, g.trestle_base_spacing / 2.0, 0.0, "base caballete", fixed=True)
        next_node += 1

        # Refined lower frame of the caballete: two vertical posts, one lower beam,
        # a central hanger and the two upper diagonals connected to the deck.
        # The original reduced model used only two inclined bars; this topology is
        # closer to the sketch used in class and produces clearer force diagrams.
        lower_beam_y = g.trestle_lower_beam_elevation
        lower_left = next_node
        add_node(lower_left, -g.trestle_base_spacing / 2.0, lower_beam_y, "nudo caballete inferior")
        next_node += 1
        lower_mid = next_node
        add_node(lower_mid, 0.0, lower_beam_y, "nudo caballete inferior")
        next_node += 1
        lower_right = next_node
        add_node(lower_right, g.trestle_base_spacing / 2.0, lower_beam_y, "nudo caballete inferior")
        next_node += 1

        # Explicit Gerber hinges: coincident nodes share translations, not rotation.
        left_end_x = -g.deck_length / 2.0
        right_end_x = g.deck_length / 2.0
        hinge_left = next_node
        add_node(hinge_left, left_end_x, g.deck_elevation, "articulación Gerber")
        next_node += 1
        hinge_right = next_node
        add_node(hinge_right, right_end_x, g.deck_elevation, "articulación Gerber")
        # The duplicate Gerber nodes have no connected beam in this reduced model.
        # Their free rotation is therefore restrained numerically; rotation is not tied
        # to the deck, so no moment is transferred through the hinge.
        ops.fix(hinge_left, 0, 0, 1)
        ops.fix(hinge_right, 0, 0, 1)
        ops.equalDOF(deck_node(left_end_x), hinge_left, 1, 2)
        ops.equalDOF(deck_node(right_end_x), hinge_right, 1, 2)

        transf = 1
        transform_name = "PDelta" if cfg.solver.geometry_non_linearity == "pdelta" else "Linear"
        ops.geomTransf(transform_name, transf)

        next_element = 1

        def add_beam(
            ni: int,
            nj: int,
            section: str,
            material: str,
            kind: str,
            use_timoshenko: bool,
        ) -> int:
            nonlocal next_element
            sec = s[section]
            mat = cfg.pc_material if material == "pc" else cfg.rc_material
            tag = next_element
            if use_timoshenko:
                ops.element(
                    "ElasticTimoshenkoBeam",
                    tag,
                    ni,
                    nj,
                    mat.E,
                    mat.G,
                    sec.A_stiffness,
                    sec.I,
                    sec.Av,
                    transf,
                )
            else:
                ops.element(
                    "elasticBeamColumn",
                    tag,
                    ni,
                    nj,
                    sec.A_stiffness,
                    mat.E,
                    sec.I,
                    transf,
                )
            x1, y1 = nodes[ni]
            x2, y2 = nodes[nj]
            L = math.hypot(x2 - x1, y2 - y1)
            elements[tag] = {
                "type": kind,
                "ni": ni,
                "nj": nj,
                "length": L,
                "section": section,
                "material": material,
                "x_i": x1,
                "x_j": x2,
            }
            beam_elements.append(tag)
            next_element += 1
            return tag

        use_timoshenko = cfg.solver.beam_theory == "timoshenko"
        for x0, x1 in zip(xs[:-1], xs[1:]):
            tag = add_beam(deck_node(x0), deck_node(x1), "deck", "pc", "tablero", use_timoshenko)
            deck_elements.append(tag)

        antenna_elements = [
            add_beam(pylon_left, apex, "antenna", "rc", "antena", use_timoshenko),
            add_beam(pylon_right, apex, "antenna", "rc", "antena", use_timoshenko),
        ]
        x_support = g.trestle_support_spacing / 2.0
        trestle_elements = [
            add_beam(trestle_left, lower_left, "trestle", "rc", "columna caballete", use_timoshenko),
            add_beam(trestle_right, lower_right, "trestle", "rc", "columna caballete", use_timoshenko),
            add_beam(lower_left, lower_mid, "trestle", "rc", "viga inferior", use_timoshenko),
            add_beam(lower_mid, lower_right, "trestle", "rc", "viga inferior", use_timoshenko),
            add_beam(lower_mid, deck_node(0.0), "trestle", "rc", "montante central", use_timoshenko),
            add_beam(lower_left, deck_node(-x_support), "trestle", "rc", "diagonal caballete", use_timoshenko),
            add_beam(lower_right, deck_node(x_support), "trestle", "rc", "diagonal caballete", use_timoshenko),
        ]

        # Composite cable material: initial net stress + tension-only wrapper.
        mat_elastic = 1001
        mat_initial = 1002
        mat_tension = 1003
        E_cable = c.equivalent_E * c.ea_factor
        ops.uniaxialMaterial("Elastic", mat_elastic, E_cable)
        ops.uniaxialMaterial("InitStressMaterial", mat_initial, mat_elastic, initial_stress_kpa)
        ops.uniaxialMaterial("TensionOnly", mat_tension, mat_initial)

        x_anchor = g.stay_anchor_spacing / 2.0
        for side, node_anchor in (
            ("izquierdo", deck_node(-x_anchor)),
            ("derecho", deck_node(x_anchor)),
        ):
            tag = next_element
            ops.element("corotTruss", tag, apex, node_anchor, c.aggregate_area, mat_tension)
            x1, y1 = nodes[apex]
            x2, y2 = nodes[node_anchor]
            elements[tag] = {
                "type": "tirante",
                "side": side,
                "ni": apex,
                "nj": node_anchor,
                "length": math.hypot(x2 - x1, y2 - y1),
                "section": "stay",
                "material": "cable",
            }
            stay_elements.append(tag)
            next_element += 1

        # Lumped masses, used by the modal solver. They do not create gravity loads.
        grav = cfg.modal.gravity_acceleration
        for tag in beam_elements:
            info = elements[tag]
            sec = s[info["section"]]
            mat = cfg.pc_material if info["material"] == "pc" else cfg.rc_material
            mass = mat.gamma * sec.A_mass * info["length"] / grav
            nodal_masses[info["ni"]] += mass / 2.0
            nodal_masses[info["nj"]] += mass / 2.0
        for tag in stay_elements:
            info = elements[tag]
            mass = c.gamma_composite * c.aggregate_area * info["length"] / grav
            nodal_masses[info["ni"]] += mass / 2.0
            nodal_masses[info["nj"]] += mass / 2.0
        if cfg.modal.include_live_mass_fraction > 0:
            for tag in deck_elements:
                info = elements[tag]
                extra = (
                    cfg.loads.live_udl
                    * cfg.modal.include_live_mass_fraction
                    * info["length"]
                    / grav
                )
                nodal_masses[info["ni"]] += extra / 2.0
                nodal_masses[info["nj"]] += extra / 2.0
        for tag, mass in nodal_masses.items():
            ops.mass(tag, mass, mass, 0.0)

        meta = {
            "engine_version": ENGINE_VERSION,
            "nodes": nodes,
            "node_type": node_type,
            "elements": elements,
            "fixed_nodes": fixed_nodes,
            "deck_elements": deck_elements,
            "beam_elements": beam_elements,
            "stay_elements": stay_elements,
            "antenna_elements": antenna_elements,
            "trestle_elements": trestle_elements,
            "caballete_lower_nodes": [lower_left, lower_mid, lower_right],
            "hinge_nodes": [hinge_left, hinge_right],
            "deck_end_nodes": [deck_node(left_end_x), deck_node(right_end_x)],
            "constraint_links": [
                (deck_node(left_end_x), hinge_left),
                (deck_node(right_end_x), hinge_right),
            ],
            "apex_node": apex,
            "nodal_masses": nodal_masses,
            "load_local_y_dead": load_local_y_dead,
            "load_local_y_live": load_local_y_live,
            "load_ledger": [],
            "n_deck_elements": len(deck_elements),
            "initial_stress_kpa": initial_stress_kpa,
        }
        return {"meta": meta}

    def _deck_abscissae(self) -> list[float]:
        g = self.config.geometry
        key = [
            -g.deck_length / 2.0,
            -g.stay_anchor_spacing / 2.0,
            -g.trestle_support_spacing / 2.0,
            0.0,
            g.trestle_support_spacing / 2.0,
            g.stay_anchor_spacing / 2.0,
            g.deck_length / 2.0,
        ]
        xs: list[float] = []
        for a, b in zip(key[:-1], key[1:]):
            n = max(1, math.ceil((b - a) / g.deck_mesh_max))
            xs.extend(a + (b - a) * i / n for i in range(n))
        xs.append(key[-1])
        clean: list[float] = []
        for x in xs:
            if not clean or abs(x - clean[-1]) > 1e-10:
                clean.append(float(x))
        return clean

    # ------------------------------------------------------------------
    # Loads
    # ------------------------------------------------------------------
    def _apply_dead_loads(
        self,
        model: dict[str, Any],
        scale: float = 1.0,
        case_name: str = "G",
    ) -> dict[str, float]:
        cfg = self.config
        meta = model["meta"]
        resultant = {"Fx": 0.0, "Fy": 0.0, "M0": 0.0}
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ledger = meta["load_ledger"]

        if cfg.loads.include_structural_self_weight and scale > 0:
            deck_sec = cfg.sections["deck"]
            q_deck_base = cfg.pc_material.gamma * deck_sec.A_mass + cfg.loads.additional_dead_udl
            q_deck = scale * q_deck_base
            total_deck = 0.0
            for tag in meta["deck_elements"]:
                ops.eleLoad("-ele", tag, "-type", "-beamUniform", -q_deck)
                meta["load_local_y_dead"][tag] = -q_deck
                info = meta["elements"][tag]
                x = (info["x_i"] + info["x_j"]) / 2.0
                load = -q_deck * info["length"]
                total_deck += load
                self._add_force_resultant(resultant, x, cfg.geometry.deck_elevation, 0.0, load)
            ledger.append({
                "Caso": case_name, "Componente": "Peso tablero + permanente adicional",
                "Factor": scale, "Intensidad base (kN/m)": q_deck_base,
                "Carga vertical total (kN)": total_deck,
            })

            grouped: dict[str, float] = {}
            for tag in meta["antenna_elements"] + meta["trestle_elements"]:
                info = meta["elements"][tag]
                sec = cfg.sections[info["section"]]
                mat = cfg.rc_material
                q_base = mat.gamma * sec.A_mass
                q = scale * q_base
                ni, nj = info["ni"], info["nj"]
                x1, y1 = meta["nodes"][ni]
                x2, y2 = meta["nodes"][nj]
                L = info["length"]
                c = (x2 - x1) / L
                s = (y2 - y1) / L
                wx = -q * s
                wy = -q * c
                ops.eleLoad("-ele", tag, "-type", "-beamUniform", wy, wx)
                meta["load_local_y_dead"][tag] = wy
                vertical = -q * L
                grouped[info["type"]] = grouped.get(info["type"], 0.0) + vertical
                self._add_force_resultant(
                    resultant, (x1 + x2) / 2.0, (y1 + y2) / 2.0, 0.0, vertical
                )
            for kind, total in grouped.items():
                ledger.append({
                    "Caso": case_name, "Componente": f"Peso propio · {kind}",
                    "Factor": scale, "Intensidad base (kN/m)": np.nan,
                    "Carga vertical total (kN)": total,
                })

        if cfg.loads.include_cable_self_weight and scale > 0:
            cable_total = 0.0
            for tag in meta["stay_elements"]:
                info = meta["elements"][tag]
                weight = scale * cfg.cable.gamma_composite * cfg.cable.aggregate_area * info["length"]
                cable_total -= weight
                for node in (info["ni"], info["nj"]):
                    ops.load(node, 0.0, -weight / 2.0, 0.0)
                    x, y = meta["nodes"][node]
                    self._add_force_resultant(resultant, x, y, 0.0, -weight / 2.0)
            ledger.append({
                "Caso": case_name, "Componente": "Peso propio tirantes",
                "Factor": scale, "Intensidad base (kN/m)": np.nan,
                "Carga vertical total (kN)": cable_total,
            })

        if cfg.loads.include_gerber_dead_reactions and scale > 0:
            total_gerber = 0.0
            for node in meta["hinge_nodes"]:
                load = -scale * cfg.loads.gerber_dead_reaction_each
                total_gerber += load
                ops.load(node, 0.0, load, 0.0)
                x, y = meta["nodes"][node]
                self._add_force_resultant(resultant, x, y, 0.0, load)
            ledger.append({
                "Caso": case_name, "Componente": "Reacciones permanentes vanos Gerber",
                "Factor": scale, "Intensidad base (kN/m)": np.nan,
                "Carga vertical total (kN)": total_gerber,
            })

        return resultant

    def _apply_live_loads(
        self,
        model: dict[str, Any],
        scale: float = 1.0,
        region: str = "full",
        case_name: str = "Q",
    ) -> dict[str, float]:
        cfg = self.config
        meta = model["meta"]
        resultant = {"Fx": 0.0, "Fy": 0.0, "M0": 0.0}
        ops.timeSeries("Linear", 2)
        ops.pattern("Plain", 2, 2)
        q = scale * cfg.loads.live_udl
        total_deck = 0.0

        def selected(midpoint: float) -> bool:
            if region == "left":
                return midpoint <= 1.0e-12
            if region == "right":
                return midpoint >= -1.0e-12
            return True

        if q > 0:
            for tag in meta["deck_elements"]:
                info = meta["elements"][tag]
                x = (info["x_i"] + info["x_j"]) / 2.0
                if not selected(x):
                    continue
                ops.eleLoad("-ele", tag, "-type", "-beamUniform", -q)
                meta["load_local_y_live"][tag] = -q
                load = -q * info["length"]
                total_deck += load
                self._add_force_resultant(resultant, x, cfg.geometry.deck_elevation, 0.0, load)

        meta["load_ledger"].append({
            "Caso": case_name, "Componente": f"Carga viva tablero · {region}",
            "Factor": scale, "Intensidad base (kN/m)": cfg.loads.live_udl,
            "Carga vertical total (kN)": total_deck,
        })

        if cfg.loads.include_gerber_live_reactions and q > 0:
            reaction = q * cfg.geometry.gerber_span / 2.0
            if region == "left":
                hinge_nodes = [meta["hinge_nodes"][0]]
            elif region == "right":
                hinge_nodes = [meta["hinge_nodes"][1]]
            else:
                hinge_nodes = list(meta["hinge_nodes"])
            total_gerber = 0.0
            for node in hinge_nodes:
                ops.load(node, 0.0, -reaction, 0.0)
                total_gerber -= reaction
                x, y = meta["nodes"][node]
                self._add_force_resultant(resultant, x, y, 0.0, -reaction)
            meta["load_ledger"].append({
                "Caso": case_name, "Componente": f"Reacción viva Gerber · {region}",
                "Factor": scale, "Intensidad base (kN/m)": cfg.loads.live_udl,
                "Carga vertical total (kN)": total_gerber,
            })
        return resultant

    @staticmethod
    def _add_force_resultant(
        resultant: dict[str, float], x: float, y: float, fx: float, fy: float, mz: float = 0.0
    ) -> None:
        resultant["Fx"] += fx
        resultant["Fy"] += fy
        resultant["M0"] += x * fy - y * fx + mz

    @staticmethod
    def _combine_resultants(*resultants: dict[str, float]) -> dict[str, float]:
        return {
            "Fx": sum(r["Fx"] for r in resultants),
            "Fy": sum(r["Fy"] for r in resultants),
            "M0": sum(r["M0"] for r in resultants),
        }

    # ------------------------------------------------------------------
    # Solver
    # ------------------------------------------------------------------
    def _configure_analysis(self, step: float, algorithm: str) -> None:
        sc = self.config.solver
        ops.wipeAnalysis()
        try:
            ops.constraints(sc.constraint_handler)
        except Exception:
            ops.constraints("Transformation")
        ops.numberer("RCM")
        try:
            ops.system(sc.system)
        except Exception:
            ops.system("BandGeneral")
        ops.test("NormDispIncr", sc.tolerance, sc.max_iterations, 0)
        ops.algorithm(algorithm)
        ops.integrator("LoadControl", step)
        ops.analysis("Static")

    def _solve_unit_stage(self, name: str) -> None:
        sc = self.config.solver
        target = ops.getTime() + 1.0
        step = sc.initial_step
        attempts = 0
        algorithms = ("Newton", "KrylovNewton", "NewtonLineSearch", "ModifiedNewton")
        while ops.getTime() < target - 1.0e-12:
            attempts += 1
            if attempts > sc.max_total_attempts:
                raise AnalysisError(f"{name}: se excedió el número máximo de intentos.")
            step = min(step, target - ops.getTime())
            converged = False
            for algorithm in algorithms:
                before = float(ops.getTime())
                try:
                    self._configure_analysis(step, algorithm)
                    ok = ops.analyze(1)
                except Exception:
                    ok = -99
                try:
                    norm = float(ops.testNorm())
                except Exception:
                    norm = math.nan
                if self._record_solver_log:
                    self._solver_log.append({
                        "Caso": self._active_case or "BASE",
                        "Etapa": name,
                        "Intento": attempts,
                        "Algoritmo": algorithm,
                        "Incremento": step,
                        "Tiempo antes": before,
                        "Tiempo después": float(ops.getTime()),
                        "Código": int(ok),
                        "Norma final": norm,
                        "Convergió": ok == 0,
                    })
                if ok == 0:
                    converged = True
                    break
            if converged:
                step = min(step * 1.35, sc.maximum_step)
            else:
                step *= 0.5
                if step < sc.minimum_step:
                    raise AnalysisError(
                        f"{name}: no convergió; incremento menor que {sc.minimum_step:g}."
                    )

    # ------------------------------------------------------------------
    # Postprocessing
    # ------------------------------------------------------------------
    def _snapshot(
        self,
        name: str,
        model: dict[str, Any],
        external: dict[str, float],
        deck_q_live: float,
    ) -> StageResult:
        meta = model["meta"]
        nodes_rows = []
        disp_rows = []
        for tag, (x, y) in sorted(meta["nodes"].items()):
            ux, uy, rz = ops.nodeDisp(tag)
            nodes_rows.append({"Nodo": tag, "X (m)": x, "Y (m)": y, "Tipo": meta["node_type"][tag]})
            disp_rows.append(
                {
                    "Nodo": tag,
                    "X (m)": x,
                    "Y (m)": y,
                    "Tipo": meta["node_type"][tag],
                    "Ux (m)": ux,
                    "Uy (m)": uy,
                    "Rz (rad)": rz,
                }
            )
        nodes_df = pd.DataFrame(nodes_rows)
        disp_df = pd.DataFrame(disp_rows)

        reactions_rows = []
        reaction_resultant = {"Fx": 0.0, "Fy": 0.0, "M0": 0.0}
        for tag in meta["fixed_nodes"]:
            rx, ry, mz = ops.nodeReaction(tag)
            x, y = meta["nodes"][tag]
            reactions_rows.append(
                {
                    "Nodo": tag,
                    "Apoyo": meta["node_type"][tag],
                    "X (m)": x,
                    "Y (m)": y,
                    "Rx (kN)": rx,
                    "Ry (kN)": ry,
                    "Mz (kN·m)": mz,
                }
            )
            self._add_force_resultant(reaction_resultant, x, y, rx, ry, mz)
        reactions_df = pd.DataFrame(reactions_rows)

        end_rows = []
        member_rows = []
        diagram_rows = []
        max_diagram_mismatch = 0.0
        for tag in meta["beam_elements"]:
            info = meta["elements"][tag]
            response = ops.eleResponse(tag, "localForce")
            if len(response) != 6:
                raise AnalysisError(f"Respuesta local inesperada en elemento {tag}: {response}")
            ni, vi, mi, nj, vj, mj = map(float, response)
            N0, N1 = -ni, nj
            V0, V1 = vi, -vj
            M0, M1 = -mi, mj
            row = {
                "Elemento": tag,
                "Tipo": info["type"],
                "Nodo i": info["ni"],
                "Nodo j": info["nj"],
                "L (m)": info["length"],
                "Ni (kN)": N0,
                "Vi (kN)": V0,
                "Mi (kN·m)": M0,
                "Nj (kN)": N1,
                "Vj (kN)": V1,
                "Mj (kN·m)": M1,
            }
            member_rows.append(row)
            if info["type"] == "tablero":
                end_rows.append(row)
                qy = meta["load_local_y_dead"].get(tag, 0.0) + meta["load_local_y_live"].get(tag, 0.0)
                L = info["length"]
                for xi in np.linspace(0.0, L, self.config.professional.diagram_points_per_element):
                    ratio = xi / L if L else 0.0
                    N = N0 + (N1 - N0) * ratio
                    V = V0 + qy * xi
                    M = M0 + V0 * xi + 0.5 * qy * xi**2
                    diagram_rows.append(
                        {
                            "Elemento": tag,
                            "X global (m)": info["x_i"] + xi,
                            "x local (m)": xi,
                            "N (kN)": N,
                            "V (kN)": V,
                            "M (kN·m)": M,
                            "q local y (kN/m)": qy,
                        }
                    )
                max_diagram_mismatch = max(
                    max_diagram_mismatch,
                    abs((V0 + qy * L) - V1),
                    abs((M0 + V0 * L + 0.5 * qy * L**2) - M1),
                )

        end_df = pd.DataFrame(end_rows)
        member_df = pd.DataFrame(member_rows)
        diagram_df = pd.DataFrame(diagram_rows).sort_values(["X global (m)", "Elemento"])

        stays_rows = []
        for tag in meta["stay_elements"]:
            info = meta["elements"][tag]
            response = ops.eleResponse(tag, "axialForce")
            force_aggregate = float(response[0] if isinstance(response, (list, tuple)) else response)
            nphys = self.config.cable.physical_stays_per_longitudinal_side
            force_physical = force_aggregate / nphys
            ni, nj = info["ni"], info["nj"]
            x1, y1 = meta["nodes"][ni]
            x2, y2 = meta["nodes"][nj]
            u1 = ops.nodeDisp(ni)
            u2 = ops.nodeDisp(nj)
            L0 = info["length"]
            Ld = math.hypot((x2 + u2[0]) - (x1 + u1[0]), (y2 + u2[1]) - (y1 + u1[1]))
            stays_rows.append(
                {
                    "Lado": info["side"],
                    "Elemento": tag,
                    "Longitud inicial (m)": L0,
                    "Cambio geométrico de longitud (mm)": 1000.0 * (Ld - L0),
                    "Fuerza agregada 2D (kN)": force_aggregate,
                    "Fuerza por tirante físico (kN)": force_physical,
                    "Tensión referida al acero (MPa)": (
                        force_physical / self.config.cable.steel_area_per_physical_stay / 1000.0
                    ),
                    "Tensión media compuesta (MPa)": (
                        force_physical / self.config.cable.composite_area_per_physical_stay / 1000.0
                    ),
                    "Utilización respecto a fu acero": (
                        force_physical
                        / self.config.cable.steel_area_per_physical_stay
                        / 1000.0
                        / self.config.cable.steel_fu_mpa
                    ),
                }
            )
        stays_df = pd.DataFrame(stays_rows)
        if (stays_df["Fuerza agregada 2D (kN)"] < -1.0e-6).any():
            raise AnalysisError("Un tirante desarrolló compresión; revise la configuración.")

        residual = {
            "Fx": external["Fx"] + reaction_resultant["Fx"],
            "Fy": external["Fy"] + reaction_resultant["Fy"],
            "M0": external["M0"] + reaction_resultant["M0"],
        }
        scale_force = max(abs(external["Fx"]) + abs(external["Fy"]), 1.0)
        scale_moment = max(abs(external["M0"]), 1.0)
        rel_force = math.hypot(residual["Fx"], residual["Fy"]) / scale_force
        rel_moment = abs(residual["M0"]) / scale_moment
        rel_error = max(rel_force, rel_moment)
        # Under a P-Delta transformation, asymmetric loading can leave a small
        # moment residual when the audit is formed about the undeformed geometry.
        # Force equilibrium remains the strict fatal criterion; both force and
        # moment residuals are reported separately for engineering review.
        fatal_equilibrium_error = rel_force
        equilibrium_df = pd.DataFrame(
            [
                {
                    "Componente": "Fx",
                    "Carga externa": external["Fx"],
                    "Reacción": reaction_resultant["Fx"],
                    "Residual": residual["Fx"],
                },
                {
                    "Componente": "Fy",
                    "Carga externa": external["Fy"],
                    "Reacción": reaction_resultant["Fy"],
                    "Residual": residual["Fy"],
                },
                {
                    "Componente": "M respecto al origen",
                    "Carga externa": external["M0"],
                    "Reacción": reaction_resultant["M0"],
                    "Residual": residual["M0"],
                },
            ]
        )
        if fatal_equilibrium_error > self.config.professional.equilibrium_tolerance:
            raise AnalysisError(
                f"Falló el equilibrio de fuerzas en {name}: {fatal_equilibrium_error:.3e} "
                f"> {self.config.professional.equilibrium_tolerance:.3e}"
            )
        if rel_moment > 5.0e-2:
            self._warnings.append(
                f"{name}: residual de momento {rel_moment:.3e}; revise la geometría deformada, "
                "las restricciones multipunto y el nivel de no linealidad geométrica."
            )

        flecha_idx = disp_df["Uy (m)"].idxmin()
        dead_reference = None
        has_live = any(abs(v) > 0.0 for v in meta["load_local_y_live"].values())
        if has_live:
            dead_reference = self.config.cable.target_dead_force_per_physical_stay
        max_stay = float(stays_df["Fuerza por tirante físico (kN)"].max())
        total_disp = np.sqrt(disp_df["Ux (m)"] ** 2 + disp_df["Uy (m)"] ** 2)
        max_total_disp = float(total_disp.max())
        summary = {
            "Etapa": name,
            "Flecha mínima (m)": float(disp_df.loc[flecha_idx, "Uy (m)"]),
            "X flecha mínima (m)": float(disp_df.loc[flecha_idx, "X (m)"]),
            "Desplazamiento total máximo (m)": max_total_disp,
            "Relación luz/flecha": (
                self.config.geometry.deck_length / abs(float(disp_df.loc[flecha_idx, "Uy (m)"]))
                if abs(float(disp_df.loc[flecha_idx, "Uy (m)"])) > 1.0e-12 else math.inf
            ),
            "Momento máximo absoluto (kN·m)": float(diagram_df["M (kN·m)"].abs().max()),
            "Cortante máximo absoluto (kN)": float(diagram_df["V (kN)"].abs().max()),
            "Axial máximo absoluto tablero (kN)": float(diagram_df["N (kN)"].abs().max()),
            "Fuerza máxima por tirante físico (kN)": max_stay,
            "Incremento máximo de tirante por carga viva (kN)": (
                max_stay - dead_reference if dead_reference is not None else 0.0
            ),
            "Error relativo equilibrio": rel_error,
            "Error relativo equilibrio de fuerzas": rel_force,
            "Error relativo equilibrio de momentos": rel_moment,
            "Incompatibilidad máxima reconstrucción diagramas": max_diagram_mismatch,
        }
        return StageResult(
            name=name,
            summary=summary,
            nodes=nodes_df,
            displacements=disp_df,
            reactions=reactions_df,
            deck_end_forces=end_df,
            deck_diagrams=diagram_df,
            member_end_forces=member_df,
            stays=stays_df,
            equilibrium=equilibrium_df,
        )

    def _modal_analysis(self, model: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
        meta = model["meta"]
        n_modes = min(self.config.modal.n_modes, max(1, len(meta["nodes"]) * 2 - 1))
        try:
            eigenvalues = ops.eigen(n_modes)
        except Exception as exc:
            self._warnings.append(f"No se pudo completar el análisis modal: {exc}")
            return pd.DataFrame(), pd.DataFrame()
        if not isinstance(eigenvalues, (list, tuple)):
            eigenvalues = [eigenvalues]

        total_mass = sum(meta["nodal_masses"].values())
        modal_rows = []
        shape_rows = []
        for mode, lam in enumerate(eigenvalues, start=1):
            lam = float(lam)
            if lam <= 0:
                self._warnings.append(f"Modo {mode} con autovalor no positivo: {lam}")
                continue
            omega = math.sqrt(lam)
            period = 2.0 * math.pi / omega
            num_x = num_y = den_x = den_y = 0.0
            for node, mass in meta["nodal_masses"].items():
                vector = ops.nodeEigenvector(node, mode)
                phix = float(vector[0])
                phiy = float(vector[1])
                phir = float(vector[2]) if len(vector) > 2 else 0.0
                num_x += mass * phix
                num_y += mass * phiy
                den_x += mass * phix**2
                den_y += mass * phiy**2
                x, y = meta["nodes"][node]
                shape_rows.append(
                    {
                        "Modo": mode,
                        "Nodo": node,
                        "X (m)": x,
                        "Y (m)": y,
                        "Phi X": phix,
                        "Phi Y": phiy,
                        "Phi Rz": phir,
                    }
                )
            meff_x = num_x**2 / den_x if den_x > 0 else 0.0
            meff_y = num_y**2 / den_y if den_y > 0 else 0.0
            modal_rows.append(
                {
                    "Modo": mode,
                    "Autovalor": lam,
                    "Frecuencia circular (rad/s)": omega,
                    "Frecuencia (Hz)": omega / (2.0 * math.pi),
                    "Periodo (s)": period,
                    "Masa efectiva X": meff_x,
                    "Masa efectiva Y": meff_y,
                    "Participación X (%)": 100.0 * meff_x / total_mass if total_mass else 0.0,
                    "Participación Y (%)": 100.0 * meff_y / total_mass if total_mass else 0.0,
                }
            )
        return pd.DataFrame(modal_rows), pd.DataFrame(shape_rows)

    def _geometry_table(self, meta: dict[str, Any]) -> pd.DataFrame:
        g = self.config.geometry
        lower_beam_y = g.trestle_lower_beam_elevation
        cable_length = math.hypot(
            g.stay_anchor_spacing / 2.0, g.pylon_height - g.deck_elevation
        )
        cable_angle = math.degrees(
            math.atan2(g.pylon_height - g.deck_elevation, g.stay_anchor_spacing / 2.0)
        )
        return pd.DataFrame(
            [
                {"Parámetro": "Longitud tablero", "Valor": g.deck_length, "Unidad": "m"},
                {"Parámetro": "Elevación tablero", "Valor": g.deck_elevation, "Unidad": "m"},
                {"Parámetro": "Altura antena", "Valor": g.pylon_height, "Unidad": "m"},
                {"Parámetro": "Separación anclajes", "Valor": g.stay_anchor_spacing, "Unidad": "m"},
                {"Parámetro": "Separación apoyos caballete", "Valor": g.trestle_support_spacing, "Unidad": "m"},
                {"Parámetro": "Cota viga inferior caballete", "Valor": lower_beam_y, "Unidad": "m"},
                {"Parámetro": "Longitud geométrica tirante", "Valor": cable_length, "Unidad": "m"},
                {"Parámetro": "Ángulo geométrico tirante", "Valor": cable_angle, "Unidad": "grados"},
                {"Parámetro": "Luz Gerber", "Valor": g.gerber_span, "Unidad": "m"},
                {"Parámetro": "Tamaño máximo de malla", "Valor": g.deck_mesh_max, "Unidad": "m"},
                {"Parámetro": "Elementos de tablero", "Valor": meta["n_deck_elements"], "Unidad": "-"},
            ]
        )
