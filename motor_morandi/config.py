from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from .sections import ElasticMaterial, SectionProperties, default_sections, InputError


@dataclass(frozen=True)
class GeometryConfig:
    deck_length: float = 171.87
    deck_elevation: float = 45.00
    pylon_height: float = 90.20
    stay_anchor_spacing: float = 151.87
    trestle_support_spacing: float = 41.64
    pylon_base_spacing: float = 24.802
    trestle_base_spacing: float = 4.50
    trestle_lower_beam_elevation: float = 14.85
    gerber_span: float = 36.00
    deck_mesh_max: float = 2.00

    def validate(self) -> None:
        positives = {
            "deck_length": self.deck_length,
            "deck_elevation": self.deck_elevation,
            "pylon_height": self.pylon_height,
            "stay_anchor_spacing": self.stay_anchor_spacing,
            "trestle_support_spacing": self.trestle_support_spacing,
            "pylon_base_spacing": self.pylon_base_spacing,
            "trestle_base_spacing": self.trestle_base_spacing,
            "trestle_lower_beam_elevation": self.trestle_lower_beam_elevation,
            "gerber_span": self.gerber_span,
            "deck_mesh_max": self.deck_mesh_max,
        }
        for name, value in positives.items():
            if value <= 0:
                raise InputError(f"{name} debe ser positivo.")
        if self.pylon_height <= self.deck_elevation:
            raise InputError("La antena debe superar la elevación del tablero.")
        if self.stay_anchor_spacing >= self.deck_length:
            raise InputError("Los anclajes deben quedar dentro del tablero.")
        if self.trestle_support_spacing >= self.stay_anchor_spacing:
            raise InputError("Los apoyos del caballete deben quedar entre los anclajes.")
        if self.trestle_lower_beam_elevation >= self.deck_elevation:
            raise InputError("La viga inferior del caballete debe quedar por debajo del tablero.")


@dataclass(frozen=True)
class CableConfig:
    physical_stays_per_longitudinal_side: int = 2
    steel_area_per_physical_stay: float = 0.05067
    concrete_area_per_physical_stay: float = 1.14493
    composite_area_per_physical_stay: float = 1.19560
    composite_EA_per_physical_stay: float = 45_758_400.0  # kN
    steel_E: float = 180_000_000.0  # kN/m2
    steel_fu_mpa: float = 1700.0
    target_dead_force_per_physical_stay: float = 19_100.0  # kN
    target_service_increment_per_physical_stay: float | None = 6_000.0
    gamma_composite: float = 25.0
    ea_factor: float = 1.0
    calibrate_prestress: bool = True
    calibration_tolerance_kn: float = 5.0
    calibration_max_iterations: int = 30

    def validate(self) -> None:
        if self.physical_stays_per_longitudinal_side < 1:
            raise InputError("Debe existir al menos un tirante físico por lado.")
        for name, value in (
            ("steel_area_per_physical_stay", self.steel_area_per_physical_stay),
            ("composite_area_per_physical_stay", self.composite_area_per_physical_stay),
            ("composite_EA_per_physical_stay", self.composite_EA_per_physical_stay),
            ("steel_E", self.steel_E),
            ("target_dead_force_per_physical_stay", self.target_dead_force_per_physical_stay),
            ("ea_factor", self.ea_factor),
        ):
            if value <= 0:
                raise InputError(f"{name} debe ser positivo.")

    @property
    def equivalent_E(self) -> float:
        return self.composite_EA_per_physical_stay / self.composite_area_per_physical_stay

    @property
    def aggregate_area(self) -> float:
        return self.composite_area_per_physical_stay * self.physical_stays_per_longitudinal_side

    @property
    def aggregate_target_dead_force(self) -> float:
        return self.target_dead_force_per_physical_stay * self.physical_stays_per_longitudinal_side


@dataclass(frozen=True)
class LoadConfig:
    live_udl: float = 30.0  # kN/m, assignment
    include_structural_self_weight: bool = True
    include_cable_self_weight: bool = True
    include_gerber_dead_reactions: bool = True
    gerber_dead_reaction_each: float = 3850.0  # kN
    include_gerber_live_reactions: bool = True
    additional_dead_udl: float = 0.0

    def validate(self) -> None:
        for name, value in (
            ("live_udl", self.live_udl),
            ("gerber_dead_reaction_each", self.gerber_dead_reaction_each),
            ("additional_dead_udl", self.additional_dead_udl),
        ):
            if value < 0:
                raise InputError(f"{name} no puede ser negativo.")


@dataclass(frozen=True)
class SolverConfig:
    geometry_non_linearity: Literal["linear", "pdelta"] = "pdelta"
    beam_theory: Literal["euler", "timoshenko"] = "timoshenko"
    system: Literal["UmfPack", "BandGeneral"] = "UmfPack"
    constraint_handler: Literal["Transformation", "Plain"] = "Transformation"
    tolerance: float = 1.0e-8
    max_iterations: int = 80
    initial_step: float = 0.10
    minimum_step: float = 1.0e-4
    maximum_step: float = 0.25
    max_total_attempts: int = 500

    def validate(self) -> None:
        if self.tolerance <= 0:
            raise InputError("La tolerancia debe ser positiva.")
        if self.max_iterations < 1:
            raise InputError("max_iterations debe ser positivo.")
        if not (0 < self.minimum_step <= self.initial_step <= self.maximum_step <= 1.0):
            raise InputError("Incrementos del solver inconsistentes.")


@dataclass(frozen=True)
class ModalConfig:
    enabled: bool = True
    n_modes: int = 6
    gravity_acceleration: float = 9.80665
    include_live_mass_fraction: float = 0.0

    def validate(self) -> None:
        if self.n_modes < 1:
            raise InputError("Debe solicitarse al menos un modo.")
        if self.gravity_acceleration <= 0:
            raise InputError("La gravedad debe ser positiva.")
        if not (0.0 <= self.include_live_mass_fraction <= 1.0):
            raise InputError("La fracción de masa viva debe estar entre 0 y 1.")


@dataclass(frozen=True)
class ProfessionalConfig:
    """Controls the professional verification and load-case suite."""

    enabled: bool = True
    diagram_points_per_element: int = 21
    run_asymmetric_live_cases: bool = True
    run_ultimate_combination: bool = True
    dead_factor_uls: float = 1.35
    live_factor_uls: float = 1.50
    run_linear_pdelta_comparison: bool = True
    run_benchmarks: bool = True
    equilibrium_tolerance: float = 1.0e-6
    diagram_closure_tolerance: float = 1.0e-3
    mesh_target_error_percent: float = 1.0

    def validate(self) -> None:
        if self.diagram_points_per_element < 5:
            raise InputError("Se requieren al menos 5 puntos por elemento para los diagramas.")
        if self.dead_factor_uls <= 0 or self.live_factor_uls < 0:
            raise InputError("Los factores de combinación deben ser físicamente válidos.")
        if self.equilibrium_tolerance <= 0:
            raise InputError("La tolerancia de equilibrio debe ser positiva.")
        if self.diagram_closure_tolerance <= 0:
            raise InputError("La tolerancia de cierre de diagramas debe ser positiva.")
        if self.mesh_target_error_percent <= 0:
            raise InputError("El error objetivo de malla debe ser positivo.")


@dataclass(frozen=True)
class EngineConfig:
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    cable: CableConfig = field(default_factory=CableConfig)
    loads: LoadConfig = field(default_factory=LoadConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    modal: ModalConfig = field(default_factory=ModalConfig)
    professional: ProfessionalConfig = field(default_factory=ProfessionalConfig)
    sections: dict[str, SectionProperties] = field(default_factory=default_sections)
    rc_material: ElasticMaterial = field(
        default_factory=lambda: ElasticMaterial(
            name="Hormigón armado C35/45",
            E=34_077_000.0,
            nu=0.20,
            gamma=25.0,
            fc_mpa=35.0,
            source="Goyache Palomino (2019), Tabla 5.1, p. 58.",
        )
    )
    pc_material: ElasticMaterial = field(
        default_factory=lambda: ElasticMaterial(
            name="Hormigón pretensado C50/60",
            E=37_278_000.0,
            nu=0.20,
            gamma=25.0,
            fc_mpa=50.0,
            source="Goyache Palomino (2019), Tabla 5.5, p. 60.",
        )
    )

    def validate(self) -> None:
        self.geometry.validate()
        self.cable.validate()
        self.loads.validate()
        self.solver.validate()
        self.modal.validate()
        self.professional.validate()
        for key in ("deck", "antenna", "trestle"):
            if key not in self.sections:
                raise InputError(f"Falta la sección '{key}'.")


def provenance_records() -> list[dict[str, str]]:
    return [
        {
            "Parámetro": "Longitud tablero balanceado",
            "Valor": "171.87 m",
            "Estado": "Documentado",
            "Fuente": "Goyache Palomino (2019), pp. 21-23.",
        },
        {
            "Parámetro": "Altura total antena",
            "Valor": "90.20 m",
            "Estado": "Documentado",
            "Fuente": "Goyache Palomino (2019), pp. 21-23.",
        },
        {
            "Parámetro": "Anclajes de tirantes",
            "Valor": "151.87 m entre anclajes",
            "Estado": "Documentado",
            "Fuente": "Goyache Palomino (2019), pp. 21-23.",
        },
        {
            "Parámetro": "Separación apoyos caballete",
            "Valor": "41.64 m",
            "Estado": "Documentado",
            "Fuente": "Goyache Palomino (2019), p. 21.",
        },
        {
            "Parámetro": "Sección tablero",
            "Valor": "18 m × 4.50 m; losas 0.16 m; seis almas 0.30 m",
            "Estado": "Documentado + simplificación explícita",
            "Fuente": "Goyache Palomino (2019), pp. 24-25 y 60-61.",
        },
        {
            "Parámetro": "Rigidez axial de un tirante",
            "Valor": "EA = 45,758.4 MN",
            "Estado": "Documentado",
            "Fuente": "Rymsza (2021), Tabla 1, DOI 10.3390/app11178098.",
        },
        {
            "Parámetro": "Fuerza de tirante bajo carga permanente",
            "Valor": "19.1 MN por tirante",
            "Estado": "Documentado en informe Wicke, citado por Rymsza",
            "Fuente": "Rymsza (2021), pp. 12-13.",
        },
        {
            "Parámetro": "Carga viva del ejercicio",
            "Valor": "30 kN/m",
            "Estado": "Impuesta por la práctica",
            "Fuente": "Enunciado del usuario.",
        },
        {
            "Parámetro": "Cota de viga inferior del caballete",
            "Valor": "14.85 m en la configuración inicial",
            "Estado": "Reconstruido provisionalmente y editable",
            "Fuente": "Esquema de modelación suministrado por el usuario; debe ajustarse con plano definitivo.",
        },
        {
            "Parámetro": "Secciones constantes equivalentes",
            "Valor": "Aeq e Ieq por equivalencia de flexibilidad",
            "Estado": "Reconstruido analíticamente",
            "Fuente": "Motor Morandi Pro; integra las secciones extremas documentadas.",
        },
    ]
