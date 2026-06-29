from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import json

import pandas as pd


@dataclass
class StageResult:
    name: str
    summary: dict[str, float | int | str]
    nodes: pd.DataFrame
    displacements: pd.DataFrame
    reactions: pd.DataFrame
    deck_end_forces: pd.DataFrame
    deck_diagrams: pd.DataFrame
    member_end_forces: pd.DataFrame
    stays: pd.DataFrame
    equilibrium: pd.DataFrame


@dataclass
class FullResult:
    engine_version: str
    calibrated_initial_stress_kpa: float
    calibration: pd.DataFrame
    geometry: pd.DataFrame
    materials: pd.DataFrame
    sections: pd.DataFrame
    provenance: pd.DataFrame
    dead: StageResult
    service: StageResult
    modal: pd.DataFrame
    modes: pd.DataFrame
    warnings: list[str]
    model_meta: dict[str, Any]
    load_cases: dict[str, StageResult] = field(default_factory=dict)
    envelopes: pd.DataFrame = field(default_factory=pd.DataFrame)
    solver_log: pd.DataFrame = field(default_factory=pd.DataFrame)
    load_ledger: pd.DataFrame = field(default_factory=pd.DataFrame)
    topology_qa: pd.DataFrame = field(default_factory=pd.DataFrame)
    benchmarks: pd.DataFrame = field(default_factory=pd.DataFrame)
    quality: pd.DataFrame = field(default_factory=pd.DataFrame)
    linear_pdelta_comparison: pd.DataFrame = field(default_factory=pd.DataFrame)
    runtime_metadata: pd.DataFrame = field(default_factory=pd.DataFrame)

    def export(self, directory: str | Path) -> Path:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)

        workbook = out / "resultados_motor_morandi.xlsx"
        with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
            self.geometry.to_excel(writer, sheet_name="Geometria", index=False)
            self.materials.to_excel(writer, sheet_name="Materiales", index=False)
            self.sections.to_excel(writer, sheet_name="Secciones", index=False)
            self.provenance.to_excel(writer, sheet_name="Trazabilidad", index=False)
            self.calibration.to_excel(writer, sheet_name="Calibracion_tirantes", index=False)
            self.dead.nodes.to_excel(writer, sheet_name="Nodos", index=False)
            self.dead.displacements.to_excel(writer, sheet_name="Desp_G", index=False)
            self.service.displacements.to_excel(writer, sheet_name="Desp_SERV", index=False)
            self.dead.reactions.to_excel(writer, sheet_name="Reacciones_G", index=False)
            self.service.reactions.to_excel(writer, sheet_name="Reacciones_SERV", index=False)
            self.dead.deck_diagrams.to_excel(writer, sheet_name="Diagramas_G", index=False)
            self.service.deck_diagrams.to_excel(writer, sheet_name="Diagramas_SERV", index=False)
            self.dead.member_end_forces.to_excel(writer, sheet_name="Fuerzas_G", index=False)
            self.service.member_end_forces.to_excel(writer, sheet_name="Fuerzas_SERV", index=False)
            self.dead.stays.to_excel(writer, sheet_name="Tirantes_G", index=False)
            self.service.stays.to_excel(writer, sheet_name="Tirantes_SERV", index=False)
            self.dead.equilibrium.to_excel(writer, sheet_name="Equilibrio_G", index=False)
            self.service.equilibrium.to_excel(writer, sheet_name="Equilibrio_SERV", index=False)
            if not self.envelopes.empty:
                self.envelopes.to_excel(writer, sheet_name="Envolventes", index=False)
            if not self.solver_log.empty:
                self.solver_log.to_excel(writer, sheet_name="Log_solver", index=False)
            if not self.load_ledger.empty:
                self.load_ledger.to_excel(writer, sheet_name="Libro_cargas", index=False)
            if not self.topology_qa.empty:
                self.topology_qa.to_excel(writer, sheet_name="QA_topologia", index=False)
            if not self.benchmarks.empty:
                self.benchmarks.to_excel(writer, sheet_name="Benchmarks", index=False)
            if not self.quality.empty:
                self.quality.to_excel(writer, sheet_name="Control_calidad", index=False)
            if not self.linear_pdelta_comparison.empty:
                self.linear_pdelta_comparison.to_excel(writer, sheet_name="Lineal_vs_PDelta", index=False)
            if not self.runtime_metadata.empty:
                self.runtime_metadata.to_excel(writer, sheet_name="Metadatos", index=False)
            for case_name, case in self.load_cases.items():
                safe = case_name.replace("/", "_")[:20]
                case.summary and pd.DataFrame([case.summary]).to_excel(writer, sheet_name=f"Res_{safe}"[:31], index=False)
            self.modal.to_excel(writer, sheet_name="Modal", index=False)
            self.modes.to_excel(writer, sheet_name="Formas_modales", index=False)

        tables = {
            "geometry": self.geometry,
            "materials": self.materials,
            "sections": self.sections,
            "provenance": self.provenance,
            "calibration": self.calibration,
            "dead_displacements": self.dead.displacements,
            "service_displacements": self.service.displacements,
            "dead_reactions": self.dead.reactions,
            "service_reactions": self.service.reactions,
            "dead_diagrams": self.dead.deck_diagrams,
            "service_diagrams": self.service.deck_diagrams,
            "dead_stays": self.dead.stays,
            "service_stays": self.service.stays,
            "modal": self.modal,
            "envelopes": self.envelopes,
            "solver_log": self.solver_log,
            "load_ledger": self.load_ledger,
            "topology_qa": self.topology_qa,
            "benchmarks": self.benchmarks,
            "quality": self.quality,
            "linear_pdelta_comparison": self.linear_pdelta_comparison,
            "runtime_metadata": self.runtime_metadata,
        }
        for case_name, case in self.load_cases.items():
            tables[f"case_{case_name}_diagrams"] = case.deck_diagrams
            tables[f"case_{case_name}_displacements"] = case.displacements
        for name, table in tables.items():
            table.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")

        payload = {
            "engine_version": self.engine_version,
            "calibrated_initial_stress_kpa": self.calibrated_initial_stress_kpa,
            "dead_summary": self.dead.summary,
            "service_summary": self.service.summary,
            "warnings": self.warnings,
            "model_meta": self.model_meta,
            "load_case_summaries": {name: case.summary for name, case in self.load_cases.items()},
            "quality_score": self.quality.attrs.get("score") if hasattr(self.quality, "attrs") else None,
        }
        (out / "resumen.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return workbook
