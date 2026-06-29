from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
import platform
from typing import Any

import numpy as np
import pandas as pd
import openseespy.opensees as ops


def config_fingerprint(config: Any) -> str:
    """Return a stable SHA-256 fingerprint for a dataclass configuration."""
    payload = json.dumps(asdict(config), sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def runtime_metadata(config: Any, engine_version: str) -> pd.DataFrame:
    try:
        opensees_version = str(ops.version())
    except Exception:
        opensees_version = "No disponible"
    return pd.DataFrame(
        [
            {"Campo": "Motor", "Valor": f"Motor Morandi Pro {engine_version}"},
            {"Campo": "OpenSees", "Valor": opensees_version},
            {"Campo": "Python", "Valor": platform.python_version()},
            {"Campo": "Sistema", "Valor": platform.platform()},
            {"Campo": "Fecha UTC", "Valor": datetime.now(timezone.utc).isoformat()},
            {"Campo": "Huella SHA-256 de entradas", "Valor": config_fingerprint(config)},
            {"Campo": "Unidades internas", "Valor": "kN, m, s, kN/m²"},
        ]
    )


def topology_qa(meta: dict[str, Any], sections: dict[str, Any]) -> pd.DataFrame:
    nodes = meta["nodes"]
    elements = meta["elements"]
    rows: list[dict[str, Any]] = []

    zero_length: list[int] = []
    duplicate_pairs: list[tuple[int, int, int]] = []
    seen: dict[tuple[int, int], int] = {}
    adjacency: dict[int, set[int]] = {int(n): set() for n in nodes}

    for tag, info in elements.items():
        ni, nj = int(info["ni"]), int(info["nj"])
        length = float(info["length"])
        if length <= 1.0e-9:
            zero_length.append(int(tag))
        pair = tuple(sorted((ni, nj)))
        if pair in seen:
            duplicate_pairs.append((seen[pair], int(tag), ni))
        else:
            seen[pair] = int(tag)
        adjacency[ni].add(nj)
        adjacency[nj].add(ni)

    for ni, nj in meta.get("constraint_links", []):
        adjacency[int(ni)].add(int(nj))
        adjacency[int(nj)].add(int(ni))

    connected: set[int] = set()
    if nodes:
        start = next(iter(nodes))
        stack = [start]
        while stack:
            n = stack.pop()
            if n in connected:
                continue
            connected.add(n)
            stack.extend(adjacency[n] - connected)
    disconnected = sorted(set(nodes) - connected)

    intended_duplicates = set(meta.get("hinge_nodes", []))
    isolated = sorted(n for n, nbrs in adjacency.items() if not nbrs and n not in intended_duplicates)

    rows.extend(
        [
            {
                "Control": "Longitudes de elemento",
                "Estado": "OK" if not zero_length else "ERROR",
                "Valor": len(zero_length),
                "Detalle": "Sin elementos de longitud nula" if not zero_length else str(zero_length),
            },
            {
                "Control": "Elementos duplicados",
                "Estado": "OK" if not duplicate_pairs else "ADVERTENCIA",
                "Valor": len(duplicate_pairs),
                "Detalle": "No detectados" if not duplicate_pairs else str(duplicate_pairs),
            },
            {
                "Control": "Conectividad global",
                "Estado": "OK" if not disconnected else "ERROR",
                "Valor": len(disconnected),
                "Detalle": "Grafo estructural conectado" if not disconnected else str(disconnected),
            },
            {
                "Control": "Nodos aislados no intencionales",
                "Estado": "OK" if not isolated else "ERROR",
                "Valor": len(isolated),
                "Detalle": "No detectados" if not isolated else str(isolated),
            },
            {
                "Control": "Nodos",
                "Estado": "INFO",
                "Valor": len(nodes),
                "Detalle": "Número total de nodos",
            },
            {
                "Control": "Elementos",
                "Estado": "INFO",
                "Valor": len(elements),
                "Detalle": "Número total de elementos",
            },
            {
                "Control": "Grados de libertad nominales",
                "Estado": "INFO",
                "Valor": 3 * len(nodes),
                "Detalle": "3 GDL por nodo en el modelo 2D",
            },
        ]
    )

    for key, sec in sections.items():
        slenderness_values: list[float] = []
        radius = math.sqrt(float(sec.I) / float(sec.A_stiffness))
        for info in elements.values():
            if info.get("section") == key and radius > 0:
                slenderness_values.append(float(info["length"]) / radius)
        if slenderness_values:
            rows.append(
                {
                    "Control": f"Esbeltez geométrica L/r · {key}",
                    "Estado": "INFO",
                    "Valor": max(slenderness_values),
                    "Detalle": "Máximo del conjunto; indicador geométrico, no verificación normativa de pandeo.",
                }
            )
    return pd.DataFrame(rows)


def _configure_linear_static() -> None:
    ops.constraints("Plain")
    ops.numberer("RCM")
    try:
        ops.system("UmfPack")
    except Exception:
        ops.system("BandGeneral")
    ops.test("NormDispIncr", 1.0e-12, 50, 0)
    ops.algorithm("Linear")
    ops.integrator("LoadControl", 1.0)
    ops.analysis("Static")


def benchmark_suite() -> pd.DataFrame:
    """Independent elementary benchmarks used as regression tests."""
    rows: list[dict[str, Any]] = []

    # 1) Axial truss: delta = P L / (E A)
    L, E, A, P = 7.0, 200_000_000.0, 0.02, 850.0
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 2)
    ops.node(1, 0.0, 0.0)
    ops.node(2, L, 0.0)
    ops.fix(1, 1, 1)
    ops.fix(2, 0, 1)
    ops.uniaxialMaterial("Elastic", 1, E)
    ops.element("truss", 1, 1, 2, A, 1)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, P, 0.0)
    _configure_linear_static()
    ok = ops.analyze(1)
    numerical = float(ops.nodeDisp(2, 1)) if ok == 0 else math.nan
    analytical = P * L / (E * A)
    error = abs(numerical - analytical) / abs(analytical) * 100.0
    rows.append({"Prueba": "Barra axial", "Magnitud": "Desplazamiento", "Analítico": analytical, "OpenSees": numerical, "Unidad": "m", "Error (%)": error, "Estado": "OK" if error < 1.0e-6 else "ERROR"})

    # 2) Cantilever Euler-Bernoulli: tip deflection and rotation.
    L, E, A, I, P = 4.0, 30_000_000.0, 0.6, 0.08, 120.0
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 3)
    ops.node(1, 0.0, 0.0)
    ops.node(2, L, 0.0)
    ops.fix(1, 1, 1, 1)
    ops.geomTransf("Linear", 1)
    ops.element("elasticBeamColumn", 1, 1, 2, A, E, I, 1)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, 0.0, -P, 0.0)
    _configure_linear_static()
    ok = ops.analyze(1)
    numerical_d = abs(float(ops.nodeDisp(2, 2))) if ok == 0 else math.nan
    numerical_r = abs(float(ops.nodeDisp(2, 3))) if ok == 0 else math.nan
    analytical_d = P * L**3 / (3.0 * E * I)
    analytical_r = P * L**2 / (2.0 * E * I)
    for magnitude, analytical, numerical, unit in [
        ("Flecha de punta", analytical_d, numerical_d, "m"),
        ("Rotación de punta", analytical_r, numerical_r, "rad"),
    ]:
        error = abs(numerical - analytical) / abs(analytical) * 100.0
        rows.append({"Prueba": "Voladizo", "Magnitud": magnitude, "Analítico": analytical, "OpenSees": numerical, "Unidad": unit, "Error (%)": error, "Estado": "OK" if error < 1.0e-5 else "ERROR"})

    # 3) Simply supported beam with UDL: midspan deflection and support reactions.
    L, E, A, I, w = 10.0, 30_000_000.0, 0.8, 0.12, 25.0
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 3)
    ops.node(1, 0.0, 0.0)
    ops.node(2, L / 2.0, 0.0)
    ops.node(3, L, 0.0)
    ops.fix(1, 1, 1, 0)
    ops.fix(3, 0, 1, 0)
    ops.geomTransf("Linear", 1)
    ops.element("elasticBeamColumn", 1, 1, 2, A, E, I, 1)
    ops.element("elasticBeamColumn", 2, 2, 3, A, E, I, 1)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.eleLoad("-ele", 1, "-type", "-beamUniform", -w)
    ops.eleLoad("-ele", 2, "-type", "-beamUniform", -w)
    _configure_linear_static()
    ok = ops.analyze(1)
    ops.reactions()
    numerical_d = abs(float(ops.nodeDisp(2, 2))) if ok == 0 else math.nan
    numerical_r = float(ops.nodeReaction(1, 2)) if ok == 0 else math.nan
    analytical_d = 5.0 * w * L**4 / (384.0 * E * I)
    analytical_r = w * L / 2.0
    for magnitude, analytical, numerical, unit, tol in [
        ("Flecha central", analytical_d, numerical_d, "m", 1.0e-4),
        ("Reacción izquierda", analytical_r, numerical_r, "kN", 1.0e-6),
    ]:
        error = abs(numerical - analytical) / abs(analytical) * 100.0
        rows.append({"Prueba": "Viga biapoyada UDL", "Magnitud": magnitude, "Analítico": analytical, "OpenSees": numerical, "Unidad": unit, "Error (%)": error, "Estado": "OK" if error < tol else "ERROR"})

    ops.wipe()
    return pd.DataFrame(rows)


def quality_grade(
    equilibrium_error: float,
    max_diagram_mismatch: float,
    benchmark_df: pd.DataFrame,
    topology_df: pd.DataFrame,
    equilibrium_tolerance: float,
    diagram_tolerance: float,
) -> pd.DataFrame:
    checks = [
        ("Equilibrio global", equilibrium_error <= equilibrium_tolerance, equilibrium_error, equilibrium_tolerance),
        ("Cierre de diagramas", max_diagram_mismatch <= diagram_tolerance, max_diagram_mismatch, diagram_tolerance),
        ("Benchmarks elementales", bool((benchmark_df["Estado"] == "OK").all()), float(benchmark_df["Error (%)"].max()), "Todas OK"),
        ("Topología", not bool(topology_df["Estado"].isin(["ERROR"]).any()), int((topology_df["Estado"] == "ERROR").sum()), 0),
    ]
    df = pd.DataFrame(
        [
            {"Control": name, "Cumple": ok, "Valor": value, "Límite/objetivo": target}
            for name, ok, value, target in checks
        ]
    )
    score = 100.0 * float(df["Cumple"].mean())
    df.attrs["score"] = score
    return df
