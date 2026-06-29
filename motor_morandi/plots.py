from __future__ import annotations

from typing import Literal, Iterable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import sample_colorscale

from .results import FullResult, StageResult


COLORS = {
    "tablero": "#404040",
    "antena": "#1d4ed8",
    "caballete": "#16a34a",
    "columna caballete": "#16a34a",
    "diagonal caballete": "#0f766e",
    "viga inferior": "#15803d",
    "montante central": "#15803d",
    "tirante": "#d97706",
}


def _kind_color(kind: str) -> str:
    return COLORS.get(kind, "#374151")


def _stage(result: FullResult, stage: Literal["dead", "service"]) -> StageResult:
    return result.dead if stage == "dead" else result.service


def deformed_2d(
    result: FullResult,
    stage: Literal["dead", "service"] = "service",
    scale: float | None = None,
    show_nodes: bool = True,
) -> go.Figure:
    data = _stage(result, stage)
    meta = result.model_meta
    disp = data.displacements.set_index("Nodo")

    max_disp = float(np.sqrt(disp["Ux (m)"] ** 2 + disp["Uy (m)"] ** 2).max())
    span = max(x for x, _ in meta["nodes"].values()) - min(x for x, _ in meta["nodes"].values())
    if scale is None:
        scale = 1.0 if max_disp <= 0 else min(800.0, max(10.0, 0.06 * span / max_disp))

    fig = go.Figure()
    shown_orig: set[str] = set()
    shown_def: set[str] = set()

    for tag, info in meta["elements"].items():
        ni, nj = info["ni"], info["nj"]
        x1, y1 = meta["nodes"][ni]
        x2, y2 = meta["nodes"][nj]
        kind = info["type"]
        color = _kind_color(kind)

        fig.add_trace(
            go.Scatter(
                x=[x1, x2], y=[y1, y2], mode="lines",
                name=f"Original · {kind}", legendgroup=f"orig-{kind}",
                showlegend=kind not in shown_orig,
                line=dict(width=2, dash="dot", color="rgba(120,120,120,0.65)"),
                hovertemplate=f"<b>{kind}</b><br>Elemento {tag}<br>Geometría original<extra></extra>",
            )
        )
        shown_orig.add(kind)

        ux1, uy1 = float(disp.loc[ni, "Ux (m)"]), float(disp.loc[ni, "Uy (m)"])
        ux2, uy2 = float(disp.loc[nj, "Ux (m)"]), float(disp.loc[nj, "Uy (m)"])
        fig.add_trace(
            go.Scatter(
                x=[x1 + scale * ux1, x2 + scale * ux2],
                y=[y1 + scale * uy1, y2 + scale * uy2],
                mode="lines",
                name=f"Deformado · {kind}", legendgroup=f"def-{kind}",
                showlegend=kind not in shown_def,
                line=dict(width=4, color=color),
                hovertemplate=f"<b>{kind}</b><br>Elemento {tag}<br>Escala {scale:.1f}×<extra></extra>",
            )
        )
        shown_def.add(kind)

    if show_nodes:
        node_df = data.displacements.copy()
        node_df["X def"] = node_df["X (m)"] + scale * node_df["Ux (m)"]
        node_df["Y def"] = node_df["Y (m)"] + scale * node_df["Uy (m)"]
        fig.add_trace(
            go.Scatter(
                x=node_df["X def"], y=node_df["Y def"], mode="markers",
                marker=dict(size=6, color="#111827"), name="Nodos deformados",
                hovertemplate="Nodo %{text}<br>X=%{x:.2f} m<br>Y=%{y:.2f} m<extra></extra>",
                text=node_df["Nodo"],
            )
        )

    fig.update_layout(
        title=f"Forma deformada 2D · {data.name} · escala {scale:.1f}×",
        xaxis_title="X [m]", yaxis_title="Y [m]",
        yaxis=dict(scaleanchor="x", scaleratio=1), height=720,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig


def force_diagram(
    stage_result: StageResult,
    component: Literal["N", "V", "M"] = "M",
) -> go.Figure:
    column = {"N": "N (kN)", "V": "V (kN)", "M": "M (kN·m)"}[component]
    unit = "kN·m" if component == "M" else "kN"
    df = stage_result.deck_diagrams.sort_values("X global (m)").reset_index(drop=True)
    x = df["X global (m)"]
    y = df[column]
    pos = y.clip(lower=0)
    neg = y.clip(upper=0)

    fig = go.Figure()
    fig.add_hline(y=0.0, line_width=1.5, line_color="#111827")
    fig.add_trace(go.Scatter(
        x=x, y=pos, mode="lines", fill="tozeroy",
        line=dict(width=2, color="#dc2626"), fillcolor="rgba(220,38,38,0.35)",
        name=f"{component} positivo",
        hovertemplate=f"X=%{{x:.2f}} m<br>{component}=%{{y:.2f}} {unit}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=x, y=neg, mode="lines", fill="tozeroy",
        line=dict(width=2, color="#2563eb"), fillcolor="rgba(37,99,235,0.35)",
        name=f"{component} negativo",
        hovertemplate=f"X=%{{x:.2f}} m<br>{component}=%{{y:.2f}} {unit}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(width=2, color="#111827"), showlegend=False, hoverinfo="skip"))

    for idx, color, label in [(y.idxmax(), "#dc2626", "Máx."), (y.idxmin(), "#2563eb", "Mín.")]:
        fig.add_trace(go.Scatter(
            x=[x.iloc[idx]], y=[y.iloc[idx]], mode="markers+text",
            marker=dict(size=9, color=color), text=[f"{label}: {y.iloc[idx]:.1f} {unit}"],
            textposition="top center" if y.iloc[idx] >= 0 else "bottom center", name=label,
        ))

    fig.update_layout(
        title=f"Diagrama de {component} del tablero · {stage_result.name}",
        xaxis_title="X [m]", yaxis_title=f"{component} [{unit}]", height=560,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig


def stiffness_plot(study: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=study["Factor EA"], y=study["|M|max tablero (kN·m)"],
        mode="lines+markers", name="|M|max tablero", yaxis="y1",
    ))
    fig.add_trace(go.Scatter(
        x=study["Factor EA"], y=study["Flecha mínima servicio (mm)"],
        mode="lines+markers", name="Flecha mínima", yaxis="y2",
    ))
    fig.update_layout(
        title="Sensibilidad a la rigidez axial de los tirantes",
        xaxis_title="Factor EA", yaxis=dict(title="|M|max [kN·m]"),
        yaxis2=dict(title="Flecha [mm]", overlaying="y", side="right"), height=560,
    )
    return fig


def model_3d(result: FullResult, deck_width: float = 18.0) -> go.Figure:
    meta = result.model_meta
    fig = go.Figure()
    y_planes = (-deck_width / 2.0, deck_width / 2.0)
    shown: set[str] = set()
    for _, info in meta["elements"].items():
        ni, nj = info["ni"], info["nj"]
        x1, z1 = meta["nodes"][ni]
        x2, z2 = meta["nodes"][nj]
        kind = info["type"]
        color = _kind_color(kind)
        width = 7 if kind != "tirante" else 4
        for y in y_planes:
            fig.add_trace(go.Scatter3d(
                x=[x1, x2], y=[y, y], z=[z1, z2], mode="lines",
                name=kind, showlegend=kind not in shown,
                line=dict(width=width, color=color), hovertemplate=f"<b>{kind}</b><extra></extra>",
            ))
            shown.add(kind)

    deck_nodes = [node for node, kind in meta["node_type"].items() if kind == "tablero"]
    deck_z = float(np.median([meta["nodes"][node][1] for node in deck_nodes]))
    x0 = meta["nodes"][meta["deck_end_nodes"][0]][0]
    x1 = meta["nodes"][meta["deck_end_nodes"][1]][0]
    for x in np.linspace(x0, x1, 11):
        fig.add_trace(go.Scatter3d(
            x=[x, x], y=list(y_planes), z=[deck_z, deck_z], mode="lines",
            showlegend=False, line=dict(width=3, color="#999999"), hoverinfo="skip",
        ))
    fig.update_layout(
        title="Representación 3D del modelo agregado",
        scene=dict(
            xaxis_title="Longitud X [m]", yaxis_title="Ancho [m]", zaxis_title="Altura [m]",
            aspectmode="manual", aspectratio=dict(x=3.5, y=1.0, z=1.8),
        ),
        height=700, margin=dict(l=0, r=0, t=40, b=0),
    )
    return fig


def element_catalog(result: FullResult) -> pd.DataFrame:
    rows = []
    for tag, info in sorted(result.model_meta["elements"].items()):
        rows.append({
            "Elemento": int(tag),
            "Tipo": str(info["type"]),
            "Nodo i": int(info["ni"]),
            "Nodo j": int(info["nj"]),
            "Longitud (m)": float(info["length"]),
        })
    return pd.DataFrame(rows)


def _beam_samples(
    result: FullResult,
    stage_data: StageResult,
    tag: int,
    component: Literal["N", "V", "M"],
    n_samples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    meta = result.model_meta
    info = meta["elements"][tag]
    row = stage_data.member_end_forces.loc[stage_data.member_end_forces["Elemento"] == tag]
    if row.empty:
        raise KeyError(f"No hay fuerzas de extremo para el elemento {tag}.")
    r = row.iloc[0]
    L = float(info["length"])
    s = np.linspace(0.0, L, n_samples)
    xi, zi = meta["nodes"][info["ni"]]
    xj, zj = meta["nodes"][info["nj"]]
    x = xi + (xj - xi) * s / L
    z = zi + (zj - zi) * s / L

    N0, N1 = float(r["Ni (kN)"]), float(r["Nj (kN)"])
    V0 = float(r["Vi (kN)"])
    M0 = float(r["Mi (kN·m)"])
    if stage_data.name.startswith("SERVICIO"):
        qy = result.model_meta["load_local_y_dead"].get(tag, 0.0) + result.model_meta["load_local_y_live"].get(tag, 0.0)
    else:
        qy = result.model_meta["load_local_y_dead"].get(tag, 0.0)

    if component == "N":
        values = N0 + (N1 - N0) * s / L
    elif component == "V":
        values = V0 + qy * s
    else:
        values = M0 + V0 * s + 0.5 * qy * s**2
    return x, z, s, values


def _stay_samples(
    result: FullResult,
    stage_data: StageResult,
    tag: int,
    n_samples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    info = result.model_meta["elements"][tag]
    row = stage_data.stays.loc[stage_data.stays["Elemento"] == tag]
    if row.empty:
        raise KeyError(f"No hay resultados del tirante {tag}.")
    force = float(row.iloc[0]["Fuerza agregada 2D (kN)"])
    xi, zi = result.model_meta["nodes"][info["ni"]]
    xj, zj = result.model_meta["nodes"][info["nj"]]
    s = np.linspace(0.0, 1.0, n_samples)
    x = xi + (xj - xi) * s
    z = zi + (zj - zi) * s
    return x, z, s * info["length"], np.full_like(s, force, dtype=float)


def element_result_samples(
    result: FullResult,
    stage: Literal["dead", "service"],
    component: Literal["N", "V", "M", "U", "Uy"],
    element_tags: Iterable[int],
    n_samples: int = 13,
) -> pd.DataFrame:
    data = _stage(result, stage)
    disp = data.displacements.set_index("Nodo")
    rows: list[dict[str, float | int | str]] = []
    for tag in element_tags:
        info = result.model_meta["elements"][int(tag)]
        kind = str(info["type"])
        if component in ("N", "V", "M"):
            if kind == "tirante":
                if component != "N":
                    continue
                x, z, s, values = _stay_samples(result, data, int(tag), n_samples)
            else:
                x, z, s, values = _beam_samples(result, data, int(tag), component, n_samples)
        else:
            ni, nj = info["ni"], info["nj"]
            xi, zi = result.model_meta["nodes"][ni]
            xj, zj = result.model_meta["nodes"][nj]
            L = float(info["length"])
            s = np.linspace(0.0, L, n_samples)
            ratio = s / L
            x = xi + (xj - xi) * ratio
            z = zi + (zj - zi) * ratio
            ux = float(disp.loc[ni, "Ux (m)"]) + (float(disp.loc[nj, "Ux (m)"]) - float(disp.loc[ni, "Ux (m)"])) * ratio
            uy = float(disp.loc[ni, "Uy (m)"]) + (float(disp.loc[nj, "Uy (m)"]) - float(disp.loc[ni, "Uy (m)"])) * ratio
            values = uy if component == "Uy" else np.sqrt(ux**2 + uy**2)
        for xx, zz, ss, vv in zip(x, z, s, values):
            rows.append({"Elemento": int(tag), "Tipo": kind, "x local (m)": float(ss), "X (m)": float(xx), "Z (m)": float(zz), "Valor": float(vv)})
    return pd.DataFrame(rows)


def results_3d(
    result: FullResult,
    stage: Literal["dead", "service"] = "service",
    component: Literal["N", "V", "M", "U", "Uy"] = "M",
    element_tags: Iterable[int] | None = None,
    diagram_scale: float = 12.0,
    deformation_scale: float = 100.0,
    deck_width: float = 18.0,
    colorscale: str = "Turbo",
    show_color_scale: bool = True,
    show_original: bool = True,
    n_samples: int = 13,
) -> go.Figure:
    data = _stage(result, stage)
    meta = result.model_meta
    tags = list(element_tags) if element_tags is not None else list(meta["elements"].keys())
    samples = element_result_samples(result, stage, component, tags, n_samples=n_samples)
    fig = go.Figure()
    y_planes = (-deck_width / 2.0, deck_width / 2.0)

    if show_original:
        shown: set[str] = set()
        for tag in tags:
            info = meta["elements"][int(tag)]
            xi, zi = meta["nodes"][info["ni"]]
            xj, zj = meta["nodes"][info["nj"]]
            kind = info["type"]
            for yy in y_planes:
                fig.add_trace(go.Scatter3d(
                    x=[xi, xj], y=[yy, yy], z=[zi, zj], mode="lines",
                    name=f"Modelo · {kind}", showlegend=kind not in shown,
                    line=dict(color="rgba(80,80,80,0.45)", width=4), hoverinfo="skip",
                ))
                shown.add(kind)

    if samples.empty:
        fig.update_layout(title="No existen resultados para la selección actual.", height=720)
        return fig

    values_all = samples["Valor"].to_numpy(float)
    symmetric = component in ("N", "V", "M", "Uy")
    vmax_abs = max(float(np.max(np.abs(values_all))), 1.0e-12)
    cmin, cmax = (-vmax_abs, vmax_abs) if symmetric else (0.0, float(np.max(values_all)))
    unit = {"N": "kN", "V": "kN", "M": "kN·m", "U": "m", "Uy": "m"}[component]

    if component in ("U", "Uy"):
        disp = data.displacements.set_index("Nodo")
        first_scale = True
        for tag in tags:
            info = meta["elements"][int(tag)]
            ni, nj = info["ni"], info["nj"]
            xi, zi = meta["nodes"][ni]
            xj, zj = meta["nodes"][nj]
            r = np.linspace(0.0, 1.0, n_samples)
            ux = float(disp.loc[ni, "Ux (m)"]) + (float(disp.loc[nj, "Ux (m)"]) - float(disp.loc[ni, "Ux (m)"])) * r
            uy = float(disp.loc[ni, "Uy (m)"]) + (float(disp.loc[nj, "Uy (m)"]) - float(disp.loc[ni, "Uy (m)"])) * r
            x = xi + (xj - xi) * r + deformation_scale * ux
            z = zi + (zj - zi) * r + deformation_scale * uy
            vals = uy if component == "Uy" else np.sqrt(ux**2 + uy**2)
            for yy in y_planes:
                fig.add_trace(go.Scatter3d(
                    x=x, y=np.full_like(x, yy), z=z, mode="lines+markers",
                    name=f"Elemento {tag} · {info['type']}", showlegend=False,
                    line=dict(width=7, color="#111827"),
                    marker=dict(
                        size=4, color=vals, colorscale=colorscale if show_color_scale else None,
                        cmin=cmin, cmax=cmax, showscale=show_color_scale and first_scale,
                        colorbar=dict(title=f"{component} [{unit}]") if show_color_scale and first_scale else None,
                    ),
                    text=[f"Elemento {tag}<br>{component}={v:.6g} {unit}" for v in vals],
                    hovertemplate="%{text}<extra></extra>",
                ))
                first_scale = False
    else:
        first_scale = True
        for tag in tags:
            sdf = samples.loc[samples["Elemento"] == int(tag)].sort_values("x local (m)")
            if sdf.empty:
                continue
            info = meta["elements"][int(tag)]
            x = sdf["X (m)"].to_numpy(float)
            z = sdf["Z (m)"].to_numpy(float)
            vals = sdf["Valor"].to_numpy(float)
            dx = x[-1] - x[0]
            dz = z[-1] - z[0]
            L = max(float(np.hypot(dx, dz)), 1.0e-12)
            nx, nz = -dz / L, dx / L
            offset = diagram_scale * vals / vmax_abs
            xo = x + nx * offset
            zo = z + nz * offset

            for yy in y_planes:
                xv = np.concatenate([x, xo])
                yv = np.full_like(xv, yy)
                zv = np.concatenate([z, zo])
                intensity = np.concatenate([vals, vals])
                n = len(x)
                ii: list[int] = []
                jj: list[int] = []
                kk: list[int] = []
                for k in range(n - 1):
                    ii.extend([k, k])
                    jj.extend([k + 1, n + k + 1])
                    kk.extend([n + k + 1, n + k])
                fig.add_trace(go.Mesh3d(
                    x=xv, y=yv, z=zv, i=ii, j=jj, k=kk,
                    intensity=intensity, intensitymode="vertex",
                    colorscale=colorscale if show_color_scale else [[0, "#7c3aed"], [1, "#7c3aed"]],
                    cmin=cmin, cmax=cmax, opacity=0.78,
                    showscale=show_color_scale and first_scale,
                    colorbar=dict(title=f"{component} [{unit}]") if show_color_scale and first_scale else None,
                    name=f"Elemento {tag} · {info['type']}", showlegend=False,
                    hoverinfo="skip",
                ))
                fig.add_trace(go.Scatter3d(
                    x=xo, y=np.full_like(xo, yy), z=zo, mode="lines+markers",
                    line=dict(width=4, color="#111827"),
                    marker=dict(size=3, color=vals, colorscale=colorscale, cmin=cmin, cmax=cmax, showscale=False),
                    text=[f"Elemento {tag}<br>x={ss:.2f} m<br>{component}={vv:.3f} {unit}" for ss, vv in zip(sdf["x local (m)"], vals)],
                    hovertemplate="%{text}<extra></extra>", showlegend=False,
                ))
                first_scale = False

    title_name = {"N": "Fuerza axial", "V": "Fuerza cortante", "M": "Momento flector", "U": "Desplazamiento total", "Uy": "Desplazamiento vertical"}[component]
    fig.update_layout(
        title=f"{title_name} en 3D · {data.name}",
        scene=dict(
            xaxis_title="Longitud X [m]", yaxis_title="Ancho Y [m]", zaxis_title="Altura Z [m]",
            aspectmode="manual", aspectratio=dict(x=3.5, y=1.0, z=1.8),
        ),
        height=780, margin=dict(l=0, r=0, t=45, b=0),
    )
    return fig
