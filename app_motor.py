from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from motor_morandi import (
    CableConfig,
    EngineConfig,
    GeometryConfig,
    LoadConfig,
    SolverConfig,
    ProfessionalConfig,
    MorandiEngine,
)
from motor_morandi.engine import AnalysisError
from motor_morandi.plots import (
    deformed_2d, force_diagram, model_3d, stiffness_plot,
    results_3d, element_catalog, element_result_samples,
)
from motor_morandi.sections import (
    CellularDeckInput,
    ElasticMaterial,
    InputError,
    LinearTaperRectangle,
    PiecewiseTaperRectangle,
    SectionProperties,
    TaperSegment,
)

st.set_page_config(page_title="Motor Morandi Pro v6", page_icon="🌉", layout="wide")
st.title("🌉 Motor Morandi Pro v6 · Integrado")
st.caption(
    "OpenSeesPy | Sistema balanceado de la Pila 9 | "
    "Geometría, secciones, materiales y resultados 3D editables"
)
st.info("Motor profesional auditable: entradas editables, casos y combinaciones, envolventes, trazabilidad, benchmarks, control topológico, auditoría del solver y visualización tipo SAP/ETABS.")


def direct_section(
    name: str,
    area: float,
    area_mass: float,
    inertia: float,
    shear_area: float,
    source: str,
) -> SectionProperties:
    return SectionProperties(
        name=name,
        A_stiffness=float(area),
        A_mass=float(area_mass),
        I=float(inertia),
        Av=float(shear_area),
        J=None,
        source=source,
        method="Propiedades equivalentes introducidas directamente por el usuario.",
    )


with st.sidebar:
    st.header("Configuración del análisis")
    st.caption("Modifica los datos y pulsa **Ejecutar análisis**.")

    with st.form("analysis_inputs"):
        with st.expander("⚙️ Solver y cargas", expanded=True):
            deck_mesh = st.number_input(
                "Malla máxima del tablero [m]", 0.25, 8.0, 2.0, 0.25
            )
            live = st.number_input(
                "Carga viva uniforme [kN/m]", 0.0, 300.0, 30.0, 1.0
            )
            additional_dead = st.number_input(
                "Carga muerta adicional [kN/m]", 0.0, 300.0, 0.0, 1.0
            )
            ea_factor = st.number_input(
                "Factor de rigidez EA de tirantes", 0.05, 5.00, 1.00, 0.05
            )
            n_modes = st.number_input("Número de modos", 1, 20, 6, 1)

        with st.expander("🧠 Solver profesional y verificaciones"):
            geometry_non_linearity = st.selectbox(
                "No linealidad geométrica", ["pdelta", "linear"],
                format_func=lambda x: "P-Delta" if x == "pdelta" else "Lineal"
            )
            beam_theory = st.selectbox(
                "Teoría de viga", ["timoshenko", "euler"],
                format_func=lambda x: "Timoshenko (incluye cortante)" if x == "timoshenko" else "Euler-Bernoulli"
            )
            solver_tolerance = st.number_input("Tolerancia del solver", 1.0e-12, 1.0e-4, 1.0e-8, format="%.1e")
            solver_iterations = st.number_input("Iteraciones máximas por paso", 10, 500, 80, 10)
            professional_enabled = st.checkbox("Ejecutar suite profesional completa", value=True)
            asymmetric_cases = st.checkbox("Casos de carga viva asimétrica", value=True)
            ultimate_case = st.checkbox("Combinación mayorada editable", value=True)
            col_g, col_q = st.columns(2)
            with col_g:
                factor_g = st.number_input("Factor G", 0.0, 3.0, 1.35, 0.05)
            with col_q:
                factor_q = st.number_input("Factor Q", 0.0, 3.0, 1.50, 0.05)
            diagram_points = st.number_input("Puntos por elemento para diagramas", 5, 101, 21, 2)
            run_benchmarks = st.checkbox("Ejecutar benchmarks independientes", value=True)
            compare_second_order = st.checkbox("Comparar lineal vs P-Delta", value=True)

        with st.expander("📐 Geometría global"):
            deck_length = st.number_input("Longitud del tablero [m]", 10.0, 400.0, 171.87, 0.01)
            deck_elevation = st.number_input("Elevación del tablero [m]", 1.0, 150.0, 45.0, 0.10)
            pylon_height = st.number_input("Altura de antena [m]", 2.0, 200.0, 90.20, 0.10)
            stay_anchor_spacing = st.number_input("Separación de anclajes [m]", 1.0, 350.0, 151.87, 0.01)
            trestle_support_spacing = st.number_input("Separación de apoyos del caballete [m]", 1.0, 150.0, 41.64, 0.01)
            pylon_base_spacing = st.number_input("Separación de bases de antena [m]", 0.5, 100.0, 24.802, 0.001)
            trestle_base_spacing = st.number_input("Separación de bases del caballete [m]", 0.5, 50.0, 4.50, 0.01)
            trestle_lower_beam_elevation = st.number_input("Cota de la viga inferior del caballete [m]", 0.1, 140.0, 14.85, 0.05)
            gerber_span = st.number_input("Longitud del vano Gerber [m]", 1.0, 100.0, 36.0, 0.10)

        with st.expander("🧱 Sección del tablero"):
            deck_mode = st.selectbox(
                "Definición del tablero",
                ["Celular paramétrico", "Propiedades equivalentes directas"],
            )
            if deck_mode == "Celular paramétrico":
                deck_width = st.number_input("Ancho total [m]", 1.0, 60.0, 18.0, 0.10)
                deck_depth = st.number_input("Canto total [m]", 0.20, 15.0, 4.50, 0.05)
                top_slab = st.number_input("Espesor de losa superior [m]", 0.02, 2.0, 0.16, 0.01)
                bottom_slab = st.number_input("Espesor de losa inferior [m]", 0.02, 2.0, 0.16, 0.01)
                web_thickness = st.number_input("Espesor de almas [m]", 0.02, 2.0, 0.30, 0.01)
                n_webs = st.number_input("Número de almas", 2, 20, 6, 1)
            else:
                deck_A = st.number_input("Área para rigidez A [m²]", 0.001, 500.0, 11.484, 0.001)
                deck_Am = st.number_input("Área para peso [m²]", 0.001, 500.0, 11.484, 0.001)
                deck_I = st.number_input("Inercia I [m⁴]", 0.001, 10000.0, 44.0, 0.01)
                deck_Av = st.number_input("Área de cortante Av [m²]", 0.001, 500.0, 7.524, 0.001)

        with st.expander("🏗️ Sección de la antena"):
            antenna_mode = st.selectbox(
                "Definición de la antena",
                ["Rectangular variable", "Propiedades equivalentes directas"],
            )
            if antenna_mode == "Rectangular variable":
                ant_b0 = st.number_input("Base inicial b₀ [m]", 0.05, 20.0, 0.90, 0.01)
                ant_h0 = st.number_input("Altura inicial h₀ [m]", 0.05, 20.0, 4.50, 0.01)
                ant_b1 = st.number_input("Base final b₁ [m]", 0.05, 20.0, 2.00, 0.01)
                ant_h1 = st.number_input("Altura final h₁ [m]", 0.05, 20.0, 2.965, 0.005)
                ant_shear_ratio = st.number_input("Factor Av/A", 0.05, 1.0, 1.0, 0.05)
            else:
                ant_A = st.number_input("A antena [m²]", 0.001, 500.0, 4.8, 0.001)
                ant_Am = st.number_input("A peso antena [m²]", 0.001, 500.0, 4.8, 0.001)
                ant_I = st.number_input("I antena [m⁴]", 0.001, 10000.0, 4.5, 0.01)
                ant_Av = st.number_input("Av antena [m²]", 0.001, 500.0, 4.8, 0.001)

        with st.expander("🔻 Sección del caballete"):
            trestle_mode = st.selectbox(
                "Definición del caballete",
                ["Variable por dos tramos", "Propiedades equivalentes directas"],
            )
            if trestle_mode == "Variable por dos tramos":
                tr_L1 = st.number_input("Longitud relativa tramo 1 [m]", 0.05, 100.0, 14.35, 0.05)
                tr_b10 = st.number_input("Tramo 1 b₀ [m]", 0.05, 20.0, 1.20, 0.01)
                tr_h10 = st.number_input("Tramo 1 h₀ [m]", 0.05, 20.0, 4.50, 0.01)
                tr_b11 = st.number_input("Tramo 1 b₁ [m]", 0.05, 20.0, 1.20, 0.01)
                tr_h11 = st.number_input("Tramo 1 h₁ [m]", 0.05, 20.0, 4.09, 0.01)
                tr_L2 = st.number_input("Longitud relativa tramo 2 [m]", 0.05, 100.0, 15.13, 0.05)
                tr_b20 = st.number_input("Tramo 2 b₀ [m]", 0.05, 20.0, 1.20, 0.01)
                tr_h20 = st.number_input("Tramo 2 h₀ [m]", 0.05, 20.0, 4.09, 0.01)
                tr_b21 = st.number_input("Tramo 2 b₁ [m]", 0.05, 20.0, 1.20, 0.01)
                tr_h21 = st.number_input("Tramo 2 h₁ [m]", 0.05, 20.0, 2.00, 0.01)
                tr_shear_ratio = st.number_input("Factor Av/A del caballete", 0.05, 1.0, 1.0, 0.05)
            else:
                tr_A = st.number_input("A caballete [m²]", 0.001, 500.0, 3.9, 0.001)
                tr_Am = st.number_input("A peso caballete [m²]", 0.001, 500.0, 3.9, 0.001)
                tr_I = st.number_input("I caballete [m⁴]", 0.001, 10000.0, 3.0, 0.01)
                tr_Av = st.number_input("Av caballete [m²]", 0.001, 500.0, 3.9, 0.001)

        with st.expander("🧪 Material: hormigón armado"):
            rc_name = st.text_input("Nombre RC", "Hormigón armado C35/45")
            rc_E_mpa = st.number_input("E RC [MPa]", 1000.0, 100000.0, 34077.0, 10.0)
            rc_nu = st.number_input("ν RC", 0.0, 0.49, 0.20, 0.01)
            rc_gamma = st.number_input("γ RC [kN/m³]", 0.0, 100.0, 25.0, 0.10)
            rc_fc = st.number_input("f'c RC [MPa]", 1.0, 200.0, 35.0, 1.0)

        with st.expander("🧪 Material: hormigón pretensado"):
            pc_name = st.text_input("Nombre PC", "Hormigón pretensado C50/60")
            pc_E_mpa = st.number_input("E PC [MPa]", 1000.0, 100000.0, 37278.0, 10.0)
            pc_nu = st.number_input("ν PC", 0.0, 0.49, 0.20, 0.01)
            pc_gamma = st.number_input("γ PC [kN/m³]", 0.0, 100.0, 25.0, 0.10)
            pc_fc = st.number_input("f'c PC [MPa]", 1.0, 250.0, 50.0, 1.0)

        with st.expander("🔩 Material y sección de tirantes"):
            physical_stays = st.number_input("Tirantes físicos por lado longitudinal", 1, 8, 2, 1)
            steel_area_cm2 = st.number_input("Área de acero por tirante [cm²]", 0.01, 5000.0, 506.7, 0.10)
            composite_area = st.number_input("Área compuesta por tirante [m²]", 0.001, 20.0, 1.19560, 0.0001)
            composite_EA_mn = st.number_input("EA compuesta por tirante [MN]", 0.1, 500000.0, 45758.4, 1.0)
            steel_E_gpa = st.number_input("E del acero [GPa]", 1.0, 400.0, 180.0, 1.0)
            steel_fu_mpa = st.number_input("Resistencia última fu [MPa]", 1.0, 5000.0, 1700.0, 10.0)
            cable_gamma = st.number_input("γ compuesto del tirante [kN/m³]", 0.0, 100.0, 25.0, 0.10)
            target_dead_mn = st.number_input("Fuerza objetivo bajo G por tirante [MN]", 0.01, 100.0, 19.10, 0.10)
            calibrate = st.checkbox("Calibrar tensión inicial automáticamente", value=True)

        run_button = st.form_submit_button(
            "▶ Ejecutar análisis con estos datos", type="primary", width="stretch"
        )


def make_engine() -> MorandiEngine:
    if deck_mode == "Celular paramétrico":
        deck_section = CellularDeckInput(
            total_width=float(deck_width),
            total_depth=float(deck_depth),
            top_slab=float(top_slab),
            bottom_slab=float(bottom_slab),
            web_thickness=float(web_thickness),
            n_webs=int(n_webs),
            source="Geometría editable en interfaz; valores iniciales basados en Goyache Palomino (2019).",
        ).properties()
    else:
        deck_section = direct_section(
            "Tablero equivalente definido por usuario",
            deck_A,
            deck_Am,
            deck_I,
            deck_Av,
            "Propiedades directas introducidas en la interfaz.",
        )

    if antenna_mode == "Rectangular variable":
        antenna_section = LinearTaperRectangle(
            name="Fuste de antena equivalente editable",
            b0=float(ant_b0),
            h0=float(ant_h0),
            b1=float(ant_b1),
            h1=float(ant_h1),
            source="Sección variable editable; valores iniciales basados en Goyache Palomino (2019).",
            shear_area_ratio=float(ant_shear_ratio),
        ).properties()
    else:
        antenna_section = direct_section(
            "Antena equivalente definida por usuario",
            ant_A,
            ant_Am,
            ant_I,
            ant_Av,
            "Propiedades directas introducidas en la interfaz.",
        )

    if trestle_mode == "Variable por dos tramos":
        trestle_section = PiecewiseTaperRectangle(
            name="Puntal de caballete equivalente editable",
            segments=(
                TaperSegment(float(tr_L1), float(tr_b10), float(tr_h10), float(tr_b11), float(tr_h11)),
                TaperSegment(float(tr_L2), float(tr_b20), float(tr_h20), float(tr_b21), float(tr_h21)),
            ),
            source="Sección variable por tramos editable; valores iniciales basados en Goyache Palomino (2019).",
            shear_area_ratio=float(tr_shear_ratio),
        ).properties()
    else:
        trestle_section = direct_section(
            "Caballete equivalente definido por usuario",
            tr_A,
            tr_Am,
            tr_I,
            tr_Av,
            "Propiedades directas introducidas en la interfaz.",
        )

    geometry = GeometryConfig(
        deck_length=float(deck_length),
        deck_elevation=float(deck_elevation),
        pylon_height=float(pylon_height),
        stay_anchor_spacing=float(stay_anchor_spacing),
        trestle_support_spacing=float(trestle_support_spacing),
        pylon_base_spacing=float(pylon_base_spacing),
        trestle_base_spacing=float(trestle_base_spacing),
        trestle_lower_beam_elevation=float(trestle_lower_beam_elevation),
        gerber_span=float(gerber_span),
        deck_mesh_max=float(deck_mesh),
    )
    loads = LoadConfig(
        live_udl=float(live),
        include_structural_self_weight=True,
        include_cable_self_weight=True,
        include_gerber_dead_reactions=True,
        gerber_dead_reaction_each=3850.0,
        include_gerber_live_reactions=True,
        additional_dead_udl=float(additional_dead),
    )
    cable = CableConfig(
        physical_stays_per_longitudinal_side=int(physical_stays),
        steel_area_per_physical_stay=float(steel_area_cm2) / 10000.0,
        concrete_area_per_physical_stay=max(float(composite_area) - float(steel_area_cm2) / 10000.0, 1.0e-9),
        composite_area_per_physical_stay=float(composite_area),
        composite_EA_per_physical_stay=float(composite_EA_mn) * 1000.0,
        steel_E=float(steel_E_gpa) * 1_000_000.0,
        steel_fu_mpa=float(steel_fu_mpa),
        target_dead_force_per_physical_stay=float(target_dead_mn) * 1000.0,
        target_service_increment_per_physical_stay=6000.0,
        gamma_composite=float(cable_gamma),
        ea_factor=float(ea_factor),
        calibrate_prestress=bool(calibrate),
        calibration_tolerance_kn=5.0,
        calibration_max_iterations=30,
    )
    base = EngineConfig()
    modal = type(base.modal)(**{**base.modal.__dict__, "n_modes": int(n_modes)})
    solver = SolverConfig(
        geometry_non_linearity=geometry_non_linearity,
        beam_theory=beam_theory,
        system="UmfPack",
        constraint_handler="Transformation",
        tolerance=float(solver_tolerance),
        max_iterations=int(solver_iterations),
        initial_step=0.10,
        minimum_step=1.0e-4,
        maximum_step=0.25,
        max_total_attempts=500,
    )
    professional = ProfessionalConfig(
        enabled=bool(professional_enabled),
        diagram_points_per_element=int(diagram_points),
        run_asymmetric_live_cases=bool(asymmetric_cases),
        run_ultimate_combination=bool(ultimate_case),
        dead_factor_uls=float(factor_g),
        live_factor_uls=float(factor_q),
        run_linear_pdelta_comparison=bool(compare_second_order),
        run_benchmarks=bool(run_benchmarks),
        equilibrium_tolerance=1.0e-6,
        diagram_closure_tolerance=1.0e-3,
        mesh_target_error_percent=1.0,
    )
    rc_material = ElasticMaterial(
        name=rc_name,
        E=float(rc_E_mpa) * 1000.0,
        nu=float(rc_nu),
        gamma=float(rc_gamma),
        fc_mpa=float(rc_fc),
        source="Material editable en interfaz; valor inicial documentado.",
    )
    pc_material = ElasticMaterial(
        name=pc_name,
        E=float(pc_E_mpa) * 1000.0,
        nu=float(pc_nu),
        gamma=float(pc_gamma),
        fc_mpa=float(pc_fc),
        source="Material editable en interfaz; valor inicial documentado.",
    )
    config = EngineConfig(
        geometry=geometry,
        cable=cable,
        loads=loads,
        solver=solver,
        modal=modal,
        professional=professional,
        sections={"deck": deck_section, "antenna": antenna_section, "trestle": trestle_section},
        rc_material=rc_material,
        pc_material=pc_material,
    )
    config.validate()
    return MorandiEngine(config)


if run_button or "analysis_result" not in st.session_state:
    try:
        with st.spinner("Reconstruyendo secciones, calibrando tirantes y resolviendo el modelo..."):
            st.session_state.analysis_engine = make_engine()
            st.session_state.analysis_result = st.session_state.analysis_engine.run()
    except (InputError, AnalysisError, ValueError) as exc:
        st.error(f"No se pudo ejecutar el modelo: {exc}")
        st.stop()

engine: MorandiEngine = st.session_state.analysis_engine
result = st.session_state.analysis_result
summary = result.service.summary

c1, c2, c3, c4 = st.columns(4)
c1.metric("Flecha mínima", f"{1000*float(summary['Flecha mínima (m)']):.2f} mm")
c2.metric("|M|max tablero", f"{float(summary['Momento máximo absoluto (kN·m)']):,.0f} kN·m")
c3.metric("Tirante máximo", f"{float(summary['Fuerza máxima por tirante físico (kN)']):,.0f} kN")
c4.metric("Error de equilibrio", f"{float(summary['Error relativo equilibrio']):.2e}")


tabs = st.tabs([
    "🧱 Secciones y materiales",
    "📐 Geometría y modelo",
    "🌐 Resultados 3D",
    "📊 Resultados numéricos",
    "📈 Diagramas 2D",
    "🧪 Rigidez EA",
    "✅ Validación",
    "🧠 Control profesional",
    "📦 Exportar",
])

with tabs[0]:
    st.subheader("Propiedades efectivamente utilizadas")
    st.info(
        "Estas tablas muestran los valores que OpenSees usó en la última ejecución. "
        "Los cambios del panel lateral solo se aplican después de pulsar **Ejecutar análisis con estos datos**."
    )
    st.markdown("#### Secciones constantes equivalentes")
    st.dataframe(result.sections, width="stretch", hide_index=True)
    st.markdown("#### Materiales")
    st.dataframe(result.materials, width="stretch", hide_index=True)

with tabs[1]:
    st.subheader("Geometría y conectividad")
    st.dataframe(result.geometry, width="stretch", hide_index=True)
    st.plotly_chart(model_3d(result, deck_width=float(deck_width) if deck_mode == "Celular paramétrico" else 18.0), width="stretch")
    st.subheader("Catálogo de elementos")
    st.dataframe(element_catalog(result), width="stretch", hide_index=True)
    st.subheader("Trazabilidad")
    st.dataframe(result.provenance, width="stretch", hide_index=True)

with tabs[2]:
    st.subheader("Visualizador 3D de resultados tipo SAP/ETABS")
    st.caption(
        "El modelo resistente sigue siendo 2D agregado. Esta vista replica los resultados en dos planos transversales para inspección 3D interactiva; no convierte el cálculo en un análisis espacial completo."
    )

    controls_1, controls_2, controls_3 = st.columns(3)
    with controls_1:
        stage_3d = st.selectbox(
            "Etapa",
            ["service", "dead"],
            format_func=lambda x: "Servicio G + Q" if x == "service" else "Permanente G",
            key="stage_3d",
        )
        component_3d = st.selectbox(
            "Resultado",
            ["M", "V", "N", "Uy", "U"],
            format_func=lambda x: {
                "M": "Momento flector M",
                "V": "Fuerza cortante V",
                "N": "Fuerza axial N",
                "Uy": "Desplazamiento vertical Uy",
                "U": "Desplazamiento total |U|",
            }[x],
            key="component_3d",
        )
    catalog = element_catalog(result)
    type_options = ["Todos"] + sorted(catalog["Tipo"].unique().tolist())
    with controls_2:
        selected_type = st.selectbox("Grupo de elementos", type_options, key="element_type_3d")
        available = catalog if selected_type == "Todos" else catalog.loc[catalog["Tipo"] == selected_type]
        element_options = ["Todos los elementos del grupo"] + [
            f"{int(row['Elemento'])} · {row['Tipo']}" for _, row in available.iterrows()
        ]
        selected_element_label = st.selectbox("Elemento individual", element_options, key="element_tag_3d")
    with controls_3:
        colorscale = st.selectbox("Escala de colores", ["Turbo", "RdBu", "Viridis", "Plasma", "Jet"], key="colorscale_3d")
        show_colors = st.toggle("Activar mapa de colores", value=True, key="show_colors_3d")
        show_original = st.toggle("Mostrar geometría original", value=True, key="show_original_3d")

    if selected_element_label == "Todos los elementos del grupo":
        selected_tags = available["Elemento"].astype(int).tolist()
    else:
        selected_tags = [int(selected_element_label.split("·", 1)[0].strip())]

    if component_3d in ("M", "V", "N"):
        diagram_scale = st.slider("Escala gráfica del diagrama [m]", 0.5, 40.0, 12.0, 0.5, key="diagram_scale_3d")
        deformation_scale_3d = 1.0
    else:
        deformation_scale_3d = st.slider("Factor de amplificación de la deformada", 1.0, 1000.0, 120.0, 1.0, key="deformation_scale_3d")
        diagram_scale = 1.0

    st.plotly_chart(
        results_3d(
            result,
            stage=stage_3d,
            component=component_3d,
            element_tags=selected_tags,
            diagram_scale=float(diagram_scale),
            deformation_scale=float(deformation_scale_3d),
            deck_width=float(deck_width) if deck_mode == "Celular paramétrico" else 18.0,
            colorscale=colorscale,
            show_color_scale=show_colors,
            show_original=show_original,
        ),
        width="stretch",
    )

    samples = element_result_samples(result, stage_3d, component_3d, selected_tags)
    st.markdown("#### Valores de la selección")
    st.dataframe(samples, width="stretch", hide_index=True)

with tabs[3]:
    case_names = list(result.load_cases.keys()) if result.load_cases else ["G", "G+Q"]
    numeric_case = st.selectbox("Caso de resultados", case_names, index=case_names.index("G+Q") if "G+Q" in case_names else 0)
    stage_data = result.load_cases.get(numeric_case, result.service)
    st.subheader("Tirantes")
    st.dataframe(stage_data.stays, width="stretch", hide_index=True)
    st.subheader("Reacciones")
    st.dataframe(stage_data.reactions, width="stretch", hide_index=True)
    st.subheader("Desplazamientos")
    st.dataframe(stage_data.displacements, width="stretch", hide_index=True)
    st.subheader("Fuerzas de extremo por elemento")
    st.dataframe(stage_data.member_end_forces, width="stretch", hide_index=True)
    st.subheader("Análisis modal")
    st.dataframe(result.modal, width="stretch", hide_index=True)

with tabs[4]:
    diag_stage = st.radio("Etapa del diagrama", ["Servicio", "Permanente"], horizontal=True, key="diag_stage")
    stage_data = result.service if diag_stage == "Servicio" else result.dead
    component = st.radio("Componente", ["N", "V", "M"], horizontal=True, index=2)
    st.plotly_chart(force_diagram(stage_data, component), width="stretch")
    st.plotly_chart(
        deformed_2d(
            result,
            "service" if diag_stage == "Servicio" else "dead",
            scale=st.slider("Escala de deformada 2D", 1.0, 1000.0, 120.0, 1.0),
        ),
        width="stretch",
    )
    st.dataframe(stage_data.deck_diagrams, width="stretch", hide_index=True)

with tabs[5]:
    st.write("Ejecuta varios modelos completos, recalibrando la tensión inicial para cada EA.")
    if st.button("Calcular estudio de rigidez"):
        with st.spinner("Ejecutando análisis paramétrico..."):
            st.session_state.stiffness_study = engine.stiffness_study()
    if "stiffness_study" in st.session_state:
        study = st.session_state.stiffness_study
        st.plotly_chart(stiffness_plot(study), width="stretch")
        st.dataframe(study, width="stretch", hide_index=True)

with tabs[6]:
    st.subheader("Equilibrio global")
    st.dataframe(result.service.equilibrium, width="stretch", hide_index=True)
    st.subheader("Calibración de tirantes")
    st.dataframe(result.calibration, width="stretch", hide_index=True)
    if st.button("Ejecutar convergencia de malla"):
        with st.spinner("Comparando mallas..."):
            st.session_state.mesh_study = engine.mesh_convergence()
    if "mesh_study" in st.session_state:
        st.dataframe(st.session_state.mesh_study, width="stretch", hide_index=True)
    if result.warnings:
        st.subheader("Limitaciones declaradas")
        for warning in result.warnings:
            st.warning(warning)

with tabs[7]:
    st.subheader("Control profesional y auditabilidad")
    q1, q2, q3, q4 = st.columns(4)
    score = result.quality.attrs.get("score", 0.0) if not result.quality.empty else 0.0
    q1.metric("Puntaje QA interno", f"{score:.0f}/100")
    q2.metric("Casos resueltos", len(result.load_cases))
    q3.metric("Intentos del solver", len(result.solver_log))
    q4.metric("Huella de entradas", str(result.runtime_metadata.loc[result.runtime_metadata["Campo"] == "Huella SHA-256 de entradas", "Valor"].iloc[0])[:12] if not result.runtime_metadata.empty else "-")

    st.markdown("#### Casos y combinaciones")
    case_summary = pd.DataFrame([{"Caso": name, **case.summary} for name, case in result.load_cases.items()])
    st.dataframe(case_summary, width="stretch", hide_index=True)

    st.markdown("#### Envolventes del tablero")
    st.dataframe(result.envelopes, width="stretch", hide_index=True)

    st.markdown("#### Control de calidad")
    st.dataframe(result.quality, width="stretch", hide_index=True)
    st.markdown("#### QA de topología")
    st.dataframe(result.topology_qa, width="stretch", hide_index=True)
    st.markdown("#### Benchmarks independientes")
    st.dataframe(result.benchmarks, width="stretch", hide_index=True)
    st.markdown("#### Comparación lineal vs P-Delta")
    st.dataframe(result.linear_pdelta_comparison, width="stretch", hide_index=True)
    st.markdown("#### Libro de cargas")
    st.dataframe(result.load_ledger, width="stretch", hide_index=True)
    st.markdown("#### Auditoría del solver")
    st.dataframe(result.solver_log, width="stretch", hide_index=True)
    st.markdown("#### Metadatos reproducibles")
    st.dataframe(result.runtime_metadata, width="stretch", hide_index=True)

with tabs[8]:
    export_dir = Path("resultados_interfaz")
    workbook = result.export(export_dir)
    st.download_button(
        "Descargar Excel completo",
        data=workbook.read_bytes(),
        file_name="resultados_motor_morandi_v6_profesional.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="stretch",
    )
