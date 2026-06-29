# Motor Morandi Pro v6.0 — Edición profesional auditable

## Alcance

Motor de análisis estructural 2D agregado para el sistema balanceado de la Pila 9 del Viaducto Polcevera. Está orientado al trabajo académico solicitado y a revisión técnica reproducible. No sustituye una memoria de cálculo firmada, un modelo forense completo ni la revisión de un ingeniero estructural responsable.

## Mejoras principales de v6

- Casos: G, G+Q, carga viva en semipuente izquierdo y derecho, y combinación mayorada editable.
- Envolventes de N, V y M con identificación del caso gobernante.
- Auditoría de convergencia paso a paso: algoritmo, incremento, código y norma final.
- Estrategia adaptativa con Newton, KrylovNewton, NewtonLineSearch y ModifiedNewton.
- Control separado de equilibrio de fuerzas y de momentos.
- Libro de cargas con trazabilidad de cada componente.
- QA topológico: longitudes nulas, duplicados, conectividad, nodos aislados, conteo de GDL y esbeltez geométrica informativa.
- Benchmarks independientes contra soluciones analíticas:
  - barra axial;
  - voladizo con carga puntual;
  - viga simplemente apoyada con carga uniforme.
- Comparación lineal vs P-Delta.
- Huella SHA-256 de todas las entradas y metadatos de ejecución.
- Exportación integral a Excel, CSV y JSON.
- Visualización 3D tipo SAP/ETABS de N, V, M y desplazamientos.
- Geometría, secciones, materiales, tirantes, cargas y solver editables desde la interfaz.

## Unidades internas

- Fuerza: kN
- Longitud: m
- Tiempo: s
- Esfuerzo y módulo: kN/m²
- Masa: kN·s²/m

## Inicio

Desde la carpeta del proyecto:

```bat
..\.venv\Scripts\activate
python validar_motor.py
python -m streamlit run app_motor.py
```

La validación predeterminada debe terminar con:

```text
VALIDACIÓN PROFESIONAL SUPERADA
Puntaje QA: 100/100
```

## Archivos centrales

- `motor_morandi/config.py`: datos, opciones del solver y suite profesional.
- `motor_morandi/sections.py`: secciones paramétricas y equivalentes.
- `motor_morandi/engine.py`: construcción, cargas, solución, casos y postproceso.
- `motor_morandi/quality.py`: benchmarks, QA topológico, metadatos y huella de entradas.
- `motor_morandi/plots.py`: diagramas 2D y visualización 3D.
- `motor_morandi/results.py`: almacenamiento y exportación.
- `validar_motor.py`: validación integral de la distribución.
- `tests/`: pruebas de regresión.

## Advertencias técnicas

1. El modelo resistente principal es 2D agregado.
2. Los resultados 3D son una extrusión visual de resultados 2D; no incluyen torsión espacial ni reparto transversal real.
3. La calibración de 19.1 MN por tirante es una referencia documental usada para el modelo académico; no es una medición directa de la Pila 9.
4. La combinación mayorada es editable y no debe presentarse como combinación normativa definitiva sin seleccionar y citar la norma aplicable.
5. La cota y configuración del marco inferior deben confirmarse con los planos originales antes de emitir conclusiones definitivas.
6. No se incluyen todavía fluencia, retracción, pérdidas detalladas de pretensado, etapas constructivas históricas completas, fisuración no lineal o interacción suelo-estructura.
