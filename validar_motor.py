from motor_morandi import MorandiEngine


def main() -> None:
    result = MorandiEngine().run()

    error_force = float(result.service.summary["Error relativo equilibrio de fuerzas"])
    if error_force > 1.0e-6:
        raise RuntimeError(f"Equilibrio de fuerzas no satisfecho: {error_force:.3e}")

    if (result.service.stays["Fuerza agregada 2D (kN)"] < 0).any():
        raise RuntimeError("Se detectó compresión en un tirante.")

    target = 19_100.0
    dead_force = float(result.dead.stays["Fuerza por tirante físico (kN)"].mean())
    if abs(dead_force - target) > 10.0:
        raise RuntimeError(
            f"Calibración fuera de tolerancia: {dead_force:.2f} kN frente a {target:.2f} kN."
        )

    if result.topology_qa["Estado"].eq("ERROR").any():
        raise RuntimeError("La revisión topológica detectó errores.")

    if not result.benchmarks.empty and not result.benchmarks["Estado"].eq("OK").all():
        raise RuntimeError("Uno o más benchmarks independientes fallaron.")

    expected_cases = {"G", "G+Q", "G+Q_IZQ", "G+Q_DER"}
    missing = expected_cases - set(result.load_cases)
    if missing:
        raise RuntimeError(f"Faltan casos profesionales: {sorted(missing)}")

    if result.envelopes.empty:
        raise RuntimeError("No se generaron envolventes.")

    if result.solver_log.empty or not result.solver_log["Convergió"].all():
        raise RuntimeError("La auditoría del solver contiene pasos no convergidos.")

    score = float(result.quality.attrs.get("score", 0.0))
    if score < 100.0:
        raise RuntimeError(f"Puntaje QA insuficiente: {score:.1f}/100")

    print("VALIDACIÓN PROFESIONAL SUPERADA")
    print(f"Versión del motor: {result.engine_version}")
    print(f"Puntaje QA: {score:.0f}/100")
    print(f"Casos resueltos: {len(result.load_cases)}")
    print(f"Error relativo de equilibrio de fuerzas: {error_force:.3e}")
    print(f"Fuerza media por tirante bajo G: {dead_force:.3f} kN")
    print(f"Flecha mínima de servicio: {1000*float(result.service.summary['Flecha mínima (m)']):.3f} mm")
    print(f"Intentos auditados del solver: {len(result.solver_log)}")


if __name__ == "__main__":
    main()
