"""E4 · Demostración: repetir el flujo sin cambios no duplica datos, y un cambio de entrada actualiza el reporte.

Trabaja en una base y carpeta propias (datos/integracion/demo/) para no tocar la base principal.
  Paso 1: carga las predicciones de E1 y E3.
  Paso 2: repite sin cambios → mismas filas (idempotencia), una carga más en el registro.
  Paso 3: se agrega un archivo de entrada permitido (predicciones del baseline) → el reporte incluye el modelo nuevo.
  Paso 4: se cambia el umbral del reporte a 0,3 → las métricas se recalculan en SQL.

Uso: python -m src.integracion.demo_actualizacion
"""
import shutil

from src.comun.base import RAIZ, RESULTADOS, guardar_json, registro
from src.integracion.pipeline import ejecutar

DEMO = RAIZ / "datos" / "integracion" / "demo"
SALIDA = RESULTADOS / "integracion" / "demo"


def resumen(r):
    return {"observaciones": r["observaciones"], "predicciones": r["predicciones"], "cargas": r["cargas"],
            "umbral": r["umbral"], "observaciones_con_error": r["errores"],
            "metricas": {m["modelo"]: {k: m[k] for k in ("corridas", "accuracy_media", "precision_media", "recall_media",
                                                         "fp_total", "fn_total")} for m in r["metricas"]}}


def ejecutar_demo():
    log = registro("e4_demo_actualizacion")
    origen = RESULTADOS / "comparacion" / "predicciones"
    if DEMO.exists():
        shutil.rmtree(DEMO)
    entrada = DEMO / "entrada"
    entrada.mkdir(parents=True)
    base = DEMO / "demo.db"
    for f in sorted(origen.glob("e[13]_*.csv")):
        shutil.copy2(f, entrada / f.name)

    pasos = {}
    pasos["1_carga_inicial"] = resumen(ejecutar(0.5, entrada, base, SALIDA / "paso_1"))
    pasos["2_repeticion_sin_cambios"] = resumen(ejecutar(0.5, entrada, base, SALIDA / "paso_2"))
    shutil.copy2(origen / "baseline.csv", entrada / "baseline.csv")
    pasos["3_nueva_entrada_baseline"] = resumen(ejecutar(0.5, entrada, base, SALIDA / "paso_3"))
    pasos["4_umbral_0_3"] = resumen(ejecutar(0.3, entrada, base, SALIDA / "paso_4"))

    p1, p2, p3 = pasos["1_carga_inicial"], pasos["2_repeticion_sin_cambios"], pasos["3_nueva_entrada_baseline"]
    comprobaciones = {
        "idempotente_mismas_filas": (p1["observaciones"], p1["predicciones"]) == (p2["observaciones"], p2["predicciones"]),
        "idempotente_mismas_metricas": p1["metricas"] == p2["metricas"],
        "registro_de_cargas_crece": p2["cargas"] == p1["cargas"] + 1,
        "nueva_entrada_agrega_modelo": "baseline" in p3["metricas"] and "baseline" not in p2["metricas"],
        "nueva_entrada_agrega_filas": p3["predicciones"] == p2["predicciones"] + 275,
        "umbral_recalcula_reporte": pasos["4_umbral_0_3"]["umbral"] == 0.3,
        "reportes_distintos_paso_2_y_3": (SALIDA / "paso_2" / "reporte_integracion.md").read_text(encoding="utf-8")
                                         != (SALIDA / "paso_3" / "reporte_integracion.md").read_text(encoding="utf-8"),
    }
    guardar_json({"pasos": pasos, "comprobaciones": comprobaciones}, SALIDA / "evidencia_actualizacion.json")
    for k, v in comprobaciones.items():
        log.info(f"{k}: {'OK' if v else 'FALLA'}")
    if not all(comprobaciones.values()):
        raise AssertionError("La demostración de actualización falló")


if __name__ == "__main__":
    ejecutar_demo()
