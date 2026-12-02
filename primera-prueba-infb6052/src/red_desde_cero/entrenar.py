"""E1 · Entrenamiento y evaluación del MLP propio sobre Banknote.

1. Verifica gradientes por diferencias finitas, reproduce el ejemplo de la guía y corre la sanidad XOR.
2. Selecciona h y η con la pérdida de validación (búsqueda en grilla; la prueba no se mira).
3. Fija la configuración y evalúa una sola vez el conjunto de prueba reservado.

Uso: python -m src.red_desde_cero.entrenar
"""
import csv
import platform
import sys

from src.comun.base import RESULTADOS, Cronometro, cargar_config, guardar_json, leer_particion, registro
from src.comun.metricas import metricas
from src.red_desde_cero.mlp import MLP
from src.red_desde_cero.verificacion import TOL_ABS, TOL_REL, EPS, caso_guia, comprobar_gradientes, sanidad_xor

SALIDA = RESULTADOS / "e1"


def escribir_csv(ruta, filas):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(filas)


def guardar_predicciones(ruta, ids, y, p, umbral):
    escribir_csv(ruta, [{"id": i, "y": yi, "p": pi, "yhat": int(pi >= umbral)} for i, yi, pi in zip(ids, y, p)])


def entrenar_config(cfg, X, y, Xv, yv, h, eta, semilla):
    e1 = cfg["e1"]
    red = MLP(len(X[0]), h, semilla=semilla)
    with Cronometro() as t:
        res = red.fit(X, y, Xv, yv, eta=eta, lote=e1["lote"], epocas_max=e1["epocas_max"],
                      paciencia=e1["paciencia"], semilla_orden=semilla)
    return red, res, t.segundos


def ejecutar():
    cfg = cargar_config()
    log = registro("e1_red_desde_cero")
    log.info(f"Python {sys.version.split()[0]} en {platform.platform()}; la red usa solo math y random")

    # 1. verificaciones
    filas = comprobar_gradientes()
    escribir_csv(SALIDA / "verificacion_gradientes.csv", filas)
    ok = all(f["ok"] for f in filas)
    log.info(f"Diferencias finitas (ε={EPS}, tol_rel={TOL_REL}, tol_abs={TOL_ABS}): {len(filas)} parámetros, "
             f"error relativo máx {max(f['error_rel'] for f in filas):.2e} → {'OK' if ok else 'FALLA'}")
    if not ok:
        raise AssertionError("La comprobación de gradientes falló")
    guardar_json(caso_guia(), SALIDA / "caso_guia.json")
    xor = sanidad_xor()
    guardar_json(xor, SALIDA / "sanidad_xor.json")
    log.info(f"Sanidad XOR: pérdida {xor['perdida_inicial']:.4f} → {xor['perdida_final']:.4f}, aprende={xor['aprende']}")

    # 2. selección con validación
    ids_tr, X, y = leer_particion("train")
    ids_va, Xv, yv = leer_particion("val")
    umbral = cfg["umbral"]
    sem = cfg["e1"]["semilla_inicializacion"]
    tabla, mejor = [], None
    for h in cfg["e1"]["busqueda"]["h"]:
        for eta in cfg["e1"]["busqueda"]["eta"]:
            red, res, seg = entrenar_config(cfg, X, y, Xv, yv, h, eta, sem)
            pv = red.predict_proba(Xv)
            mv = metricas(yv, [int(p >= umbral) for p in pv])
            fila = {"h": h, "eta": eta, "mejor_epoca": res["mejor_epoca"], "epocas_corridas": len(res["historia"]),
                    "perdida_val": res["mejor_perdida_val"], "accuracy_val": mv["accuracy"], "f1_val": mv["f1"],
                    "segundos": round(seg, 3)}
            tabla.append(fila)
            log.info(f"h={h} η={eta}: pérdida val {fila['perdida_val']:.5f}, acc val {mv['accuracy']:.4f}, "
                     f"época {fila['mejor_epoca']}/{fila['epocas_corridas']}, {seg:.1f}s")
            clave = (res["mejor_perdida_val"], h)          # desempate: red más pequeña
            if mejor is None or clave < mejor[0]:
                mejor = (clave, h, eta, red, res, seg)
    escribir_csv(SALIDA / "seleccion.csv", tabla)
    _, h, eta, red, res, seg = mejor
    config_final = {"d": red.d, "h": h, "eta": eta, "activacion_oculta": "tanh", "salida": "sigmoide",
                    "perdida": "BCE desde logit", "lote": cfg["e1"]["lote"], "epocas_max": cfg["e1"]["epocas_max"],
                    "paciencia": cfg["e1"]["paciencia"], "mejor_epoca": res["mejor_epoca"],
                    "semilla_inicializacion_y_orden": sem, "umbral": umbral,
                    "criterio_seleccion": "mínima BCE de validación; desempate por menor h"}
    guardar_json(config_final, SALIDA / "config_final.json")
    guardar_json(red.parametros(), SALIDA / "parametros.json")
    escribir_csv(SALIDA / "historia.csv", res["historia"])
    log.info(f"Configuración fijada con validación: h={h}, η={eta}, época {res['mejor_epoca']}")

    # 3. evaluación final: una sola consulta a prueba
    ids_te, Xt, yt = leer_particion("test")
    with Cronometro() as t_inf:
        pt = red.predict_proba(Xt)
    pv = red.predict_proba(Xv)
    m_val = metricas(yv, [int(p >= umbral) for p in pv])
    m_test = metricas(yt, [int(p >= umbral) for p in pt])
    guardar_predicciones(SALIDA / "predicciones_val.csv", ids_va, yv, pv, umbral)
    guardar_predicciones(SALIDA / "predicciones_test.csv", ids_te, yt, pt, umbral)
    guardar_json({"validacion": m_val, "prueba": m_test,
                  "tiempos_s": {"entrenamiento": seg, "inferencia_prueba": t_inf.segundos,
                                "inferencia_por_registro_us": 1e6 * t_inf.segundos / len(Xt)},
                  "entorno": {"python": sys.version.split()[0], "plataforma": platform.platform(),
                              "procesador": platform.processor() or platform.machine()}},
                 SALIDA / "metricas.json")
    log.info(f"Prueba (consultada una vez): acc {m_test['accuracy']:.4f}, prec {m_test['precision']:.4f}, "
             f"recall {m_test['recall']:.4f}, F1 {m_test['f1']:.4f}, matriz TP={m_test['TP']} TN={m_test['TN']} "
             f"FP={m_test['FP']} FN={m_test['FN']}")
    from src.red_desde_cero.figuras import generar
    generar()


if __name__ == "__main__":
    ejecutar()
