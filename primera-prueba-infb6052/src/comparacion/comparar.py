"""E3 · Comparación pareada entre E1 (MLP propio), E3 (MLPClassifier) y un baseline de clase mayoritaria.

Protocolo común: mismo manifiesto (IDs), mismo escalado ajustado en train, misma clase positiva (1), mismo
umbral (0,5) y la misma función de métricas. Las configuraciones ya están fijadas con validación por
`src.red_desde_cero.entrenar` y `src.comparacion.sklearn_mlp`; aquí solo cambia la semilla, que controla la
inicialización y el orden de los lotes (la partición es la misma en todas las semillas).

Uso: python -m src.comparacion.comparar
"""
import csv
import statistics
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from src.comparacion.sklearn_mlp import ajustar, construir, proba_positiva
from src.comun.base import RESULTADOS, Cronometro, cargar_config, guardar_json, leer_json, leer_particion, registro
from src.comun.estilo import COLOR_MODELO, NOMBRE_MODELO, aplicar_estilo, guardar_figura
from src.comun.metricas import metricas, perdida_logaritmica, predecir_con_umbral
from src.red_desde_cero.mlp import MLP

SALIDA = RESULTADOS / "comparacion"


def guardar_pred(nombre, ids, y, p, umbral):
    (SALIDA / "predicciones").mkdir(parents=True, exist_ok=True)
    with open(SALIDA / "predicciones" / f"{nombre}.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["id", "y", "p", "yhat"])
        w.writerows([i, a, b, int(b >= umbral)] for i, a, b in zip(ids, y, p))


def ejecutar():
    cfg = cargar_config()
    log = registro("e3_comparacion")
    umbral = cfg["umbral"]
    c1 = leer_json(RESULTADOS / "e1" / "config_final.json")
    c3 = leer_json(RESULTADOS / "e3" / "config_final.json")
    with Cronometro() as t_prep:
        _, X, y = leer_particion("train")
        _, Xv, yv = leer_particion("val")
        ids_te, Xt, yt = leer_particion("test")
    log.info(f"Preparación (lectura de particiones ya escaladas): {t_prep.segundos:.4f}s")
    log.info(f"E1 fijo: h={c1['h']}, η={c1['eta']}; E3 fijo: {c3['hidden_layer_sizes']}, lr={c3['learning_rate_init']}")

    filas = []
    mayoritaria = Counter(y).most_common(1)[0][0]
    p_base = [float(mayoritaria)] * len(Xt)          # probabilidad 0 o 1 según la clase mayoritaria de train
    mb = metricas(yt, predecir_con_umbral([min(max(p, 1e-9), 1 - 1e-9) for p in p_base], umbral))
    filas.append({"modelo": "baseline", "semilla": "-", **{k: mb[k] for k in ("accuracy", "precision", "recall", "f1", "TP", "TN", "FP", "FN")},
                  "perdida_log": perdida_logaritmica(yt, p_base), "seg_entrenamiento": 0.0, "seg_inferencia": 0.0,
                  "iteraciones": 0, "advertencias": "; ".join(mb["advertencias"])})
    guardar_pred("baseline", ids_te, yt, p_base, umbral)
    log.info(f"Baseline (clase mayoritaria de train = {mayoritaria}): acc {mb['accuracy']:.4f}, advertencias {mb['advertencias']}")

    for s in cfg["comparacion"]["semillas"]:
        red = MLP(len(X[0]), c1["h"], semilla=s)
        with Cronometro() as t:
            res = red.fit(X, y, Xv, yv, eta=c1["eta"], lote=c1["lote"], epocas_max=c1["epocas_max"],
                          paciencia=c1["paciencia"], semilla_orden=s)
        with Cronometro() as ti:
            p1 = red.predict_proba(Xt)
        m1 = metricas(yt, predecir_con_umbral(p1, umbral))
        filas.append({"modelo": "e1_propio", "semilla": s, **{k: m1[k] for k in ("accuracy", "precision", "recall", "f1", "TP", "TN", "FP", "FN")},
                      "perdida_log": perdida_logaritmica(yt, p1), "seg_entrenamiento": t.segundos,
                      "seg_inferencia": ti.segundos, "iteraciones": len(res["historia"]), "advertencias": ""})
        guardar_pred(f"e1_propio_s{s}", ids_te, yt, p1, umbral)

        mod = construir(cfg, c3["hidden_layer_sizes"], c3["learning_rate_init"], s)
        seg, adv = ajustar(mod, X, y)
        with Cronometro() as ti:
            p3 = proba_positiva(mod, Xt)
        m3 = metricas(yt, predecir_con_umbral(p3, umbral))
        filas.append({"modelo": "e3_sklearn", "semilla": s, **{k: m3[k] for k in ("accuracy", "precision", "recall", "f1", "TP", "TN", "FP", "FN")},
                      "perdida_log": perdida_logaritmica(yt, p3), "seg_entrenamiento": seg, "seg_inferencia": ti.segundos,
                      "iteraciones": mod.n_iter_, "advertencias": "; ".join(adv)})
        guardar_pred(f"e3_sklearn_s{s}", ids_te, yt, p3, umbral)
        log.info(f"semilla {s}: E1 acc {m1['accuracy']:.4f} logloss {filas[-2]['perdida_log']:.5f} ({t.segundos:.1f}s) | "
                 f"E3 acc {m3['accuracy']:.4f} logloss {filas[-1]['perdida_log']:.5f} ({seg:.2f}s)")

    SALIDA.mkdir(parents=True, exist_ok=True)
    with open(SALIDA / "metricas_por_semilla.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()), lineterminator="\n")
        w.writeheader(); w.writerows(filas)

    # resumen y pruebas pareadas
    resumen = {"preparacion_s": t_prep.segundos, "semillas": cfg["comparacion"]["semillas"], "modelos": {}}
    for mod in ("e1_propio", "e3_sklearn", "baseline"):
        fs = [f for f in filas if f["modelo"] == mod]
        resumen["modelos"][mod] = {k: {"media": statistics.fmean(f[k] for f in fs),
                                       "de": statistics.stdev(f[k] for f in fs) if len(fs) > 1 else 0.0,
                                       "min": min(f[k] for f in fs), "max": max(f[k] for f in fs)}
                                   for k in ("accuracy", "precision", "recall", "f1", "perdida_log", "seg_entrenamiento", "seg_inferencia", "iteraciones")}
    e1 = [f for f in filas if f["modelo"] == "e1_propio"]
    e3 = [f for f in filas if f["modelo"] == "e3_sklearn"]
    pareado = {}
    for k in ("accuracy", "perdida_log", "seg_entrenamiento"):
        dif = [a[k] - b[k] for a, b in zip(e1, e3)]
        if all(abs(d) < 1e-15 for d in dif):
            pareado[k] = {"diferencias": dif, "wilcoxon": None, "nota": "todas las diferencias son cero"}
        else:
            r = stats.wilcoxon(dif, zero_method="wilcox")
            pareado[k] = {"diferencias": dif, "media_dif": statistics.fmean(dif), "wilcoxon_estadistico": float(r.statistic),
                          "wilcoxon_p": float(r.pvalue)}
    # McNemar exacto con la semilla 0 (errores discordantes sobre las mismas observaciones de prueba)
    def errores(nombre):
        with open(SALIDA / "predicciones" / f"{nombre}.csv", encoding="utf-8") as f:
            return [int(r["yhat"]) != int(r["y"]) for r in csv.DictReader(f)]
    a, b = errores("e1_propio_s0"), errores("e3_sklearn_s0")
    n01 = sum(1 for x, z in zip(a, b) if not x and z)
    n10 = sum(1 for x, z in zip(a, b) if x and not z)
    pareado["mcnemar_semilla_0"] = {"solo_E1_falla": n10, "solo_E3_falla": n01,
                                    "p_exacto": float(stats.binomtest(n10, n10 + n01).pvalue) if n10 + n01 else None}
    resumen["pareado_E1_menos_E3"] = pareado
    guardar_json(resumen, SALIDA / "resumen.json")
    log.info(f"E1: acc {resumen['modelos']['e1_propio']['accuracy']['media']:.4f} ± {resumen['modelos']['e1_propio']['accuracy']['de']:.4f}, "
             f"logloss {resumen['modelos']['e1_propio']['perdida_log']['media']:.5f}; "
             f"E3: acc {resumen['modelos']['e3_sklearn']['accuracy']['media']:.4f} ± {resumen['modelos']['e3_sklearn']['accuracy']['de']:.4f}, "
             f"logloss {resumen['modelos']['e3_sklearn']['perdida_log']['media']:.5f}")
    log.info(f"Pareado E1−E3: {({k: v.get('wilcoxon_p', v.get('p_exacto')) for k, v in pareado.items()})}")
    figuras(filas, resumen)


def figuras(filas, resumen):
    aplicar_estilo()
    modelos = ["e1_propio", "e3_sklearn"]
    fig, ejes = plt.subplots(1, 3, figsize=(11, 3.4))
    for e, k, tit in zip(ejes, ("accuracy", "f1", "perdida_log"), ("accuracy en prueba", "F1 en prueba", "pérdida logarítmica en prueba")):
        for j, mod in enumerate(modelos):
            v = [f[k] for f in filas if f["modelo"] == mod]
            x = j + np.linspace(-0.12, 0.12, len(v))
            e.scatter(x, v, color=COLOR_MODELO[mod], s=22, alpha=0.8)
            e.errorbar(j + 0.28, np.mean(v), yerr=np.std(v, ddof=1), fmt="o", color=COLOR_MODELO[mod], capsize=4, ms=6)
        base = [f[k] for f in filas if f["modelo"] == "baseline"][0]
        if k != "perdida_log":
            e.axhline(base, color=COLOR_MODELO["baseline"], ls="--", lw=1)
            e.text(1.45, base, " baseline", va="center", fontsize=8, color=COLOR_MODELO["baseline"])
        e.set_xticks([0, 1], [NOMBRE_MODELO[m] for m in modelos], fontsize=8)
        e.set_xlim(-0.5, 1.8); e.set_title(tit)
    ejes[2].set_yscale("log")
    fig.suptitle("E1 vs E3 en las mismas 275 observaciones de prueba, 10 semillas (puntos) y media ± DE", y=1.03)
    guardar_figura(fig, "e3_comparacion_metricas")

    fig, ejes = plt.subplots(1, 2, figsize=(9, 3.3))
    for e, k, tit in zip(ejes, ("seg_entrenamiento", "seg_inferencia"), ("entrenamiento", "inferencia sobre prueba (275 registros)")):
        datos = [[f[k] for f in filas if f["modelo"] == m] for m in modelos]
        bp = e.boxplot(datos, tick_labels=[NOMBRE_MODELO[m] for m in modelos], widths=0.5, patch_artist=True)
        for caja, m in zip(bp["boxes"], modelos):
            caja.set_facecolor(COLOR_MODELO[m]); caja.set_alpha(0.6)
        e.set_yscale("log"); e.set_ylabel("segundos (escala log)"); e.set_title(f"Tiempo de {tit}")
        e.tick_params(axis="x", labelsize=8)
    fig.suptitle("Tiempos en el mismo equipo (10 semillas); no generalizan a otro hardware", y=1.03)
    guardar_figura(fig, "e3_tiempos")

    from src.red_desde_cero.figuras import matriz
    fig, ejes = plt.subplots(1, 3, figsize=(10.5, 3.4))
    for e, (mod, nombre) in zip(ejes, (("e1_propio", "E1 · semilla 0"), ("e3_sklearn", "E3 · semilla 0"), ("baseline", "Baseline mayoritario"))):
        f = next(f for f in filas if f["modelo"] == mod and f["semilla"] in (0, "-"))
        matriz(e, f, nombre)
    guardar_figura(fig, "e3_matrices_confusion")

    curva = leer_json(RESULTADOS / "e3" / "curva_perdida.json")["loss_curve"]
    import pandas as pd
    h1 = pd.read_csv(RESULTADOS / "e1" / "historia.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    ax.plot(h1.epoca, h1.perdida_train, color=COLOR_MODELO["e1_propio"], lw=1.8, label="E1 · BCE de entrenamiento (SGD por mini-lotes)")
    ax.plot(range(1, len(curva) + 1), curva, color=COLOR_MODELO["e3_sklearn"], lw=1.8, label="E3 · loss_curve_ (Adam, incluye L2 α=1e-4)")
    ax.set_yscale("log"); ax.set_xlabel("época / iteración"); ax.set_ylabel("pérdida de entrenamiento (log)")
    ax.set_title("Curvas de entrenamiento de las configuraciones elegidas (semilla 0)")
    ax.legend(frameon=False, fontsize=8)
    guardar_figura(fig, "e3_curvas_entrenamiento")


if __name__ == "__main__":
    ejecutar()
