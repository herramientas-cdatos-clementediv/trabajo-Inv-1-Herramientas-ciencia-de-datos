"""Matrices de confusión de corridas representativas, reentrenadas de forma determinista desde su semilla.

Las corridas de evaluación no guardan predicciones (solo métricas). Para la matriz de confusión se vuelve a entrenar
la misma configuración con la misma semilla y se comprueba que la exactitud de prueba coincide con la registrada en
SQLite: es a la vez la figura y una prueba de reproducibilidad. Uso: python -m src.analisis.confusion
"""
import numpy as np

import matplotlib.pyplot as plt

from src.comun import metricas as M
from src.comun.base import RAIZ, RESULTADOS, cargar_config, guardar_json, leer_json, registro
from src.comun.estilo import GRIS, NOMBRE, TINTA, aplicar_estilo, dec, guardar
from src.experimentos.entrenamiento import cargar_conjunto, entrenar, predecir
from src.integracion import registro_sqlite as R


def reentrenar(conj, ruta, cabeza, d, semilla, oculta, lote):
    reg = R.consultar("""SELECT tasa, epocas, prueba_exactitud FROM corridas WHERE fase='evaluacion'
                         AND conjunto=? AND cabeza=? AND d=? AND semilla=?""", (conj, cabeza, d, semilla)).iloc[0]
    datos = cargar_conjunto(ruta)
    fila, _, red = entrenar(datos, cabeza, d, semilla, float(reg.tasa), int(reg.epocas), oculta, lote,
                            con_prueba=True, devolver_red=True)
    with np.errstate(all="ignore"):
        prob, _ = predecir(red, datos["Xte"])
    pred = prob.argmax(1)
    return datos, pred, {"conjunto": conj, "cabeza": cabeza, "d": d, "semilla": semilla, "tasa": float(reg.tasa),
                         "epocas": int(reg.epocas), "exactitud_registrada": float(reg.prueba_exactitud),
                         "exactitud_reentrenada": M.exactitud(datos["yte"], pred),
                         "coincide": bool(abs(fila["prueba_exactitud"] - reg.prueba_exactitud) < 1e-12)}


def sintetico(cfg, log):
    filas, fig = [], plt.figure(figsize=(11.5, 5.4), layout="constrained")
    ejes = fig.subplots(1, 2)
    for ax, cab in zip(ejes, ["euclidea", "poincare_recorte"]):
        datos, pred, info = reentrenar("sintetico_a1.000", RAIZ / "datos/procesados/sintetico/alpha_1.000.npz", cab, 4, 0,
                                       cfg["modelo"]["oculta_sintetico"], cfg["modelo"]["lote"])
        mc = M.matriz_confusion(datos["yte"], pred, 27)
        norm = mc / mc.sum(1, keepdims=True)
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for b in (8.5, 17.5):
            ax.axhline(b, color=GRIS, lw=0.7); ax.axvline(b, color=GRIS, lw=0.7)
        sup = datos["superclase"]
        dentro = np.mean(sup[pred[pred != datos["yte"]]] == sup[datos["yte"][pred != datos["yte"]]])
        info["errores_dentro_de_la_superclase"] = float(dentro)
        ax.set_title(f"{NOMBRE[cab]} · exactitud {dec(info['exactitud_reentrenada'])}\n"
                     f"{dentro * 100:.0f} % de los errores caen en la misma superclase", fontsize=9.5, color=TINTA)
        ax.set_xlabel("clase predicha"); ax.set_ylabel("clase real"); ax.grid(False)
        filas.append(info)
    fig.colorbar(im, ax=ejes.tolist(), shrink=0.85, label="fracción de la fila")
    fig.suptitle("α = 1 (árbol), d = 4, semilla 0: matriz de confusión normalizada por fila (prueba, 1 620 imágenes)",
                 fontsize=10, color=TINTA, x=0.02, ha="left")
    guardar(fig, "res_confusion_sintetico")
    return filas


def cifar(cfg, log):
    ruta = RAIZ / "datos/procesados/cifar100/hog.npz"
    sel = RESULTADOS / "busqueda" / "seleccion_cifar100.csv"
    if not (ruta.exists() and sel.exists()):
        return []
    meta = leer_json(RESULTADOS / "etl" / "cifar100_resumen.json")
    ev = R.consultar("""SELECT cabeza, d, AVG(prueba_exactitud) a FROM corridas WHERE fase='evaluacion'
                        AND conjunto='cifar100_hog' GROUP BY cabeza, d ORDER BY a DESC""")
    if ev.empty:
        return []
    mejor = ev.iloc[0]
    datos, pred, info = reentrenar("cifar100_hog", ruta, mejor.cabeza, int(mejor.d), 0, cfg["modelo"]["oculta_cifar100"],
                                   cfg["modelo"]["lote"])
    sup = np.array(meta["superclase_de_cada_clase"])
    ys, ps = sup[datos["yte"]], sup[pred]
    mc = M.matriz_confusion(ys, ps, 20)
    norm = mc / mc.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.6, 6.6), layout="constrained")
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=max(0.5, norm.max()))
    nombres = [n.replace("_", " ") for n in meta["nombres_superclases"]]
    ax.set_xticks(range(20), nombres, rotation=70, ha="right", fontsize=6.5)
    ax.set_yticks(range(20), nombres, fontsize=6.5)
    ax.grid(False); ax.set_xlabel("superclase predicha (a partir de la clase fina)"); ax.set_ylabel("superclase real")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="fracción de la fila")
    info["exactitud_superclase"] = M.exactitud(ys, ps)
    ax.set_title(f"CIFAR-100 HOG · {NOMBRE[mejor.cabeza]}, d = {int(mejor.d)}, semilla 0\n"
                 f"exactitud fina {dec(info['exactitud_reentrenada'])}; de superclase {dec(info['exactitud_superclase'])}",
                 fontsize=9.5, color=TINTA, loc="left")
    guardar(fig, "res_confusion_cifar100")
    return [info]


def ejecutar():
    cfg = cargar_config()
    aplicar_estilo()
    log = registro("confusion")
    filas = sintetico(cfg, log) + cifar(cfg, log)
    for f in filas:
        log.info(f"{f['conjunto']} {f['cabeza']} d={f['d']}: registrada {f['exactitud_registrada']:.4f}, "
                 f"reentrenada {f['exactitud_reentrenada']:.4f} → coincide={f['coincide']}")
    guardar_json(filas, RESULTADOS / "analisis" / "reproduccion_confusion.json")
    if not all(f["coincide"] for f in filas):
        raise SystemExit("la reproducción no coincide con lo registrado")


if __name__ == "__main__":
    ejecutar()
