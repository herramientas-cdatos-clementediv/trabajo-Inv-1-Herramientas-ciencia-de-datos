"""Entrenamiento y evaluación de una corrida (una red, una cabeza, una d, una semilla, una tasa, unas épocas).

La semilla fija la inicialización y el orden de los lotes; los datos y la partición son los del conjunto.
Un lote cuya pérdida o gradiente no es finito no actualiza los parámetros y se cuenta en lotes_no_finitos.
El conjunto de prueba solo se pasa en la fase de evaluación, con la configuración ya fijada.
"""
import time

import numpy as np

from src.comun import metricas as M
from src.modelos.red import Adam, Red, softmax

_CACHE = {}


def cargar_conjunto(ruta):
    """Carga (y cachea por proceso) un .npz procesado; los datos de entrenamiento se pasan a float64."""
    ruta = str(ruta)
    if ruta not in _CACHE:
        z = np.load(ruta, allow_pickle=False)
        _CACHE[ruta] = {k: (z[k].astype(np.float64) if k.startswith("X") else z[k]) for k in z.files}
    return _CACHE[ruta]


def predecir(red, X, lote=4096):
    probs, xs = [], []
    for i in range(0, len(X), lote):
        logits, c = red.adelante(X[i:i + lote])
        probs.append(softmax(logits))
        if c["x"] is not None:
            xs.append(np.linalg.norm(c["x"], axis=1))
    return np.concatenate(probs), (np.concatenate(xs) if xs else None)


def entrenar(datos, cabeza, d, semilla, tasa, epocas, oculta, lote, radio=1.0, con_prueba=False, adam=None,
             devolver_red=False):
    Xtr, ytr, Xva, yva, sup = datos["Xtr"], datos["ytr"], datos["Xva"], datos["yva"], datos["superclase"]
    k = int(len(sup))
    rng = np.random.default_rng(semilla)
    red = Red(Xtr.shape[1], oculta, d, k, cabeza, rng, radio=radio)
    opt = Adam(red.p, tasa, **(adam or {}))
    historial, no_finitos, seg_ent = [], 0, 0.0
    for ep in range(1, epocas + 1):
        t0 = time.perf_counter()
        perm = rng.permutation(len(ytr))
        perdidas = []
        for i in range(0, len(perm), lote):
            idx = perm[i:i + lote]
            with np.errstate(all="ignore"):
                L, g, _ = red.perdida_y_gradientes(Xtr[idx], ytr[idx])
            if not np.isfinite(L) or not all(np.all(np.isfinite(v)) for v in g.values()):
                no_finitos += 1
                continue
            opt.paso(red.p, g)
            perdidas.append(L)
        seg_ent += time.perf_counter() - t0
        with np.errstate(all="ignore"):
            pva, _ = predecir(red, Xva)
        historial.append({"epoca": ep, "perdida_entrenamiento": float(np.mean(perdidas)) if perdidas else float("nan"),
                          "val_exactitud": M.exactitud(yva, pva.argmax(1)), "val_perdida_log": M.perdida_log(pva, yva)})
    fila = {"cabeza": cabeza, "d": d, "semilla": semilla, "tasa": tasa, "epocas": epocas,
            "parametros": red.n_parametros(), "parametros_cabeza": red.n_parametros(solo_cabeza=True),
            "lotes_no_finitos": no_finitos, "seg_entrenamiento": round(seg_ent, 3)}
    with np.errstate(all="ignore"):
        pva, nva = predecir(red, Xva)
    fila.update({f"val_{m}": v for m, v in M.resumen(pva, yva, sup).items()})
    normas = nva
    if con_prueba:
        t0 = time.perf_counter()
        with np.errstate(all="ignore"):
            pte, nte = predecir(red, datos["Xte"])
        fila["seg_inferencia"] = round(time.perf_counter() - t0, 4)
        fila.update({f"prueba_{m}": v for m, v in M.resumen(pte, datos["yte"], sup).items()})
        normas = nte
    if normas is not None:
        fila.update(norma_media=float(normas.mean()), norma_p50=float(np.median(normas)),
                    norma_p90=float(np.quantile(normas, 0.9)), frac_norma_sobre_0_99=float((normas > 0.99).mean()))
    return (fila, historial, red) if devolver_red else (fila, historial)
