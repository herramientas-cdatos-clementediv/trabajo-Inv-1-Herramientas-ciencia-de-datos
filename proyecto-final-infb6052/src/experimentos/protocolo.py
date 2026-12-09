"""Protocolo experimental (OE3 y OE4): búsqueda en validación, selección, evaluación en prueba y baselines.

Fases
  busqueda   : por conjunto, d y cabeza, se entrena con cada tasa de la grilla durante épocas_max y 2 semillas de
               búsqueda (distintas de las de evaluación), registrando la validación de cada época. Prueba no se usa.
  seleccion  : por conjunto, d y cabeza se elige (tasa, épocas) con mayor exactitud media de validación; desempate por
               menor pérdida logarítmica de validación y luego por menos épocas. Misma grilla y presupuesto para todas.
  evaluacion : con la configuración fijada, 20 semillas (sintéticos) o 10 (CIFAR-100); prueba se consulta una vez por
               corrida. La semilla s es la misma para las cuatro cabezas: eso permite la Delta pareada.
  baselines  : clase mayoritaria de entrenamiento y regresión logística (scikit-learn) con regularización elegida en
               validación, sobre las mismas características.
Todo queda en datos/registro/corridas.db; los resúmenes CSV en resultados/.

Uso: python -m src.experimentos.protocolo --conjunto sintetico|cifar100 --fase busqueda|seleccion|evaluacion|baselines|todo
"""
import argparse
import inspect
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from src.comun.base import RAIZ, RESULTADOS, cargar_config, registro, version_git
from src.integracion import registro_sqlite as R


def conjuntos(tipo):
    df = R.consultar("SELECT conjunto, ruta, sha256 FROM conjuntos WHERE tipo = ? ORDER BY alpha", (tipo,))
    if df.empty:
        raise RuntimeError(f"no hay conjuntos '{tipo}' registrados: ejecute antes el ETL")
    return df.to_dict("records")


def _trabajo(t):
    """Se ejecuta en un proceso hijo: entrena una corrida y devuelve (descripción, fila, historial)."""
    from src.experimentos.entrenamiento import cargar_conjunto, entrenar
    datos = cargar_conjunto(RAIZ / t["ruta"])
    fila, hist = entrenar(datos, t["cabeza"], t["d"], t["semilla"], t["tasa"], t["epocas"], t["oculta"], t["lote"],
                          radio=t["radio"], con_prueba=t["fase"] == "evaluacion", adam=t["adam"])
    return t, fila, hist


def ejecutar_trabajos(trabajos, log, procesos):
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    git = version_git()
    hechos, t0 = 0, time.time()
    with ProcessPoolExecutor(max_workers=procesos) as ex:
        futuros = [ex.submit(_trabajo, t) for t in trabajos]
        for fut in as_completed(futuros):
            t, fila, hist = fut.result()
            fila.update(fase=t["fase"], conjunto=t["conjunto"], sha256_conjunto=t["sha256"], git=git,
                        config={k: t[k] for k in ("oculta", "lote", "radio", "adam")})
            R.registrar_corrida(fila, hist if t["fase"] == "busqueda" else hist)
            hechos += 1
            if hechos % 50 == 0 or hechos == len(trabajos):
                log.info(f"{hechos}/{len(trabajos)} corridas ({time.time() - t0:.0f} s)")


def base_trabajo(cfg, tipo, fase):
    m = cfg["modelo"]
    return {"fase": fase, "oculta": m["oculta_cifar100" if tipo == "cifar100" else "oculta_sintetico"],
            "lote": m["lote"], "radio": cfg["geometria"]["radio_recorte"], "adam": m["adam"]}


def busqueda(cfg, tipo, log):
    b = cfg["busqueda"]
    ep = b["epocas_max_cifar100" if tipo == "cifar100" else "epocas_max_sintetico"]
    trabajos = [dict(base_trabajo(cfg, tipo, "busqueda"), conjunto=c["conjunto"], ruta=c["ruta"], sha256=c["sha256"],
                     cabeza=cab, d=d, semilla=s, tasa=lr, epocas=ep)
                for c in conjuntos(tipo) for d in cfg["modelo"]["dimensiones"] for cab in cfg["modelo"]["cabezas"]
                for lr in b["tasas"] for s in b["semillas"]]
    log.info(f"búsqueda {tipo}: {len(trabajos)} corridas de {ep} épocas")
    ejecutar_trabajos(trabajos, log, cfg["procesos"])


def seleccion(cfg, tipo, log):
    h = R.consultar("""SELECT c.conjunto, c.d, c.cabeza, c.tasa, c.semilla, h.epoca, h.val_exactitud, h.val_perdida_log
                       FROM historial h JOIN corridas c ON c.id = h.corrida_id
                       JOIN conjuntos j ON j.conjunto = c.conjunto
                       WHERE c.fase = 'busqueda' AND j.tipo = ?""", (tipo,))
    n_sem = len(cfg["busqueda"]["semillas"])
    g = (h.groupby(["conjunto", "d", "cabeza", "tasa", "epoca"])
         .agg(val_exactitud=("val_exactitud", "mean"), val_perdida_log=("val_perdida_log", "mean"),
              n=("semilla", "nunique")).reset_index())
    if (g["n"] != n_sem).any():
        raise RuntimeError("faltan corridas de búsqueda: no se puede seleccionar")
    g = g.sort_values(["conjunto", "d", "cabeza", "val_exactitud", "val_perdida_log", "epoca"],
                      ascending=[True, True, True, False, True, True])
    sel = g.groupby(["conjunto", "d", "cabeza"]).head(1).drop(columns="n").reset_index(drop=True)
    sel = sel.rename(columns={"epoca": "epocas"})
    ruta = RESULTADOS / "busqueda" / f"seleccion_{tipo}.csv"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    sel.to_csv(ruta, index=False)
    log.info(f"selección {tipo}: {len(sel)} configuraciones en {ruta.relative_to(RAIZ)}")
    log.info("tasas elegidas: " + sel["tasa"].value_counts().to_dict().__repr__()
             + f" | épocas: mediana {sel['epocas'].median():.0f}, rango {sel['epocas'].min()}–{sel['epocas'].max()}")
    return sel


def evaluacion(cfg, tipo, log):
    sel = pd.read_csv(RESULTADOS / "busqueda" / f"seleccion_{tipo}.csv")
    info = {c["conjunto"]: c for c in conjuntos(tipo)}
    n = cfg["evaluacion"]["semillas_cifar100" if tipo == "cifar100" else "semillas_sintetico"]
    trabajos = [dict(base_trabajo(cfg, tipo, "evaluacion"), conjunto=r.conjunto, ruta=info[r.conjunto]["ruta"],
                     sha256=info[r.conjunto]["sha256"], cabeza=r.cabeza, d=int(r.d), semilla=s, tasa=float(r.tasa),
                     epocas=int(r.epocas))
                for r in sel.itertuples() for s in range(n)]
    log.info(f"evaluación {tipo}: {len(trabajos)} corridas ({n} semillas por condición)")
    ejecutar_trabajos(trabajos, log, cfg["procesos"])


def _logistica(C):
    from sklearn.linear_model import LogisticRegression
    if "alpha" in inspect.signature(LogisticRegression).parameters:       # scikit-learn >= 1.10
        return LogisticRegression(alpha=1.0 / C, max_iter=3000)
    return LogisticRegression(C=C, max_iter=3000)


def baselines(cfg, tipo, log):
    from src.comun import metricas as M
    from src.experimentos.entrenamiento import cargar_conjunto
    git = version_git()
    for c in conjuntos(tipo):
        D = cargar_conjunto(RAIZ / c["ruta"])
        sup, k = D["superclase"], len(D["superclase"])
        mayor = int(np.bincount(D["ytr"], minlength=k).argmax())
        uno = lambda n: np.tile(np.eye(k)[mayor] * (1 - 1e-6) + 1e-6 / k, (n, 1))
        fila = {"fase": "baseline", "conjunto": c["conjunto"], "cabeza": "mayoritaria", "sha256_conjunto": c["sha256"],
                "git": git, "config": {"clase": mayor}}
        fila.update({f"val_{m}": v for m, v in M.resumen(uno(len(D["yva"])), D["yva"], sup).items()})
        fila.update({f"prueba_{m}": v for m, v in M.resumen(uno(len(D["yte"])), D["yte"], sup).items()})
        R.registrar_corrida(fila)
        mejor = None
        for C in cfg["baselines"]["logistica_C"]:
            t0 = time.perf_counter()
            mod = _logistica(C).fit(D["Xtr"], D["ytr"])
            seg = time.perf_counter() - t0
            acc = M.exactitud(D["yva"], mod.predict(D["Xva"]))
            log.info(f"{c['conjunto']} logística C={C}: validación {acc:.4f} ({seg:.1f} s)")
            if mejor is None or acc > mejor[0]:
                mejor = (acc, C, mod, seg)
        _, C, mod, seg = mejor
        t0 = time.perf_counter()
        pte = mod.predict_proba(D["Xte"])
        fila = {"fase": "baseline", "conjunto": c["conjunto"], "cabeza": "logistica", "parametros": int(mod.coef_.size + mod.intercept_.size),
                "seg_entrenamiento": round(seg, 3), "seg_inferencia": round(time.perf_counter() - t0, 4),
                "sha256_conjunto": c["sha256"], "git": git, "config": {"C": C}}
        fila.update({f"val_{m}": v for m, v in M.resumen(mod.predict_proba(D["Xva"]), D["yva"], sup).items()})
        fila.update({f"prueba_{m}": v for m, v in M.resumen(pte, D["yte"], sup).items()})
        R.registrar_corrida(fila)
        log.info(f"{c['conjunto']}: mayoritaria y logística (C={C}) registradas")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conjunto", required=True, choices=["sintetico", "cifar100"])
    ap.add_argument("--fase", required=True, choices=["busqueda", "seleccion", "evaluacion", "baselines", "todo"])
    a = ap.parse_args()
    cfg = cargar_config()
    R.crear_esquema()
    log = registro(f"protocolo_{a.conjunto}_{a.fase}")
    fases = ["busqueda", "seleccion", "evaluacion", "baselines"] if a.fase == "todo" else [a.fase]
    for f in fases:
        t0 = time.time()
        {"busqueda": busqueda, "seleccion": seleccion, "evaluacion": evaluacion, "baselines": baselines}[f](cfg, a.conjunto, log)
        log.info(f"fase {f} terminada en {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
