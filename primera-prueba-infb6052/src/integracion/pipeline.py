"""E4 · Prototipo analítico libre: entrada → validación → persistencia SQLite → consulta → reporte.

Entradas: salidas del ETL (datos/procesados/todos_sin_escalar.csv, datos/particiones/manifiesto.json) y las
predicciones de E1, E3 y el baseline (resultados/comparacion/predicciones/*.csv).
Salidas: base SQLite, tabla de métricas calculada en SQL, figura y reporte Markdown, y registro de cargas.

Política de recarga (idempotente): cada ejecución reemplaza, dentro de una transacción, el contenido de las
tablas de datos con las entradas actuales; la tabla `cargas` acumula una fila por ejecución como registro.
Repetir el flujo con las mismas entradas produce las mismas tablas y el mismo reporte.

Uso:
    python -m src.integracion.pipeline
    python -m src.integracion.pipeline --umbral 0.3 --entrada OTRA_CARPETA --base OTRA_BASE.db --salida OTRA_CARPETA
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.comun.base import PARTICIONES, PROCESADOS, RAIZ, RESULTADOS, cargar_config, leer_json, registro
from src.comun.estilo import COLOR_MODELO, NOMBRE_MODELO, aplicar_estilo

ESQUEMA_OBS = ["id", "linea_original", "varianza", "asimetria", "curtosis", "entropia", "clase", "particion"]
ESQUEMA_PRED = ["id", "y", "p", "yhat"]
PATRON = re.compile(r"^(?P<modelo>e1_propio|e3_sklearn|baseline)(?:_s(?P<semilla>\d+))?\.csv$")

DDL = """
CREATE TABLE IF NOT EXISTS observaciones (
    id TEXT PRIMARY KEY, linea_original INTEGER NOT NULL, varianza REAL, asimetria REAL, curtosis REAL,
    entropia REAL, clase INTEGER NOT NULL CHECK (clase IN (0, 1)),
    particion TEXT NOT NULL CHECK (particion IN ('train', 'val', 'test')));
CREATE TABLE IF NOT EXISTS predicciones (
    modelo TEXT NOT NULL, semilla INTEGER NOT NULL, id TEXT NOT NULL REFERENCES observaciones(id),
    p REAL NOT NULL CHECK (p >= 0 AND p <= 1), PRIMARY KEY (modelo, semilla, id));
CREATE TABLE IF NOT EXISTS cargas (
    n INTEGER PRIMARY KEY AUTOINCREMENT, fecha_utc TEXT NOT NULL, entradas TEXT NOT NULL,
    filas_observaciones INTEGER NOT NULL, filas_predicciones INTEGER NOT NULL, umbral REAL NOT NULL);
"""

CONSULTA_METRICAS = """
WITH conf AS (
  SELECT pr.modelo, pr.semilla,
         SUM(CASE WHEN o.clase = 1 AND pr.p >= :u THEN 1 ELSE 0 END) AS tp,
         SUM(CASE WHEN o.clase = 0 AND pr.p <  :u THEN 1 ELSE 0 END) AS tn,
         SUM(CASE WHEN o.clase = 0 AND pr.p >= :u THEN 1 ELSE 0 END) AS fp,
         SUM(CASE WHEN o.clase = 1 AND pr.p <  :u THEN 1 ELSE 0 END) AS fn
  FROM predicciones pr JOIN observaciones o ON o.id = pr.id
  WHERE o.particion = 'test'
  GROUP BY pr.modelo, pr.semilla)
SELECT modelo, COUNT(*) AS corridas,
       AVG(1.0 * (tp + tn) / (tp + tn + fp + fn)) AS accuracy_media,
       MIN(1.0 * (tp + tn) / (tp + tn + fp + fn)) AS accuracy_min,
       AVG(CASE WHEN tp + fp = 0 THEN 0.0 ELSE 1.0 * tp / (tp + fp) END) AS precision_media,
       AVG(CASE WHEN tp + fn = 0 THEN 0.0 ELSE 1.0 * tp / (tp + fn) END) AS recall_media,
       SUM(fp) AS fp_total, SUM(fn) AS fn_total
FROM conf GROUP BY modelo ORDER BY modelo;
"""

CONSULTA_ERRORES = """
SELECT pr.id, o.clase, pr.modelo, COUNT(*) AS semillas_con_error, ROUND(AVG(pr.p), 4) AS p_media
FROM predicciones pr JOIN observaciones o ON o.id = pr.id
WHERE o.particion = 'test' AND ((pr.p >= :u) <> (o.clase = 1)) AND pr.modelo <> 'baseline'
GROUP BY pr.id, o.clase, pr.modelo ORDER BY semillas_con_error DESC, pr.id;
"""


class ErrorEsquema(ValueError):
    pass


def sha256(ruta):
    return hashlib.sha256(Path(ruta).read_bytes()).hexdigest()


def leer_observaciones(ruta, manifiesto):
    with open(ruta, encoding="utf-8", newline="") as f:
        lector = csv.DictReader(f)
        if lector.fieldnames != ESQUEMA_OBS:
            raise ErrorEsquema(f"{ruta.name}: columnas {lector.fieldnames}, se esperaban {ESQUEMA_OBS}")
        filas = list(lector)
    ids = [r["id"] for r in filas]
    if len(ids) != len(set(ids)):
        raise ErrorEsquema("IDs duplicados en observaciones")
    for r in filas:
        if r["particion"] not in manifiesto["ids"] or r["id"] not in manifiesto["_conjuntos"][r["particion"]]:
            raise ErrorEsquema(f"{r['id']} no coincide con el manifiesto")
    return [(r["id"], int(r["linea_original"]), *[float(r[c]) for c in ESQUEMA_OBS[2:6]], int(r["clase"]), r["particion"])
            for r in filas]


def leer_predicciones(ruta, clases, ids_test):
    m = PATRON.match(ruta.name)
    if not m:
        raise ErrorEsquema(f"Nombre de archivo no reconocido: {ruta.name}")
    with open(ruta, encoding="utf-8", newline="") as f:
        lector = csv.DictReader(f)
        if lector.fieldnames != ESQUEMA_PRED:
            raise ErrorEsquema(f"{ruta.name}: columnas {lector.fieldnames}, se esperaban {ESQUEMA_PRED}")
        filas = list(lector)
    vistos = set()
    salida = []
    for r in filas:
        i, y, p = r["id"], int(r["y"]), float(r["p"])
        if i in vistos:
            raise ErrorEsquema(f"{ruta.name}: ID repetido {i}")
        vistos.add(i)
        if i not in clases:
            raise ErrorEsquema(f"{ruta.name}: ID {i} no existe en observaciones")
        if y != clases[i]:
            raise ErrorEsquema(f"{ruta.name}: etiqueta de {i} no coincide con la del ETL")
        if not (math.isfinite(p) and 0.0 <= p <= 1.0):
            raise ErrorEsquema(f"{ruta.name}: probabilidad inválida en {i}: {p}")
        salida.append((m["modelo"], int(m["semilla"] or 0), i, p))
    if vistos != ids_test:
        raise ErrorEsquema(f"{ruta.name}: no cubre exactamente las {len(ids_test)} observaciones de prueba")
    return salida


def ejecutar(umbral=None, entrada=None, base=None, salida=None):
    cfg = cargar_config()
    log = registro("e4_integracion")
    umbral = cfg["integracion"]["umbral_reporte"] if umbral is None else umbral
    if not 0 < umbral < 1:
        raise ValueError("El umbral debe estar en (0, 1)")
    entrada = Path(entrada) if entrada else RESULTADOS / "comparacion" / "predicciones"
    base = Path(base) if base else RAIZ / cfg["integracion"]["base_datos"]
    salida = Path(salida) if salida else RESULTADOS / "integracion"
    salida.mkdir(parents=True, exist_ok=True)
    base.parent.mkdir(parents=True, exist_ok=True)

    # 1. entrada y validación (nada se escribe si algo falla)
    manifiesto = leer_json(PARTICIONES / "manifiesto.json")
    manifiesto["_conjuntos"] = {k: set(v) for k, v in manifiesto["ids"].items()}
    ruta_obs = PROCESADOS / "todos_sin_escalar.csv"
    obs = leer_observaciones(ruta_obs, manifiesto)
    clases = {o[0]: o[6] for o in obs}
    archivos = sorted(entrada.glob("*.csv"))
    if not archivos:
        raise FileNotFoundError(f"No hay predicciones en {entrada}")
    preds = []
    for a in archivos:
        preds += leer_predicciones(a, clases, manifiesto["_conjuntos"]["test"])
    log.info(f"Validación OK: {len(obs)} observaciones, {len(archivos)} archivos de predicciones, {len(preds)} filas")

    # 2. persistencia idempotente
    entradas = {a.name: sha256(a) for a in [ruta_obs, *archivos]}
    with closing(sqlite3.connect(base)) as con, con:
        con.executescript(DDL)
        con.execute("DELETE FROM predicciones")
        con.execute("DELETE FROM observaciones")
        con.executemany("INSERT INTO observaciones VALUES (?, ?, ?, ?, ?, ?, ?, ?)", obs)
        con.executemany("INSERT INTO predicciones VALUES (?, ?, ?, ?)", preds)
        con.execute("INSERT INTO cargas (fecha_utc, entradas, filas_observaciones, filas_predicciones, umbral) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                     json.dumps(entradas, sort_keys=True), len(obs), len(preds), umbral))
        n_obs = con.execute("SELECT COUNT(*) FROM observaciones").fetchone()[0]
        n_pred = con.execute("SELECT COUNT(*) FROM predicciones").fetchone()[0]
        n_cargas = con.execute("SELECT COUNT(*) FROM cargas").fetchone()[0]
        # 3. consulta
        con.row_factory = sqlite3.Row
        met = [dict(r) for r in con.execute(CONSULTA_METRICAS, {"u": umbral})]
        err = [dict(r) for r in con.execute(CONSULTA_ERRORES, {"u": umbral})]
    log.info(f"SQLite: {n_obs} observaciones, {n_pred} predicciones, {n_cargas} cargas registradas")

    # 4. reporte
    with open(salida / "metricas_sql.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(met[0].keys()), lineterminator="\n"); w.writeheader(); w.writerows(met)
    with open(salida / "errores_sql.csv", "w", encoding="utf-8", newline="") as f:
        campos = ["id", "clase", "modelo", "semillas_con_error", "p_media"]
        w = csv.DictWriter(f, fieldnames=campos, lineterminator="\n"); w.writeheader(); w.writerows(err)
    figura(met, umbral, salida / "reporte_integracion.png")
    lineas = [f"# Reporte de integración (umbral = {umbral})", "",
              f"Base: `{base.relative_to(RAIZ) if base.is_relative_to(RAIZ) else base.name}` · "
              f"{n_obs} observaciones · {n_pred} predicciones · carga n.º {n_cargas}", "",
              "| modelo | corridas | accuracy media | accuracy mínima | precisión media | recall media | FP totales | FN totales |",
              "|---|---|---|---|---|---|---|---|"]
    lineas += [f"| {m['modelo']} | {m['corridas']} | {m['accuracy_media']:.4f} | {m['accuracy_min']:.4f} | "
               f"{m['precision_media']:.4f} | {m['recall_media']:.4f} | {m['fp_total']} | {m['fn_total']} |" for m in met]
    lineas += ["", f"Observaciones de prueba con al menos un error (sin baseline): {len({e['id'] for e in err})}", ""]
    lineas += [f"- {e['id']} (clase {e['clase']}): {e['modelo']} falla en {e['semillas_con_error']} semilla(s), p media {e['p_media']}"
               for e in err[:15]]
    lineas += ["", "![Accuracy por modelo](reporte_integracion.png)", ""]
    (salida / "reporte_integracion.md").write_text("\n".join(lineas), encoding="utf-8")
    log.info(f"Reporte en {salida.name}/reporte_integracion.md: "
             + "; ".join(f"{m['modelo']} acc {m['accuracy_media']:.4f}" for m in met))
    return {"observaciones": n_obs, "predicciones": n_pred, "cargas": n_cargas, "metricas": met,
            "errores": len({e["id"] for e in err}), "umbral": umbral}


def figura(met, umbral, ruta):
    aplicar_estilo()
    fig, ax = plt.subplots(figsize=(6, 3.2))
    nombres = [NOMBRE_MODELO.get(m["modelo"], m["modelo"]) for m in met]
    vals = [m["accuracy_media"] for m in met]
    barras = ax.barh(nombres, vals, color=[COLOR_MODELO.get(m["modelo"], "#888") for m in met])
    ax.bar_label(barras, labels=[f"{v:.4f}" for v in vals], padding=3, fontsize=9)
    ax.set_xlim(0, 1.12); ax.set_xlabel("accuracy media en prueba (calculada en SQL)")
    ax.set_title(f"Reporte del prototipo SQLite · umbral {umbral}")
    fig.tight_layout(); fig.savefig(ruta, dpi=160); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--umbral", type=float)
    ap.add_argument("--entrada", help="carpeta con CSV de predicciones (por defecto, las de la comparación)")
    ap.add_argument("--base", help="ruta de la base SQLite")
    ap.add_argument("--salida", help="carpeta del reporte")
    a = ap.parse_args()
    ejecutar(a.umbral, a.entrada, a.base, a.salida)
