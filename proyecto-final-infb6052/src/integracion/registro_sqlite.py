"""Registro consultable de conjuntos y corridas en SQLite (OE4; reutiliza la persistencia de E4).

Tablas
  conjuntos  : un conjunto procesado por fila (sintético por alfa, CIFAR-100), con delta_rel, tamaños y SHA-256.
  corridas   : una corrida por fila: fase (busqueda | evaluacion | baseline), conjunto, cabeza, d, semilla, tasa,
               épocas, número de parámetros, métricas de validación y prueba, estabilidad, tiempos, versión de Git.
  historial  : métricas por época de cada corrida (pérdida de entrenamiento, exactitud y pérdida de validación).
La clave natural (fase, conjunto, cabeza, d, semilla, tasa, epocas) es única: repetir una corrida la reemplaza.
"""
import json
import sqlite3
from contextlib import closing

from src.comun.base import BASE

ESQUEMA = """
CREATE TABLE IF NOT EXISTS conjuntos (
    conjunto TEXT PRIMARY KEY, tipo TEXT NOT NULL, alpha REAL, ruido REAL, n_clases INTEGER NOT NULL,
    n_entrenamiento INTEGER NOT NULL, n_validacion INTEGER NOT NULL, n_prueba INTEGER NOT NULL,
    n_caracteristicas INTEGER NOT NULL, delta_rel_centroides REAL, delta_rel_prototipos REAL,
    delta_rel_muestras REAL, delta_rel_muestras_de REAL, sha256 TEXT NOT NULL, ruta TEXT NOT NULL,
    registrado TEXT DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS corridas (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fase TEXT NOT NULL CHECK (fase IN ('busqueda', 'evaluacion', 'baseline')),
    conjunto TEXT NOT NULL REFERENCES conjuntos(conjunto), cabeza TEXT NOT NULL, d INTEGER, semilla INTEGER,
    tasa REAL, epocas INTEGER, parametros INTEGER, parametros_cabeza INTEGER,
    val_exactitud REAL, val_f1_macro REAL, val_exactitud_superclase REAL, val_perdida_log REAL,
    prueba_exactitud REAL, prueba_f1_macro REAL, prueba_exactitud_superclase REAL, prueba_perdida_log REAL,
    norma_media REAL, norma_p50 REAL, norma_p90 REAL, frac_norma_sobre_0_99 REAL, lotes_no_finitos INTEGER,
    seg_entrenamiento REAL, seg_inferencia REAL, sha256_conjunto TEXT, git TEXT, config TEXT,
    registrado TEXT DEFAULT (datetime('now')),
    UNIQUE (fase, conjunto, cabeza, d, semilla, tasa, epocas)
);
CREATE TABLE IF NOT EXISTS historial (
    corrida_id INTEGER NOT NULL REFERENCES corridas(id) ON DELETE CASCADE, epoca INTEGER NOT NULL,
    perdida_entrenamiento REAL, val_exactitud REAL, val_perdida_log REAL, PRIMARY KEY (corrida_id, epoca)
);
CREATE INDEX IF NOT EXISTS i_corridas_cond ON corridas (fase, conjunto, d, cabeza);
"""

COLS_CORRIDA = ["fase", "conjunto", "cabeza", "d", "semilla", "tasa", "epocas", "parametros", "parametros_cabeza",
                "val_exactitud", "val_f1_macro", "val_exactitud_superclase", "val_perdida_log",
                "prueba_exactitud", "prueba_f1_macro", "prueba_exactitud_superclase", "prueba_perdida_log",
                "norma_media", "norma_p50", "norma_p90", "frac_norma_sobre_0_99", "lotes_no_finitos",
                "seg_entrenamiento", "seg_inferencia", "sha256_conjunto", "git", "config"]


def conectar(ruta=None):
    ruta = ruta or BASE
    ruta.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(ruta, timeout=60)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def crear_esquema(ruta=None):
    with closing(conectar(ruta)) as con:
        con.executescript(ESQUEMA)
        con.commit()


def registrar_conjunto(fila, ruta=None):
    cols = list(fila)
    with closing(conectar(ruta)) as con:
        con.execute(f"INSERT OR REPLACE INTO conjuntos ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                    [fila[c] for c in cols])
        con.commit()


def validar_corrida(fila):
    """Reglas mínimas antes de persistir: campos obligatorios y métricas en su rango."""
    for c in ("fase", "conjunto", "cabeza"):
        if not fila.get(c):
            raise ValueError(f"falta {c}")
    for c in ("val_exactitud", "val_f1_macro", "val_exactitud_superclase", "prueba_exactitud", "prueba_f1_macro",
              "prueba_exactitud_superclase", "frac_norma_sobre_0_99"):
        v = fila.get(c)
        if v is not None and not (0.0 <= v <= 1.0):
            raise ValueError(f"{c} fuera de [0, 1]: {v}")
    if fila.get("norma_media") is not None and not (0.0 <= fila["norma_media"] < 1.0):
        raise ValueError("norma media fuera de la bola")


def registrar_corrida(fila, historial=None, ruta=None):
    validar_corrida(fila)
    fila = dict(fila)
    if isinstance(fila.get("config"), dict):
        fila["config"] = json.dumps(fila["config"], ensure_ascii=False, sort_keys=True)
    with closing(conectar(ruta)) as con:
        con.execute("DELETE FROM corridas WHERE fase=? AND conjunto=? AND cabeza=? AND d IS ? AND semilla IS ? "
                    "AND tasa IS ? AND epocas IS ?",
                    [fila.get(c) for c in ("fase", "conjunto", "cabeza", "d", "semilla", "tasa", "epocas")])
        cur = con.execute(f"INSERT INTO corridas ({', '.join(COLS_CORRIDA)}) VALUES ({', '.join('?' * len(COLS_CORRIDA))})",
                          [fila.get(c) for c in COLS_CORRIDA])
        if historial:
            con.executemany("INSERT INTO historial VALUES (?, ?, ?, ?, ?)",
                            [(cur.lastrowid, h["epoca"], h["perdida_entrenamiento"], h["val_exactitud"],
                              h["val_perdida_log"]) for h in historial])
        con.commit()
        return cur.lastrowid


def consultar(sql, parametros=(), ruta=None):
    import pandas as pd
    with closing(conectar(ruta)) as con:
        return pd.read_sql_query(sql, con, params=parametros)
