"""Utilidades compartidas: rutas del proyecto, configuración, registro y lectura de particiones.

Solo usa la biblioteca estándar, para que E1 pueda importarlo sin romper su restricción.
"""
import csv
import json
import logging
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
CONFIG = RAIZ / "configuracion" / "config.json"
BRUTOS = RAIZ / "datos" / "brutos"
PROCESADOS = RAIZ / "datos" / "procesados"
PARTICIONES = RAIZ / "datos" / "particiones"
RESULTADOS = RAIZ / "resultados"
FIGURAS = RAIZ / "figuras_resultados"
LOGS = RAIZ / "evidencias" / "logs"


def cargar_config():
    with open(CONFIG, encoding="utf-8") as f:
        return json.load(f)


def registro(nombre):
    """Logger que escribe en consola y en evidencias/logs/<nombre>.log (se reemplaza en cada ejecución)."""
    LOGS.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger(nombre)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(name)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(), logging.FileHandler(LOGS / f"{nombre}.log", mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)
    return log


def guardar_json(obj, ruta):
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def leer_json(ruta):
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def leer_particion(nombre):
    """Lee datos/procesados/<nombre>.csv (escalado con parámetros de train).

    Devuelve (ids, X, y) con listas de Python: X es lista de listas de float e y lista de int.
    """
    cfg = cargar_config()
    caracteristicas = cfg["datos"]["caracteristicas"]
    etiqueta = cfg["datos"]["etiqueta"]
    ids, X, y = [], [], []
    with open(PROCESADOS / f"{nombre}.csv", encoding="utf-8", newline="") as f:
        for fila in csv.DictReader(f):
            ids.append(fila["id"])
            X.append([float(fila[c]) for c in caracteristicas])
            y.append(int(fila[etiqueta]))
    return ids, X, y


class Cronometro:
    """Mide tiempo de pared con time.perf_counter."""

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.segundos = time.perf_counter() - self.t0
