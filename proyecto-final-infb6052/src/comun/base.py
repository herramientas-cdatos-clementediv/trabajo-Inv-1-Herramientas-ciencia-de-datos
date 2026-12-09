"""Utilidades compartidas: rutas relativas a la raíz, configuración, registro (logs), JSON y hashes."""
import hashlib
import json
import logging
import subprocess
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
CONFIG = RAIZ / "configuracion" / "config.json"
DATOS = RAIZ / "datos"
BRUTOS = DATOS / "brutos"
PROCESADOS = DATOS / "procesados"
PARTICIONES = DATOS / "particiones"
BASE = DATOS / "registro" / "corridas.db"
RESULTADOS = RAIZ / "resultados"
FIGURAS = RAIZ / "resultados" / "figuras"
LOGS = RAIZ / "evidencias" / "logs"


def cargar_config():
    with open(CONFIG, encoding="utf-8") as f:
        return json.load(f)


def registro(nombre, modo="w"):
    """Logger que escribe en consola y en evidencias/logs/<nombre>.log."""
    LOGS.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger(nombre)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    log.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(name)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(), logging.FileHandler(LOGS / f"{nombre}.log", mode=modo, encoding="utf-8")):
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


def sha256_archivo(ruta, bloque=1 << 20):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for trozo in iter(lambda: f.read(bloque), b""):
            h.update(trozo)
    return h.hexdigest()


def sha256_arreglos(*arreglos):
    """Huella de un conjunto de arreglos NumPy (forma, tipo y bytes), independiente del archivo que los guarda."""
    h = hashlib.sha256()
    for a in arreglos:
        h.update(str(a.shape).encode()); h.update(str(a.dtype).encode()); h.update(a.tobytes())
    return h.hexdigest()


def version_git():
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=RAIZ, capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


class Cronometro:
    """Mide tiempo de pared con time.perf_counter."""

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.segundos = time.perf_counter() - self.t0
