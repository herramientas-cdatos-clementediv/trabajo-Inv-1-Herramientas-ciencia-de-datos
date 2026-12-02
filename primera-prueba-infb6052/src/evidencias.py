"""Registra el entorno real de ejecución: intérprete, plataforma, versiones, .venv, árbol del proyecto y Git.

Uso: python -m src.evidencias
"""
import datetime as dt
import importlib.metadata as md
import os
import platform
import subprocess
import sys

from src.comun.base import RAIZ, guardar_json

PAQUETES = ["numpy", "pandas", "matplotlib", "scipy", "plotly", "pillow", "scikit-image", "scikit-learn",
            "jupyter", "ipykernel", "notebook", "jupyterlab"]
EXCLUIR = {".venv", ".git", "__pycache__", ".ipynb_checkpoints"}


def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=RAIZ, capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def arbol(raiz, prefijo="", nivel=0, max_nivel=3):
    lineas = []
    entradas = sorted([e for e in raiz.iterdir() if e.name not in EXCLUIR], key=lambda e: (e.is_file(), e.name))
    for e in entradas:
        lineas.append(f"{prefijo}{e.name}{'/' if e.is_dir() else ''}")
        if e.is_dir() and nivel < max_nivel:
            lineas += arbol(e, prefijo + "    ", nivel + 1, max_nivel)
    return lineas


def ejecutar():
    ev = RAIZ / "evidencias"
    ev.mkdir(exist_ok=True)
    venv = os.environ.get("VIRTUAL_ENV")
    info = {
        "fecha_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version, "ejecutable": sys.executable, "plataforma": platform.platform(),
        "procesador": platform.processor() or platform.machine(), "nucleos_logicos": os.cpu_count(),
        "entorno_virtual_activo": bool(venv) or sys.prefix != sys.base_prefix,
        "venv": venv or (sys.prefix if sys.prefix != sys.base_prefix else None),
        "paquetes": {p: (md.version(p) if p in {d.metadata["Name"].lower() for d in md.distributions()} else None)
                     for p in PAQUETES},
        "git": {"commit": git("rev-parse", "HEAD"), "rama": git("rev-parse", "--abbrev-ref", "HEAD"),
                "estado_corto": git("status", "--short"), "ultimos_commits": git("log", "--oneline", "-5")},
        "nota": "Generado por src/evidencias.py en la máquina donde se ejecutó el flujo.",
    }
    guardar_json(info, ev / "entorno.json")
    congelado = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    (ev / "pip_freeze.txt").write_text(congelado, encoding="utf-8")
    (ev / "arbol_proyecto.txt").write_text("\n".join([RAIZ.name + "/", *arbol(RAIZ, "    ")]) + "\n", encoding="utf-8")
    print(f"Entorno: Python {platform.python_version()} · {info['plataforma']} · venv activo: {info['entorno_virtual_activo']}")


if __name__ == "__main__":
    ejecutar()
