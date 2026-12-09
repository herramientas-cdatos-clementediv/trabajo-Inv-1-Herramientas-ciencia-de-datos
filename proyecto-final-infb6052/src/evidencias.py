"""Registra el entorno real de ejecución (guía, sección 5.1): intérprete, versiones, pip check, Git y máquina.
Uso: python -m src.evidencias"""
import datetime as dt
import importlib.metadata as md
import os
import platform
import subprocess
import sys

from src.comun.base import RAIZ, guardar_json

PAQUETES = ["numpy", "scipy", "pandas", "matplotlib", "scikit-image", "scikit-learn", "jupyter", "ipykernel"]
EXCLUIR = {".venv", ".git", "__pycache__", ".ipynb_checkpoints"}


def correr(*cmd):
    try:
        # git y pip escriben UTF-8; sin encoding explícito Python usaría la página de códigos del sistema
        return subprocess.run(list(cmd), cwd=RAIZ, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError) as e:
        return f"error: {e}"


def nombre_cpu():
    if platform.system() == "Windows":
        r = correr("powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name")
    elif platform.system() == "Darwin":
        r = correr("sysctl", "-n", "machdep.cpu.brand_string")
    else:
        r = correr("sh", "-c", "grep -m1 'model name' /proc/cpuinfo | cut -d: -f2")
    return r.strip() or platform.processor()


def arbol(raiz, prefijo="", nivel=0, max_nivel=2):
    lineas = []
    for e in sorted([e for e in raiz.iterdir() if e.name not in EXCLUIR], key=lambda e: (e.is_file(), e.name)):
        lineas.append(f"{prefijo}{e.name}{'/' if e.is_dir() else ''}")
        if e.is_dir() and nivel < max_nivel:
            lineas += arbol(e, prefijo + "    ", nivel + 1, max_nivel)
    return lineas


def ejecutar():
    ev = RAIZ / "evidencias"
    ev.mkdir(exist_ok=True)
    instalados = {d.metadata["Name"].lower(): d.version for d in md.distributions()}
    info = {
        "fecha_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "python_version": platform.python_version(), "sys_executable": sys.executable,
        "entorno_virtual": sys.prefix != sys.base_prefix, "plataforma": platform.platform(),
        "procesador": nombre_cpu(), "nucleos_logicos": os.cpu_count(),
        "paquetes": {p: instalados.get(p) for p in PAQUETES},
        "pip_check": correr(sys.executable, "-m", "pip", "check"),
        "git_commit": correr("git", "rev-parse", "HEAD"), "git_status": correr("git", "status", "--short", "."),
        "git_log": correr("git", "log", "--oneline", "-8"),
    }
    guardar_json(info, ev / "entorno.json")
    (ev / "pip_freeze.txt").write_text(correr(sys.executable, "-m", "pip", "freeze") + "\n", encoding="utf-8")
    (ev / "arbol_proyecto.txt").write_text("\n".join([RAIZ.name + "/", *arbol(RAIZ, "    ")]) + "\n", encoding="utf-8")
    print(f"Python {info['python_version']} en {info['sys_executable']} · venv: {info['entorno_virtual']} · "
          f"pip check: {info['pip_check']}")


if __name__ == "__main__":
    ejecutar()
