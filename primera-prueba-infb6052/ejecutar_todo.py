"""Ejecuta el flujo completo de la Primera Prueba en orden y deja todas las evidencias.

    python ejecutar_todo.py                 # descarga el original desde UCI
    python ejecutar_todo.py --origen RUTA   # usa una copia local autorizada del .zip o .txt original

Pasos: evidencias del entorno → E2 ETL y EDA → pruebas → E1 → E3 → comparación → E4 (pipeline, demostración,
diagramas) → cifras del informe → compilación LaTeX (solo si hay latexmk). Se detiene en el primer error.
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent


def paso(nombre, args, log):
    t0 = time.perf_counter()
    print(f"\n=== {nombre} ===", flush=True)
    r = subprocess.run([sys.executable, *args], cwd=RAIZ)
    seg = time.perf_counter() - t0
    log.append(f"{nombre}: {'OK' if r.returncode == 0 else f'ERROR ({r.returncode})'} en {seg:.1f}s · {' '.join(args)}")
    if r.returncode != 0:
        raise SystemExit(f"Falló: {nombre}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--origen", help="copia local del original (.zip o .txt de UCI 267)")
    ap.add_argument("--sin-latex", action="store_true", help="no intentar compilar los informes")
    a = ap.parse_args()
    log = []
    etl = ["-m", "src.etl.etl"] + (["--origen", a.origen] if a.origen else [])
    try:
        paso("Evidencias del entorno", ["-m", "src.evidencias"], log)
        paso("E2 · ETL", etl, log)
        paso("E2 · EDA", ["-m", "src.etl.eda"], log)
        paso("Pruebas unitarias", ["-m", "unittest", "discover", "-s", "tests", "-t", ".", "-v"], log)
        paso("E1 · MLP desde cero", ["-m", "src.red_desde_cero.entrenar"], log)
        paso("E3 · MLPClassifier", ["-m", "src.comparacion.sklearn_mlp"], log)
        paso("E3 · Comparación pareada", ["-m", "src.comparacion.comparar"], log)
        paso("E4 · Pipeline SQLite", ["-m", "src.integracion.pipeline"], log)
        paso("E4 · Demostración de actualización", ["-m", "src.integracion.demo_actualizacion"], log)
        paso("E4 · Diagramas", ["-m", "src.integracion.diagramas"], log)
        paso("Pruebas unitarias con salidas", ["-m", "unittest", "discover", "-s", "tests", "-t", "."], log)
        paso("Cifras del informe", ["-m", "src.informe.macros"], log)
        paso("Figuras del anteproyecto", ["-m", "src.informe.figuras_anteproyecto"], log)
        if shutil.which("jupyter"):
            r = subprocess.run(["jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                                "notebooks/recorrido_primera_prueba.ipynb"], cwd=RAIZ, capture_output=True)
            log.append(f"Notebook de recorrido: {'OK' if r.returncode == 0 else 'ERROR'}")
        paso("Evidencias del entorno (final)", ["-m", "src.evidencias"], log)
        if not a.sin_latex and shutil.which("latexmk"):
            fuente = RAIZ / "informes" / "fuente_informe"
            for doc in ("informe_ejercicios", "anteproyecto"):
                r = subprocess.run(["latexmk", "-xelatex", "-interaction=nonstopmode", "-halt-on-error",
                                    f"-outdir={RAIZ / 'informes'}", f"{doc}.tex"], cwd=fuente, capture_output=True)
                log.append(f"LaTeX {doc}: {'OK' if r.returncode == 0 else 'ERROR (ver informes/' + doc + '.log)'}")
        elif not a.sin_latex:
            log.append("LaTeX: latexmk no está instalado; compile informes/fuente_informe/*.tex aparte")
    finally:
        destino = RAIZ / "evidencias" / "logs" / "ejecutar_todo.log"
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_text("\n".join(log) + "\n", encoding="utf-8")
        print("\n" + "\n".join(log))


if __name__ == "__main__":
    main()
