"""Ejecuta el flujo completo, en orden, con registro en evidencias/logs/.

    python ejecutar_todo.py                  # todo: ~1 h en un equipo de 12 hilos lógicos (CIFAR-100 es la mitad)
    python ejecutar_todo.py --rapido         # demostración: pruebas + ETL sintético + una condición reducida
    python ejecutar_todo.py --sin-cifar      # solo sintéticos

Cada paso es un módulo que también se puede correr por separado (ver README.md).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

LOGS = Path(__file__).resolve().parent / "evidencias" / "logs"

PASOS_BASE = [
    ("Evidencias del entorno", ["-m", "src.evidencias"]),
    ("Pruebas unitarias y de integración", ["-m", "unittest", "discover", "-s", "tests", "-t", ".", "-v"]),
    ("ETL sintéticos (calibración + 7 conjuntos)", ["-m", "src.etl.sintetico"]),
]
PASOS_CIFAR = [("ETL CIFAR-100 (descarga oficial + HOG)", ["-m", "src.etl.cifar100"])]
PASOS_EDA = [("EDA", ["-m", "src.analisis.eda"])]
PROTO = lambda c: [(f"Protocolo {c}: búsqueda → selección → evaluación → baselines",
                    ["-m", "src.experimentos.protocolo", "--conjunto", c, "--fase", "todo"])]
PASOS_FIN = [
    ("Análisis estadístico", ["-m", "src.analisis.estadistica"]),
    ("Figuras de resultados", ["-m", "src.analisis.figuras"]),
    ("Matrices de confusión (reentrenamiento determinista)", ["-m", "src.analisis.confusion"]),
    ("Diagrama de arquitectura", ["-m", "src.integracion.diagrama"]),
    ("Cifras y tablas del informe", ["-m", "src.informe.macros"]),
]
PASOS_RAPIDO = [("Demostración reducida", ["-m", "src.experimentos.demo"])]


def ejecutar(args):
    """Corre un paso. La salida de las pruebas se guarda además en evidencias/logs/pruebas.log
    (los demás módulos escriben su propio log)."""
    if "unittest" not in args:
        return subprocess.run([sys.executable, *args]).returncode
    r = subprocess.run([sys.executable, *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    salida = r.stdout + r.stderr
    print(salida, end="")
    LOGS.mkdir(parents=True, exist_ok=True)
    (LOGS / "pruebas.log").write_text(
        f"# {time.strftime('%Y-%m-%d %H:%M:%S')} | python {' '.join(args)}\n{salida}", encoding="utf-8")
    return r.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--sin-cifar", action="store_true")
    a = ap.parse_args()
    if a.rapido:
        pasos = PASOS_BASE[:2] + PASOS_RAPIDO
    else:
        pasos = PASOS_BASE + ([] if a.sin_cifar else PASOS_CIFAR) + PASOS_EDA + PROTO("sintetico") \
            + ([] if a.sin_cifar else PROTO("cifar100")) + PASOS_FIN
    t0 = time.time()
    for i, (nombre, args) in enumerate(pasos, 1):
        print(f"\n[{i}/{len(pasos)}] {nombre}", flush=True)
        codigo = ejecutar(args)
        if codigo != 0:
            print(f"FALLÓ el paso '{nombre}' (código {codigo}). Revise evidencias/logs/.", file=sys.stderr)
            sys.exit(codigo)
    print(f"\nListo en {(time.time() - t0) / 60:.1f} min. Resultados en resultados/ y datos/registro/corridas.db")


if __name__ == "__main__":
    main()
