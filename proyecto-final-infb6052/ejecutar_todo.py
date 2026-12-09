"""Ejecuta el flujo completo, en orden, con registro en evidencias/logs/.

    python ejecutar_todo.py                  # todo: ~1,5 h en un portátil de 12 hilos (CIFAR-100 es la mayor parte)
    python ejecutar_todo.py --rapido         # demostración: pruebas + ETL sintético + una condición reducida
    python ejecutar_todo.py --sin-cifar      # solo sintéticos

Cada paso es un módulo que también se puede correr por separado (ver README.md).
"""
import argparse
import subprocess
import sys
import time

PASOS_BASE = [
    ("Evidencias del entorno", ["-m", "src.evidencias"]),
    ("Pruebas unitarias y de integración", ["-m", "unittest", "discover", "-s", "tests", "-t", "."]),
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
        r = subprocess.run([sys.executable, *args])
        if r.returncode != 0:
            print(f"FALLÓ el paso '{nombre}' (código {r.returncode}). Revise evidencias/logs/.", file=sys.stderr)
            sys.exit(r.returncode)
    print(f"\nListo en {(time.time() - t0) / 60:.1f} min. Resultados en resultados/ y datos/registro/corridas.db")


if __name__ == "__main__":
    main()
